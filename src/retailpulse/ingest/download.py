"""Download, extract, normalize, and sample the UCI Online Retail II dataset."""

from __future__ import annotations

import logging
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from retailpulse.utils import ensure_dir, sha256_file, utc_now_iso, write_json

LOGGER = logging.getLogger(__name__)

RAW_COLUMNS = {
    "Invoice": "invoice_no",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}

EXPECTED_COLUMNS = [
    "invoice_no",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
    "country",
    "source_sheet",
]


def download_file(url: str, destination: str | Path, retries: int = 3, timeout: int = 180) -> Path:
    """Download a file with retries and an atomic final rename."""
    destination = Path(destination)
    ensure_dir(destination.parent)
    if destination.exists() and destination.stat().st_size > 0:
        LOGGER.info("Using existing download: %s", destination)
        return destination

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        temp_path = destination.with_suffix(destination.suffix + ".part")
        try:
            LOGGER.info("Downloading %s (attempt %s/%s)", url, attempt, retries)
            with requests.get(url, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                with temp_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            temp_path.replace(destination)
            LOGGER.info("Downloaded %.1f MB", destination.stat().st_size / 1024**2)
            return destination
        except Exception as exc:  # noqa: BLE001 - retry boundary
            last_error = exc
            temp_path.unlink(missing_ok=True)
            if attempt < retries:
                wait = 2**attempt
                LOGGER.warning("Download failed: %s; retrying in %ss", exc, wait)
                time.sleep(wait)
    raise RuntimeError(f"Could not download {url}: {last_error}") from last_error


def extract_zip(zip_path: str | Path, destination: str | Path) -> Path:
    """Extract the first Excel workbook from the UCI archive."""
    zip_path = Path(zip_path)
    destination = ensure_dir(destination)
    with zipfile.ZipFile(zip_path) as archive:
        excel_members = [name for name in archive.namelist() if name.lower().endswith((".xlsx", ".xls"))]
        if not excel_members:
            raise FileNotFoundError(f"No Excel workbook found inside {zip_path}")
        member = excel_members[0]
        archive.extract(member, destination)
    extracted = destination / member
    LOGGER.info("Extracted workbook: %s", extracted)
    return extracted


def _to_datetime(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.notna().mean() < 0.5:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().any():
            parsed = pd.to_datetime(numeric, unit="D", origin="1899-12-30", errors="coerce")
    return parsed


def _normalize_string(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .replace({"": pd.NA})
    )


def normalize_raw_columns(frame: pd.DataFrame, source_sheet: str | None = None) -> pd.DataFrame:
    """Rename raw UCI columns and enforce predictable types."""
    renamed = frame.rename(columns={k: v for k, v in RAW_COLUMNS.items() if k in frame.columns})
    renamed = renamed.loc[:, ~renamed.columns.duplicated()]

    for column in EXPECTED_COLUMNS:
        if column not in renamed.columns:
            renamed[column] = pd.NA

    renamed["invoice_no"] = _normalize_string(renamed["invoice_no"]).str.replace(r"\.0$", "", regex=True)
    renamed["stock_code"] = _normalize_string(renamed["stock_code"]).str.upper()
    renamed["description"] = _normalize_string(renamed["description"])
    renamed["country"] = _normalize_string(renamed["country"])
    renamed["quantity"] = pd.to_numeric(renamed["quantity"], errors="coerce")
    renamed["unit_price"] = pd.to_numeric(renamed["unit_price"], errors="coerce")
    renamed["customer_id"] = pd.to_numeric(renamed["customer_id"], errors="coerce").astype("Int64")
    renamed["invoice_date"] = _to_datetime(renamed["invoice_date"])
    renamed["source_sheet"] = source_sheet if source_sheet is not None else renamed["source_sheet"]
    renamed["source_sheet"] = renamed["source_sheet"].astype("string").fillna("unknown")

    return renamed[EXPECTED_COLUMNS].reset_index(drop=True)


def load_raw_excel(excel_path: str | Path) -> pd.DataFrame:
    """Load both yearly sheets and return one normalized transaction table."""
    excel_path = Path(excel_path)
    LOGGER.info("Reading workbook (this can take a minute): %s", excel_path)
    try:
        sheets = pd.read_excel(excel_path, sheet_name=None, engine="calamine")
    except Exception:  # noqa: BLE001 - fall back to openpyxl for unusual workbooks
        LOGGER.warning("calamine failed; falling back to openpyxl")
        sheets = pd.read_excel(excel_path, sheet_name=None, engine="openpyxl")

    frames = []
    for sheet_name, frame in sheets.items():
        if frame is None or frame.empty:
            continue
        LOGGER.info("Sheet %s: %s rows", sheet_name, f"{len(frame):,}")
        frames.append(normalize_raw_columns(frame, source_sheet=str(sheet_name)))
    if not frames:
        raise ValueError("The workbook contains no usable sheets")
    combined = pd.concat(frames, ignore_index=True)
    LOGGER.info("Combined raw transactions: %s rows", f"{len(combined):,}")
    return combined


def create_sample(raw: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Create a compact, customer-complete sample that keeps messy real rows."""
    seed = int(config["data"]["sample_seed"])
    max_customers = int(config["data"]["sample_customers"])
    max_rows = int(config["data"]["sample_rows"])

    valid_customers = raw.dropna(subset=["customer_id", "invoice_date"]).copy()
    invoice_counts = (
        valid_customers.groupby("customer_id", observed=True)["invoice_no"].nunique().sort_values(ascending=False)
    )
    eligible = invoice_counts[invoice_counts >= 2].index
    if len(eligible) == 0:
        eligible = invoice_counts.index

    rng = pd.Series(eligible).sample(frac=1.0, random_state=seed).tolist()
    chosen: list[int] = []
    row_count = 0
    for customer in rng:
        customer_rows = int((valid_customers["customer_id"] == customer).sum())
        if chosen and row_count + customer_rows > max_rows:
            continue
        chosen.append(int(customer))
        row_count += customer_rows
        if len(chosen) >= max_customers:
            break

    sample = valid_customers[valid_customers["customer_id"].isin(chosen)].copy()

    # Preserve a small, deliberate share of missing-Customer-ID rows so the sample
    # still demonstrates the real data-quality problem.
    missing = raw[raw["customer_id"].isna()].sample(
        n=min(250, int(raw["customer_id"].isna().sum())), random_state=seed
    )
    sample = pd.concat([sample, missing], ignore_index=True)
    if len(sample) > max_rows:
        sample = sample.sample(n=max_rows, random_state=seed)

    sample = sample.sort_values(["invoice_date", "invoice_no", "stock_code"]).reset_index(drop=True)
    LOGGER.info("Sample: %s rows, %s customers", f"{len(sample):,}", sample["customer_id"].nunique())
    return sample


def _manifest_entry(path: Path, rows: int | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if rows is not None:
        entry["rows"] = int(rows)
    return entry


def build_manifest(
    config: dict[str, Any],
    zip_path: Path | None,
    raw_path: Path,
    sample_path: Path,
    raw_rows: int,
    sample_rows: int,
) -> dict[str, Any]:
    manifest = {
        "project": config["project"]["name"],
        "generated_at": utc_now_iso(),
        "source": {
            "name": "Online Retail II",
            "url": config["data"]["source_url"],
            "dataset_page": config["data"]["dataset_page"],
            "citation": config["data"]["citation"],
        },
        "files": {
            "raw_parquet": _manifest_entry(raw_path, raw_rows),
            "sample_parquet": _manifest_entry(sample_path, sample_rows),
        },
    }
    if zip_path and zip_path.exists():
        manifest["files"]["source_zip"] = _manifest_entry(zip_path)
    write_json(manifest, Path(config["data"]["raw_dir"]) / "manifest.json")
    write_json(manifest, Path(config["data"]["sample_dir"]) / "manifest.json")
    return manifest


def ensure_data(
    config: dict[str, Any],
    *,
    sample: bool = False,
    force: bool = False,
    allow_download: bool = True,
) -> pd.DataFrame:
    """Return raw transactions, downloading and caching as needed.

    The sample mode is the offline-safe path used by tests and demos.
    """
    raw_dir = Path(config["data"]["raw_dir"])
    sample_dir = Path(config["data"]["sample_dir"])
    raw_parquet = raw_dir / "online_retail_ii_raw.parquet"
    sample_parquet = sample_dir / "online_retail_sample.parquet"
    sample_csv = sample_dir / "online_retail_sample.csv"

    if sample and sample_parquet.exists() and not force:
        LOGGER.info("Loading cached sample: %s", sample_parquet)
        return pd.read_parquet(sample_parquet)
    if not sample and raw_parquet.exists() and not force:
        LOGGER.info("Loading cached raw parquet: %s", raw_parquet)
        return pd.read_parquet(raw_parquet)

    if sample and not allow_download:
        if sample_csv.exists():
            return pd.read_csv(sample_csv, parse_dates=["invoice_date"])
        raise FileNotFoundError("No sample data available and downloads are disabled")

    if not allow_download:
        raise FileNotFoundError("Raw data missing and downloads are disabled")

    zip_path = raw_dir / "online_retail_ii.zip"
    download_file(config["data"]["source_url"], zip_path, retries=3)
    excel_path = extract_zip(zip_path, raw_dir)
    raw = load_raw_excel(excel_path)
    raw.to_parquet(raw_parquet, index=False)

    sample_frame = create_sample(raw, config)
    sample_frame.to_parquet(sample_parquet, index=False)
    sample_frame.to_csv(sample_csv, index=False, date_format="%Y-%m-%d %H:%M:%S")
    build_manifest(config, zip_path, raw_parquet, sample_parquet, len(raw), len(sample_frame))

    # Keep the workspace tidy after extraction.
    try:
        excel_path.unlink()
    except OSError:
        pass

    return sample_frame if sample else raw


def copy_sample_to_workspace(config: dict[str, Any]) -> Path:
    """Copy the committed sample into the raw cache for a fully offline demo."""
    source = Path(config["data"]["sample_dir"]) / "online_retail_sample.parquet"
    destination = Path(config["data"]["raw_dir"]) / "online_retail_ii_raw.parquet"
    if not source.exists():
        csv_source = Path(config["data"]["sample_dir"]) / "online_retail_sample.csv"
        if not csv_source.exists():
            raise FileNotFoundError("No committed sample found")
        frame = pd.read_csv(csv_source, parse_dates=["invoice_date"])
        frame.to_parquet(source, index=False)
    shutil.copy2(source, destination)
    return destination
