"""Cleaning and feature-safe transaction normalization."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from retailpulse.ingest.api import FALLBACK_REGIONS, enrich_country_region
from retailpulse.ingest.download import normalize_raw_columns
from retailpulse.utils import safe_divide

LOGGER = logging.getLogger(__name__)

PRODUCT_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Bags & Accessories", ("bag", "purse", "wallet", "handbag", "shoulder")),
    ("Home Decor", ("candle", "holder", "ornament", "frame", "clock", "vase", "mirror", "light")),
    ("Christmas", ("christmas", "xmas", "santa", "advent", "reindeer", "snowman")),
    ("Kitchen & Dining", ("mug", "cup", "plate", "bowl", "teapot", "cutlery", "jug", "bottle", "kitchen")),
    ("Cards & Stationery", ("card", "notebook", "journal", "pen", "pencil", "paper", "sticker")),
    ("Toys & Games", ("toy", "game", "puzzle", "doll", "teddy", "playhouse")),
    ("Jewellery", ("necklace", "bracelet", "earring", "ring", "jewel", "bead")),
    ("Textiles", ("cushion", "blanket", "apron", "towel", "fabric", "quilt", "pillow")),
    ("Garden", ("garden", "plant", "flower", "seed", "watering")),
    ("Seasonal & Party", ("easter", "halloween", "party", "birthday", "wedding")),
]


def _category_for_description(description: object) -> str:
    text = str(description).lower()
    for category, keywords in PRODUCT_CATEGORY_RULES:
        if any(keyword in text for keyword in keywords):
            return category
    return "Other"


def derive_product_category(series: pd.Series) -> pd.Series:
    """Map free-text product descriptions to a small, explainable category set."""
    unique = pd.Series(series.dropna().astype(str).unique())
    mapping = {value: _category_for_description(value) for value in unique}
    return series.astype("string").map(mapping).fillna("Other")


def _iqr_bounds(series: pd.Series, multiplier: float) -> tuple[float, float]:
    numeric = pd.to_numeric(series, errors="coerce")
    positive = numeric[numeric > 0]
    if positive.empty:
        return 0.0, np.inf
    q1, q3 = positive.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = max(0.0, float(q1 - multiplier * iqr))
    upper = float(q3 + multiplier * iqr)
    return lower, upper


def _normalize_description(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.lower()
        .str.replace(r"[^a-z0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def clean_transactions(
    raw: pd.DataFrame,
    config: dict[str, Any],
    countries: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the Unit 1 cleaning workflow and return a flagged, analysis-ready table."""
    original_rows = len(raw)
    log: dict[str, Any] = {"input_rows": int(original_rows), "steps": []}

    # Accept either raw UCI names or already-normalized names.
    if "Invoice" in raw.columns or "InvoiceDate" in raw.columns:
        frame = normalize_raw_columns(raw)
    else:
        frame = raw.copy()
        for column in ["invoice_no", "stock_code", "description", "quantity", "invoice_date", "unit_price", "customer_id", "country"]:
            if column not in frame.columns:
                frame[column] = pd.NA
        if "source_sheet" not in frame.columns:
            frame["source_sheet"] = "unknown"

    frame["invoice_no"] = frame["invoice_no"].astype("string").str.strip()
    frame["stock_code"] = frame["stock_code"].astype("string").str.upper().str.strip()
    frame["description"] = frame["description"].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    frame["country"] = frame["country"].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce")
    frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="coerce")
    frame["customer_id"] = pd.to_numeric(frame["customer_id"], errors="coerce").astype("Int64")
    frame["invoice_date"] = pd.to_datetime(frame["invoice_date"], errors="coerce")
    frame["source_sheet"] = frame["source_sheet"].astype("string").fillna("unknown")

    required = ["invoice_no", "stock_code", "invoice_date", "quantity", "unit_price"]
    before = len(frame)
    frame = frame.dropna(subset=required)
    log["steps"].append({"step": "drop_required_nulls", "rows_removed": int(before - len(frame))})

    before = len(frame)
    frame = frame.drop_duplicates(
        subset=["invoice_no", "stock_code", "quantity", "invoice_date", "unit_price", "customer_id"],
        keep="first",
    )
    log["steps"].append({"step": "drop_exact_duplicates", "rows_removed": int(before - len(frame))})

    min_date = pd.Timestamp(config["cleaning"]["min_invoice_date"])
    max_date = pd.Timestamp(config["cleaning"]["max_invoice_date"])
    before = len(frame)
    frame = frame[(frame["invoice_date"] >= min_date) & (frame["invoice_date"] <= max_date)]
    log["steps"].append({"step": "date_range_filter", "rows_removed": int(before - len(frame))})

    frame["invoice_no"] = frame["invoice_no"].str.replace(r"\.0$", "", regex=True)
    frame["is_cancellation"] = frame["invoice_no"].str.upper().str.startswith("C").fillna(False)
    frame["is_return"] = (frame["quantity"] < 0) | frame["is_cancellation"]
    frame["is_missing_customer"] = frame["customer_id"].isna()
    frame["is_zero_or_negative_price"] = frame["unit_price"] <= 0
    frame["revenue"] = frame["quantity"] * frame["unit_price"]
    frame["description_norm"] = _normalize_description(frame["description"])
    frame["product_category"] = derive_product_category(frame["description"])

    iqr_multiplier = float(config["cleaning"]["outlier_iqr_multiplier"])
    q_low, q_high = _iqr_bounds(frame["quantity"], iqr_multiplier)
    p_low, p_high = _iqr_bounds(frame["unit_price"], iqr_multiplier)
    frame["is_outlier_quantity"] = (frame["quantity"] < q_low) | (frame["quantity"] > q_high)
    frame["is_outlier_price"] = (frame["unit_price"] < p_low) | (frame["unit_price"] > p_high)

    dates = frame["invoice_date"]
    frame["invoice_year"] = dates.dt.year
    frame["invoice_month"] = dates.dt.month
    frame["invoice_day"] = dates.dt.day
    frame["invoice_quarter"] = dates.dt.quarter
    frame["invoice_week"] = dates.dt.isocalendar().week.astype("Int64")
    frame["invoice_weekday"] = dates.dt.weekday
    frame["invoice_hour"] = dates.dt.hour
    frame["is_weekend"] = frame["invoice_weekday"].isin([5, 6])

    if countries is not None and not countries.empty:
        frame = enrich_country_region(frame, countries)
    elif "country_region" not in frame.columns:
        frame["country_region"] = frame["country"].map(FALLBACK_REGIONS).fillna("Unknown")
        frame["country_subregion"] = "Unknown"

    frame = frame.sort_values(["invoice_date", "invoice_no", "stock_code"]).reset_index(drop=True)

    log.update(
        {
            "output_rows": int(len(frame)),
            "customers": int(frame["customer_id"].nunique(dropna=True)),
            "invoices": int(frame["invoice_no"].nunique()),
            "date_min": str(frame["invoice_date"].min()),
            "date_max": str(frame["invoice_date"].max()),
            "missing_customer_rows": int(frame["is_missing_customer"].sum()),
            "missing_customer_share": round(safe_divide(frame["is_missing_customer"].sum(), len(frame)), 4),
            "cancellation_rows": int(frame["is_cancellation"].sum()),
            "return_rows": int(frame["is_return"].sum()),
            "zero_price_rows": int(frame["is_zero_or_negative_price"].sum()),
            "outlier_quantity_rows": int(frame["is_outlier_quantity"].sum()),
            "outlier_price_rows": int(frame["is_outlier_price"].sum()),
            "outlier_method": "IQR",
            "quantity_iqr_bounds": [q_low, q_high],
            "price_iqr_bounds": [p_low, p_high],
            "revenue_total": float(frame.loc[~frame["is_return"], "revenue"].sum()),
        }
    )
    LOGGER.info(
        "Cleaned transactions: %s rows, %s customers, %s missing IDs",
        f"{len(frame):,}",
        f"{frame['customer_id'].nunique():,}",
        f"{frame['is_missing_customer'].sum():,}",
    )
    return frame, log


def sales_transactions(clean: pd.DataFrame) -> pd.DataFrame:
    """Rows suitable for revenue analysis and customer feature engineering."""
    mask = (
        (clean["quantity"] > 0)
        & (clean["unit_price"] > 0)
        & (~clean["is_cancellation"])
        & (~clean["is_missing_customer"])
    )
    return clean.loc[mask].copy()


def revenue_transactions(clean: pd.DataFrame) -> pd.DataFrame:
    """Positive sales including anonymous customers, for revenue reporting."""
    mask = (clean["quantity"] > 0) & (clean["unit_price"] > 0) & (~clean["is_cancellation"])
    return clean.loc[mask].copy()


def returns_transactions(clean: pd.DataFrame) -> pd.DataFrame:
    """Returns and cancellations, retained for return-rate features."""
    return clean.loc[clean["is_return"]].copy()


def build_customer_text(sales: pd.DataFrame, max_chars: int = 4000) -> pd.DataFrame:
    """Aggregate purchased product descriptions into one text field per customer."""
    text = (
        sales.dropna(subset=["customer_id"])
        .groupby("customer_id", observed=True)["description_norm"]
        .apply(lambda values: " ".join(sorted(set(v for v in values.dropna().astype(str) if v))))
        .str.slice(0, max_chars)
        .rename("product_text")
        .reset_index()
    )
    return text


def cleaning_summary_frame(log: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for step in log.get("steps", []):
        rows.append({"Step": step["step"].replace("_", " ").title(), "Rows removed": step["rows_removed"]})
    rows.extend(
        [
            {"Step": "Missing Customer IDs retained (flagged)", "Rows removed": 0},
            {"Step": "Cancellations/returns retained (flagged)", "Rows removed": 0},
            {"Step": "Outliers flagged, not dropped", "Rows removed": 0},
        ]
    )
    return pd.DataFrame(rows)
