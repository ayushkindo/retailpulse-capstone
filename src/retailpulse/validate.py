"""Schema validation and human-readable data-quality reporting."""

from __future__ import annotations

import html
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

try:  # Pandera 0.20+ exposes the pandas namespace explicitly.
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - older installations
    import pandera as pa

from retailpulse.utils import safe_divide, utc_now_iso, write_json

LOGGER = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when the transaction table fails a blocking data-quality gate."""


@dataclass
class ValidationResult:
    passed: bool
    checks: pd.DataFrame
    missingness: pd.DataFrame
    summary: dict[str, Any]
    errors: list[str] = field(default_factory=list)
    failure_cases: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "summary": self.summary,
            "checks": self.checks.to_dict(orient="records"),
            "missingness": self.missingness.to_dict(orient="records"),
            "errors": self.errors,
        }


def build_schema() -> pa.DataFrameSchema:
    """Declarative contract for the cleaned transaction table."""
    return pa.DataFrameSchema(
        {
            "invoice_no": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
            "stock_code": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
            "description": pa.Column(str, nullable=True),
            "quantity": pa.Column("int64", pa.Check.ne(0), nullable=False),
            "invoice_date": pa.Column("datetime64[ns]", nullable=False),
            # Negative prices occur in real accounting adjustments ("Adjust bad debt").
            # They are retained, flagged, and excluded from sales/revenue views.
            "unit_price": pa.Column("float64", nullable=False),
            "customer_id": pa.Column(pd.Int64Dtype(), pa.Check.ge(0), nullable=True),
            "country": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
            "revenue": pa.Column("float64", nullable=False),
            "is_cancellation": pa.Column(bool, nullable=False),
            "is_return": pa.Column(bool, nullable=False),
            "is_missing_customer": pa.Column(bool, nullable=False),
            "is_zero_or_negative_price": pa.Column(bool, nullable=False),
            "is_outlier_quantity": pa.Column(bool, nullable=False),
            "is_outlier_price": pa.Column(bool, nullable=False),
            "product_category": pa.Column(str, nullable=False),
            "country_region": pa.Column(str, nullable=False),
            "country_subregion": pa.Column(str, nullable=False),
            "invoice_year": pa.Column("int32", nullable=False),
            "invoice_month": pa.Column("int32", nullable=False),
            "invoice_weekday": pa.Column("int32", nullable=False),
            "is_weekend": pa.Column(bool, nullable=False),
            "source_sheet": pa.Column(str, nullable=False),
        },
        coerce=True,
        strict=False,
    )


def _check_row(name: str, passed: bool, details: str, *, warning: bool = False) -> dict[str, Any]:
    status = "PASS" if passed else ("WARN" if warning else "FAIL")
    return {"Check": name, "Status": status, "Details": details}


def validate_transactions(
    frame: pd.DataFrame,
    config: dict[str, Any],
    *,
    raise_on_fail: bool = False,
) -> ValidationResult:
    """Validate schema, ranges, uniqueness, missingness, and flag consistency."""
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    failure_cases = pd.DataFrame()

    required_columns = list(build_schema().columns.keys())
    missing_columns = [column for column in required_columns if column not in frame.columns]
    checks.append(
        _check_row(
            "Required columns present",
            not missing_columns,
            "All required columns present" if not missing_columns else f"Missing: {missing_columns}",
        )
    )
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")

    schema = build_schema()
    try:
        schema.validate(frame, lazy=True)
        checks.append(_check_row("Pandera schema", True, "All declared dtypes and value checks passed"))
    except pa.errors.SchemaErrors as exc:
        failure_cases = exc.failure_cases.copy()
        checks.append(
            _check_row(
                "Pandera schema",
                False,
                f"{len(failure_cases)} schema failure(s); see failure cases",
            )
        )
        errors.append("Pandera schema validation failed")
    except Exception as exc:  # noqa: BLE001 - validation boundary
        checks.append(_check_row("Pandera schema", False, f"Schema validation error: {exc}"))
        errors.append(f"Schema validation error: {exc}")

    rows = len(frame)
    min_rows = int(config["validation"]["min_rows"])
    checks.append(_check_row("Minimum row count", rows >= min_rows, f"{rows:,} rows (minimum {min_rows:,})"))
    if rows < min_rows:
        errors.append(f"Only {rows} rows; minimum is {min_rows}")

    missing_customer_share = safe_divide(frame["customer_id"].isna().sum(), rows)
    max_missing_customer = float(config["validation"]["max_missing_customer_id"])
    checks.append(
        _check_row(
            "Missing Customer ID threshold",
            missing_customer_share <= max_missing_customer,
            f"{missing_customer_share:.2%} missing (limit {max_missing_customer:.2%})",
        )
    )
    if missing_customer_share > max_missing_customer:
        errors.append("Missing Customer ID share exceeds threshold")

    missing_description_share = safe_divide(frame["description"].isna().sum(), rows)
    max_missing_description = float(config["validation"]["max_missing_description"])
    checks.append(
        _check_row(
            "Missing description threshold",
            missing_description_share <= max_missing_description,
            f"{missing_description_share:.2%} missing (limit {max_missing_description:.2%})",
        )
    )
    if missing_description_share > max_missing_description:
        errors.append("Missing description share exceeds threshold")

    min_date = pd.Timestamp(config["cleaning"]["min_invoice_date"])
    max_date = pd.Timestamp(config["cleaning"]["max_invoice_date"])
    date_ok = bool(frame["invoice_date"].between(min_date, max_date).all())
    checks.append(
        _check_row(
            "Invoice date range",
            date_ok,
            f"{frame['invoice_date'].min()} to {frame['invoice_date'].max()}",
        )
    )
    if not date_ok:
        errors.append("Invoice dates fall outside the configured range")

    duplicate_rows = int(
        frame.duplicated(
            subset=["invoice_no", "stock_code", "quantity", "invoice_date", "unit_price", "customer_id"]
        ).sum()
    )
    checks.append(_check_row("Duplicate invoice lines", duplicate_rows == 0, f"{duplicate_rows} duplicates"))
    if duplicate_rows:
        errors.append("Duplicate invoice lines remain")

    nonzero_quantity = bool((frame["quantity"] != 0).all())
    checks.append(_check_row("Quantity is non-zero", nonzero_quantity, f"{int((frame['quantity'] == 0).sum())} zero rows"))

    negative_price_rows = int((frame["unit_price"] < 0).sum())
    checks.append(
        _check_row(
            "Negative prices flagged (warning)",
            negative_price_rows == 0,
            f"{negative_price_rows} accounting adjustment row(s); excluded from sales and revenue",
            warning=True,
        )
    )

    revenue_diff = (frame["revenue"] - frame["quantity"] * frame["unit_price"]).abs()
    revenue_ok = bool((revenue_diff <= 0.01).all())
    checks.append(_check_row("Revenue arithmetic", revenue_ok, f"max diff {revenue_diff.max():.4f}"))

    cancellation_ok = bool(
        (
            frame["invoice_no"].astype(str).str.upper().str.startswith("C")
            == frame["is_cancellation"]
        ).all()
    )
    checks.append(_check_row("Cancellation flag consistency", cancellation_ok, "Flags match C-prefixed invoices"))

    return_flag_ok = bool(((frame["quantity"] < 0) <= frame["is_return"]).all())
    checks.append(_check_row("Return flag consistency", return_flag_ok, "Negative quantities are flagged as returns"))

    region_ok = bool(frame["country_region"].notna().all())
    checks.append(_check_row("Country region populated", region_ok, "No null regions"))

    outlier_share = safe_divide(
        (frame["is_outlier_quantity"] | frame["is_outlier_price"]).sum(), rows
    )
    checks.append(
        _check_row(
            "Outlier share (warning)",
            outlier_share <= 0.05,
            f"{outlier_share:.2%} flagged by IQR; retained with flags",
            warning=True,
        )
    )

    missingness = (
        frame.isna()
        .sum()
        .rename("Missing count")
        .to_frame()
        .assign(**{"Missing %": lambda d: (d["Missing count"] / max(rows, 1) * 100).round(2)})
        .reset_index(names="Column")
        .sort_values("Missing count", ascending=False)
    )

    blocking_failures = [error for error in errors if "Outlier" not in error]
    passed = len(blocking_failures) == 0

    summary = {
        "validated_at": utc_now_iso(),
        "passed": passed,
        "rows": int(rows),
        "columns": int(len(frame.columns)),
        "customers": int(frame["customer_id"].nunique(dropna=True)),
        "invoices": int(frame["invoice_no"].nunique()),
        "date_min": str(frame["invoice_date"].min()),
        "date_max": str(frame["invoice_date"].max()),
        "missing_customer_share": round(missing_customer_share, 4),
        "missing_description_share": round(missing_description_share, 4),
        "duplicate_invoice_lines": duplicate_rows,
        "negative_price_rows": negative_price_rows,
        "outlier_share": round(outlier_share, 4),
        "revenue_total": float(frame.loc[~frame["is_return"], "revenue"].sum()),
    }

    result = ValidationResult(
        passed=passed,
        checks=pd.DataFrame(checks),
        missingness=missingness,
        summary=summary,
        errors=errors,
        failure_cases=failure_cases,
    )
    if not passed:
        LOGGER.error("Validation failed: %s", "; ".join(errors))
        if raise_on_fail:
            raise DataValidationError("; ".join(errors))
    else:
        LOGGER.info("Validation passed for %s rows", f"{rows:,}")
    return result


def _html_table(frame: pd.DataFrame, classes: str = "data-table") -> str:
    if frame is None or frame.empty:
        return "<p class='muted'>No rows.</p>"
    return frame.to_html(index=False, classes=classes, escape=True, border=0)


def write_validation_report(
    result: ValidationResult,
    path: str | Path,
    frame: pd.DataFrame,
    config: dict[str, Any],
) -> Path:
    """Write a self-contained HTML evidence report for the validation gate."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    status_class = "pass" if result.passed else "fail"
    status_text = "PASSED" if result.passed else "FAILED"
    checks_html = _html_table(result.checks)
    missing_html = _html_table(result.missingness.head(25))
    failures_html = _html_table(result.failure_cases.head(50)) if not result.failure_cases.empty else "<p class='muted'>No schema failure cases.</p>"

    outlier_summary = pd.DataFrame(
        [
            {"Flag": "Quantity outlier (IQR)", "Rows": int(frame["is_outlier_quantity"].sum())},
            {"Flag": "Price outlier (IQR)", "Rows": int(frame["is_outlier_price"].sum())},
            {"Flag": "Cancellation", "Rows": int(frame["is_cancellation"].sum())},
            {"Flag": "Return / negative quantity", "Rows": int(frame["is_return"].sum())},
            {"Flag": "Missing Customer ID", "Rows": int(frame["is_missing_customer"].sum())},
        ]
    )
    outlier_html = _html_table(outlier_summary)

    category_summary = (
        frame.groupby("product_category", observed=True)
        .agg(rows=("invoice_no", "size"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    category_summary["revenue"] = category_summary["revenue"].map(lambda value: f"£{value:,.0f}")
    category_html = _html_table(category_summary)

    summary = result.summary
    cards = [
        ("Rows", f"{summary['rows']:,}"),
        ("Customers", f"{summary['customers']:,}"),
        ("Invoices", f"{summary['invoices']:,}"),
        ("Date range", f"{summary['date_min'][:10]} → {summary['date_max'][:10]}"),
        ("Missing Customer ID", f"{summary['missing_customer_share']:.2%}"),
        ("Outliers flagged", f"{summary['outlier_share']:.2%}"),
        ("Revenue", f"£{summary['revenue_total']:,.0f}"),
        ("Status", status_text),
    ]
    cards_html = "".join(
        f"<div class='card'><div class='card-label'>{html.escape(label)}</div><div class='card-value'>{html.escape(value)}</div></div>"
        for label, value in cards
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>RetailPulse Data Quality Report</title>
<style>
  :root {{ --ink:#12263a; --muted:#5b6b7c; --teal:#0f766e; --amber:#b45309; --red:#b91c1c; --paper:#f6f8fb; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family: Segoe UI, Arial, sans-serif; color:var(--ink); background:var(--paper); }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 36px 28px 60px; }}
  header {{ border-bottom: 4px solid var(--teal); padding-bottom: 18px; margin-bottom: 26px; }}
  h1 {{ margin:0 0 6px; font-size: 34px; letter-spacing:-0.5px; }}
  h2 {{ margin-top: 34px; font-size: 22px; border-left: 5px solid var(--teal); padding-left: 12px; }}
  .sub {{ color:var(--muted); font-size: 14px; }}
  .status {{ display:inline-block; padding:6px 12px; border-radius:999px; color:#fff; font-weight:700; font-size:13px; }}
  .status.pass {{ background:var(--teal); }} .status.fail {{ background:var(--red); }}
  .cards {{ display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 22px 0; }}
  .card {{ background:#fff; border:1px solid #dce4ee; border-radius:12px; padding:14px 16px; box-shadow:0 1px 2px rgba(16,24,40,.04); }}
  .card-label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.4px; }}
  .card-value {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .data-table {{ width:100%; border-collapse:collapse; background:#fff; font-size:13px; border:1px solid #dce4ee; }}
  .data-table th {{ background:#e8f1f4; text-align:left; padding:9px 10px; border-bottom:1px solid #cfdae5; }}
  .data-table td {{ padding:8px 10px; border-bottom:1px solid #edf1f5; vertical-align:top; }}
  .data-table tr:nth-child(even) td {{ background:#fbfcfe; }}
  .muted {{ color:var(--muted); }}
  .note {{ background:#fff7ed; border-left:4px solid var(--amber); padding:12px 14px; border-radius:6px; font-size:13px; }}
  footer {{ margin-top: 40px; color:var(--muted); font-size:12px; border-top:1px solid #dce4ee; padding-top:14px; }}
  @media (max-width: 800px) {{ .cards {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>RetailPulse — Data Quality Report</h1>
  <div class="sub">Online Retail II · schema, missingness, outliers and flag consistency · generated {html.escape(summary['validated_at'])}</div>
  <p><span class="status {status_class}">{status_text}</span></p>
</header>
<div class="cards">{cards_html}</div>
<h2>Validation checks</h2>
{checks_html}
<h2>Missingness</h2>
{missing_html}
<h2>Outliers and special rows</h2>
{outlier_html}
<p class="note">Outliers are <strong>flagged, not dropped</strong>. The churn pipeline winsorizes and imputes numeric features inside the training pipeline, so the raw evidence remains auditable.</p>
<h2>Product category coverage</h2>
{category_html}
<h2>Schema failure cases</h2>
{failures_html}
<footer>Generated by RetailPulse · source: {html.escape(config['data']['dataset_page'])} · citation: {html.escape(config['data']['citation'])}</footer>
</div>
</body>
</html>"""
    path.write_text(document, encoding="utf-8")
    LOGGER.info("Wrote validation report: %s", path)
    return path


def write_validation_json(result: ValidationResult, path: str | Path) -> Path:
    return write_json(result.to_dict(), path)
