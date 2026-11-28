"""Precompute dashboard aggregates and customer risk scores."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from retailpulse.clean import revenue_transactions
from retailpulse.features import add_rfm_segments, add_risk_bands
from retailpulse.utils import read_json, safe_divide, write_json

LOGGER = logging.getLogger(__name__)


def _monthly(sales: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    sales = sales.assign(month=sales["invoice_date"].dt.to_period("M").dt.to_timestamp())
    returns = returns.assign(month=returns["invoice_date"].dt.to_period("M").dt.to_timestamp())
    monthly = (
        sales.groupby("month", observed=True)
        .agg(
            revenue=("revenue", "sum"),
            orders=("invoice_no", "nunique"),
            customers=("customer_id", "nunique"),
            units=("quantity", "sum"),
        )
        .reset_index()
    )
    return_monthly = (
        returns.groupby("month", observed=True)["quantity"]
        .apply(lambda values: float(values.abs().sum()))
        .rename("returned_units")
        .reset_index()
    )
    monthly = monthly.merge(return_monthly, on="month", how="left").fillna({"returned_units": 0})
    monthly["aov"] = monthly["revenue"] / monthly["orders"].replace(0, np.nan)
    monthly["return_rate"] = monthly["returned_units"] / (monthly["units"] + monthly["returned_units"]).replace(0, np.nan)
    return monthly


def _cohort(sales: pd.DataFrame) -> pd.DataFrame:
    frame = sales.dropna(subset=["customer_id"]).copy()
    frame["month"] = frame["invoice_date"].dt.to_period("M").dt.to_timestamp()
    frame["cohort"] = frame.groupby("customer_id", observed=True)["month"].transform("min")
    frame["cohort_index"] = (
        (frame["month"].dt.year - frame["cohort"].dt.year) * 12
        + (frame["month"].dt.month - frame["cohort"].dt.month)
    )
    sizes = frame.groupby("cohort", observed=True)["customer_id"].nunique().rename("cohort_size")
    retention = (
        frame.groupby(["cohort", "cohort_index"], observed=True)["customer_id"]
        .nunique()
        .rename("customers")
        .reset_index()
        .merge(sizes, on="cohort", how="left")
    )
    retention["retention_rate"] = retention["customers"] / retention["cohort_size"]
    return retention[["cohort", "cohort_index", "customers", "cohort_size", "retention_rate"]]


def build_dashboard_data(
    clean: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    model: Any,
    config: dict[str, Any],
    output_dir: str | Path,
    reports_dir: str | Path,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(reports_dir)

    sales = revenue_transactions(clean)
    returns = clean[clean["is_return"]].copy()
    monthly = _monthly(sales, returns)
    country = (
        sales.groupby("country", observed=True)
        .agg(revenue=("revenue", "sum"), orders=("invoice_no", "nunique"), customers=("customer_id", "nunique"))
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    country["share"] = country["revenue"] / country["revenue"].sum()

    products = (
        sales.groupby(["stock_code", "description", "product_category"], observed=True)
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"), orders=("invoice_no", "nunique"))
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    products["share"] = products["revenue"] / products["revenue"].sum()
    products["cum_share"] = products["share"].cumsum()

    categories = (
        sales.groupby("product_category", observed=True)
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"))
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    categories["share"] = categories["revenue"] / categories["revenue"].sum()

    # Score the out-of-time snapshot and enrich with RFM segments.
    customers = test.copy()
    feature_cols = config.get("_feature_columns") if isinstance(config, dict) else None
    if feature_cols is None:
        from retailpulse.features import feature_columns

        feature_cols = feature_columns()
    columns = feature_cols["numeric"] + feature_cols["categorical"] + feature_cols["text"]
    probabilities = model.predict_proba(customers[columns])[:, 1]
    customers = add_risk_bands(customers, probabilities, config)
    customers = add_rfm_segments(customers)
    customers["country"] = customers["country"].fillna("Unknown")
    customers["country_region"] = customers["country_region"].fillna("Unknown")

    segments = (
        customers.groupby("rfm_segment", observed=True)
        .agg(
            customers=("customer_id", "nunique"),
            revenue=("monetary_total", "sum"),
            avg_probability=("churn_probability", "mean"),
            churn_rate=("churn", "mean"),
            high_risk=("risk_band", lambda values: int((values == "High").sum())),
        )
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    risk_by_country = (
        customers.groupby("country", observed=True)
        .agg(
            customers=("customer_id", "nunique"),
            revenue=("monetary_total", "sum"),
            avg_probability=("churn_probability", "mean"),
            high_risk=("risk_band", lambda values: int((values == "High").sum())),
        )
        .sort_values("revenue", ascending=False)
        .head(15)
        .reset_index()
    )
    top_risk = customers.sort_values("churn_probability", ascending=False).head(100)[
        [
            "customer_id",
            "country",
            "rfm_segment",
            "recency_days",
            "frequency_orders",
            "monetary_total",
            "churn_probability",
            "risk_band",
        ]
    ].copy()

    cohort = _cohort(sales)

    transactions = clean[
        [
            "invoice_no",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "unit_price",
            "customer_id",
            "country",
            "country_region",
            "revenue",
            "is_return",
            "is_cancellation",
            "is_missing_customer",
            "product_category",
            "invoice_month",
            "invoice_weekday",
            "is_weekend",
        ]
    ].copy()

    metrics = read_json(reports_dir / "metrics.json", default={})
    validation = read_json(reports_dir / "data_quality.json", default={})
    manifest = read_json(Path(config["data"]["raw_dir"]) / "manifest.json", default={})
    eda = read_json(reports_dir / "eda_summary.json", default={})

    total_revenue = float(sales["revenue"].sum())
    total_orders = int(sales["invoice_no"].nunique())
    total_customers = int(sales["customer_id"].nunique())
    high_risk = customers[customers["risk_band"] == "High"]
    kpis = {
        "total_revenue": total_revenue,
        "total_orders": total_orders,
        "total_customers": total_customers,
        "average_order_value": safe_divide(total_revenue, total_orders),
        "return_rate": safe_divide(returns["quantity"].abs().sum(), sales["quantity"].sum()),
        "churn_rate": float(customers["churn"].mean()),
        "high_risk_customers": int(len(high_risk)),
        "high_risk_revenue": float(high_risk["monetary_total"].sum()),
        "high_risk_share": safe_divide(len(high_risk), len(customers)),
        "model_pr_auc": metrics.get("pr_auc"),
        "model_roc_auc": metrics.get("roc_auc"),
        "model_capture_at_10pct": metrics.get("capture_at_10pct"),
        "date_min": str(clean["invoice_date"].min()),
        "date_max": str(clean["invoice_date"].max()),
        "snapshot": config["model"]["test_snapshot"],
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }

    # Persist tables for fast dashboard startup.
    transactions.to_parquet(output_dir / "transactions.parquet", index=False)
    monthly.to_parquet(output_dir / "monthly.parquet", index=False)
    country.to_parquet(output_dir / "country.parquet", index=False)
    products.to_parquet(output_dir / "products.parquet", index=False)
    categories.to_parquet(output_dir / "categories.parquet", index=False)
    customers.to_parquet(output_dir / "customers.parquet", index=False)
    segments.to_parquet(output_dir / "segments.parquet", index=False)
    risk_by_country.to_parquet(output_dir / "risk_by_country.parquet", index=False)
    cohort.to_parquet(output_dir / "cohort.parquet", index=False)
    top_risk.to_parquet(output_dir / "top_risk.parquet", index=False)

    summary = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "kpis": kpis,
        "metrics": metrics,
        "validation": validation,
        "manifest": manifest,
        "eda": eda,
        "segments": segments.to_dict(orient="records"),
        "risk_by_country": risk_by_country.to_dict(orient="records"),
    }
    write_json(summary, output_dir / "dashboard_summary.json")
    LOGGER.info("Dashboard data written to %s", output_dir)
    return summary
