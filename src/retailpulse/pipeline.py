"""End-to-end RetailPulse pipeline orchestration."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from retailpulse.clean import clean_transactions, revenue_transactions
from retailpulse.config import load_config, setup_logging
from retailpulse.dashboard_data import build_dashboard_data
from retailpulse.eda import run_eda
from retailpulse.features import build_train_test, feature_data_dictionary
from retailpulse.ingest import ensure_data, load_country_reference
from retailpulse.modeling import load_model, train_and_track
from retailpulse.selection import run_feature_selection
from retailpulse.utils import utc_now_iso, write_json
from retailpulse.validate import (
    validate_transactions,
    write_validation_json,
    write_validation_report,
)

LOGGER = logging.getLogger(__name__)


def export_star_schema(clean: pd.DataFrame, output_dir: str | Path) -> dict[str, Path]:
    """Export a Power BI / Tableau-friendly star schema."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sales = revenue_transactions(clean).copy()
    sales["date_key"] = sales["invoice_date"].dt.strftime("%Y%m%d").astype(int)
    fact = sales[
        [
            "invoice_no",
            "stock_code",
            "customer_id",
            "date_key",
            "quantity",
            "unit_price",
            "revenue",
            "country",
            "is_return",
        ]
    ].copy()
    dim_customer = (
        clean.dropna(subset=["customer_id"])
        .groupby("customer_id", observed=True)
        .agg(country=("country", "first"), country_region=("country_region", "first"))
        .reset_index()
    )
    dim_product = (
        clean.groupby("stock_code", observed=True)
        .agg(description=("description", "first"), product_category=("product_category", "first"))
        .reset_index()
    )
    dates = pd.date_range(clean["invoice_date"].min().normalize(), clean["invoice_date"].max().normalize(), freq="D")
    dim_date = pd.DataFrame({"date": dates})
    dim_date["date_key"] = dim_date["date"].dt.strftime("%Y%m%d").astype(int)
    dim_date["year"] = dim_date["date"].dt.year
    dim_date["quarter"] = dim_date["date"].dt.quarter
    dim_date["month"] = dim_date["date"].dt.month
    dim_date["month_name"] = dim_date["date"].dt.month_name()
    dim_date["weekday"] = dim_date["date"].dt.day_name()
    dim_date["is_weekend"] = dim_date["date"].dt.weekday >= 5

    paths = {
        "fact_sales": output_dir / "fact_sales.csv",
        "dim_customer": output_dir / "dim_customer.csv",
        "dim_product": output_dir / "dim_product.csv",
        "dim_date": output_dir / "dim_date.csv",
    }
    fact.to_csv(paths["fact_sales"], index=False)
    dim_customer.to_csv(paths["dim_customer"], index=False)
    dim_product.to_csv(paths["dim_product"], index=False)
    dim_date.to_csv(paths["dim_date"], index=False)
    LOGGER.info("Star schema exported to %s", output_dir)
    return paths


def load_sqlite(clean: pd.DataFrame, db_path: str | Path) -> Path:
    """Mirror the cleaned table and dashboard aggregates into SQLite."""
    from sqlalchemy import create_engine

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    sales = revenue_transactions(clean)
    with engine.begin() as connection:
        clean.to_sql("transactions", connection, if_exists="replace", index=False)
        sales.to_sql("sales", connection, if_exists="replace", index=False)
        clean.groupby("country", observed=True).agg(revenue=("revenue", "sum")).reset_index().to_sql(
            "country_revenue", connection, if_exists="replace", index=False
        )
    LOGGER.info("SQLite mirror written: %s", db_path)
    return db_path


def run_pipeline(
    config: dict[str, Any],
    *,
    sample: bool = False,
    skip_eda: bool = False,
    skip_mlflow: bool = False,
    force_download: bool = False,
) -> dict[str, Any]:
    """Run acquisition → cleaning → validation → EDA → features → ML → dashboard data."""
    root = Path(config["_project_root"])
    reports_dir = root / "reports"
    models_dir = root / "models"
    processed_dir = Path(config["data"]["processed_dir"])
    interim_dir = Path(config["data"]["interim_dir"])
    dashboard_dir = processed_dir / "dashboard"
    for directory in [reports_dir, models_dir, processed_dir, interim_dir, dashboard_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Stage 1/8 — acquisition")
    try:
        raw = ensure_data(config, sample=sample, force=force_download)
    except Exception as exc:  # noqa: BLE001 - fallback to committed sample
        LOGGER.warning("Primary acquisition failed (%s); using committed sample", exc)
        raw = ensure_data(config, sample=True, force=False, allow_download=False)
        sample = True

    LOGGER.info("Stage 2/8 — country enrichment")
    try:
        countries = load_country_reference(config)
    except Exception as exc:  # noqa: BLE001 - fallback handled inside API client
        LOGGER.warning("Country enrichment failed: %s", exc)
        countries = pd.DataFrame()

    LOGGER.info("Stage 3/8 — cleaning")
    clean, cleaning_log = clean_transactions(raw, config, countries=countries)
    clean.to_parquet(interim_dir / "transactions_clean.parquet", index=False)
    clean.to_parquet(processed_dir / "transactions_clean.parquet", index=False)
    write_json(cleaning_log, reports_dir / "cleaning_log.json")

    LOGGER.info("Stage 4/8 — validation")
    validation = validate_transactions(clean, config, raise_on_fail=True)
    write_validation_report(validation, reports_dir / "data_quality.html", clean, config)
    write_validation_json(validation, reports_dir / "data_quality.json")

    LOGGER.info("Stage 5/8 — snapshot features and labels")
    train, test, split_metadata = build_train_test(clean, config)
    if train.empty or test.empty:
        raise RuntimeError("Train or test snapshot is empty; check snapshot dates and observation windows")
    train.to_parquet(processed_dir / "train.parquet", index=False)
    test.to_parquet(processed_dir / "test.parquet", index=False)
    write_json(split_metadata, reports_dir / "split_metadata.json")
    feature_data_dictionary().to_csv(reports_dir / "data_dictionary.csv", index=False)
    (root / "docs").mkdir(exist_ok=True)
    feature_data_dictionary().to_markdown(root / "docs" / "data_dictionary.md", index=False)

    LOGGER.info("Stage 6/8 — EDA")
    if not skip_eda:
        run_eda(clean, test, config, reports_dir)
    else:
        write_json({"skipped": True}, reports_dir / "eda_summary.json")

    LOGGER.info("Stage 7/8 — feature selection and modelling")
    selection_summary = run_feature_selection(train, config, reports_dir)
    training = train_and_track(
        train,
        test,
        config,
        reports_dir,
        models_dir,
        enable_mlflow=not skip_mlflow,
    )

    LOGGER.info("Stage 8/8 — dashboard data, SQLite and star schema")
    model = load_model(training["model_path"])
    dashboard_summary = build_dashboard_data(
        clean,
        train,
        test,
        model,
        config,
        dashboard_dir,
        reports_dir,
    )
    load_sqlite(clean, Path(config["data"]["sqlite_dir"]) / "retailpulse.db")
    export_star_schema(clean, processed_dir / "star_schema")

    summary = {
        "generated_at": utc_now_iso(),
        "sample_mode": sample,
        "cleaning": cleaning_log,
        "validation": validation.summary,
        "split": split_metadata,
        "selection": selection_summary,
        "training": {
            "best_model": training["best_model"],
            "best_label": training["best_label"],
            "metrics": training["metrics"],
            "model_path": str(training["model_path"]),
            "mlflow_run_id": training["metadata"].get("mlflow_run_id"),
        },
        "dashboard": dashboard_summary.get("kpis", {}),
        "reports": {
            "data_quality": str(reports_dir / "data_quality.html"),
            "eda_summary": str(reports_dir / "eda_summary.json"),
            "metrics": str(reports_dir / "metrics.json"),
            "model_comparison": str(reports_dir / "model_comparison.csv"),
        },
    }
    write_json(summary, reports_dir / "pipeline_summary.json")
    LOGGER.info("Pipeline complete. Best model: %s", training["best_label"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RetailPulse end-to-end pipeline")
    parser.add_argument("--sample", action="store_true", help="Use the committed sample dataset")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA figure generation")
    parser.add_argument("--skip-mlflow", action="store_true", help="Disable MLflow logging")
    parser.add_argument("--force-download", action="store_true", help="Re-download and rebuild the raw cache")
    args = parser.parse_args()
    setup_logging()
    config = load_config()
    run_pipeline(
        config,
        sample=args.sample,
        skip_eda=args.skip_eda,
        skip_mlflow=args.skip_mlflow,
        force_download=args.force_download,
    )


if __name__ == "__main__":
    main()
