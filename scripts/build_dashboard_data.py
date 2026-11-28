"""Rebuild dashboard aggregates from existing processed artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from retailpulse.config import load_config
from retailpulse.dashboard_data import build_dashboard_data
from retailpulse.modeling import load_model


def main() -> None:
    config = load_config()
    processed = Path(config["data"]["processed_dir"])
    clean = pd.read_parquet(processed / "transactions_clean.parquet")
    train = pd.read_parquet(processed / "train.parquet")
    test = pd.read_parquet(processed / "test.parquet")
    model = load_model(Path(config["_project_root"]) / "models" / "churn_pipeline.joblib")
    summary = build_dashboard_data(
        clean,
        train,
        test,
        model,
        config,
        processed / "dashboard",
        Path(config["_project_root"]) / "reports",
    )
    print(f"Dashboard KPIs: {summary['kpis']}")


if __name__ == "__main__":
    main()
