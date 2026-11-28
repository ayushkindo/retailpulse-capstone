"""Batch scoring CLI and reusable prediction helpers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from retailpulse.config import load_config
from retailpulse.modeling import load_model, predict_frame


def predict_csv(
    input_path: str | Path,
    output_path: str | Path,
    model_path: str | Path,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    frame = pd.read_csv(input_path)
    model = load_model(model_path)
    scored = predict_frame(model, frame)
    if config is not None:
        high = float(config["dashboard"]["risk_threshold_high"])
        medium = float(config["dashboard"]["risk_threshold_medium"])
        scored["risk_band"] = pd.cut(
            scored["churn_probability"],
            bins=[-0.001, medium, high, 1.0],
            labels=["Low", "Medium", "High"],
        ).astype("string")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_path, index=False)
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a customer feature CSV with the exported churn model")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="models/churn_pipeline.joblib")
    args = parser.parse_args()
    config = load_config()
    result = predict_csv(args.input, args.output, args.model, config)
    print(result[["churn_probability", "risk_band"]].head(10).to_string(index=False))
    print(f"\nWrote {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
