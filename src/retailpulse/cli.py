"""Command-line entry points for RetailPulse."""

from __future__ import annotations

import argparse
import logging

from retailpulse.config import load_config, setup_logging

LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(prog="retailpulse", description="RetailPulse CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    pipeline = subparsers.add_parser("pipeline", help="Run the end-to-end pipeline")
    pipeline.add_argument("--sample", action="store_true", help="Use the committed sample dataset")
    pipeline.add_argument("--skip-eda", action="store_true")
    pipeline.add_argument("--skip-mlflow", action="store_true")
    pipeline.add_argument("--force-download", action="store_true")

    download = subparsers.add_parser("download", help="Download the UCI dataset and build the sample")
    download.add_argument("--sample-only", action="store_true", help="Use the committed sample without downloading")
    download.add_argument("--force", action="store_true")

    predict = subparsers.add_parser("predict", help="Score a customer feature CSV")
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--model", default="models/churn_pipeline.joblib")

    subparsers.add_parser("version", help="Print the package version")

    args = parser.parse_args()
    setup_logging()

    if args.command == "version":
        from retailpulse import __version__

        print(__version__)
        return

    config = load_config()

    if args.command == "download":
        from retailpulse.ingest import ensure_data

        frame = ensure_data(config, sample=args.sample_only, force=args.force, allow_download=not args.sample_only)
        print(f"Loaded {len(frame):,} rows")
        return

    if args.command == "pipeline":
        from retailpulse.pipeline import run_pipeline

        summary = run_pipeline(
            config,
            sample=args.sample,
            skip_eda=args.skip_eda,
            skip_mlflow=args.skip_mlflow,
            force_download=args.force_download,
        )
        print(f"Pipeline complete: {summary['training']['best_label']}")
        return

    if args.command == "predict":
        from retailpulse.predict import predict_csv

        result = predict_csv(args.input, args.output, args.model, config)
        print(f"Scored {len(result):,} customers → {args.output}")
