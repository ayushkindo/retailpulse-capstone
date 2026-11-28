"""Download the UCI Online Retail II dataset and build the committed sample."""

from __future__ import annotations

import argparse

from retailpulse.config import load_config, setup_logging
from retailpulse.ingest import ensure_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-download and rebuild caches")
    parser.add_argument("--sample-only", action="store_true", help="Use the committed sample, no network")
    args = parser.parse_args()
    setup_logging()
    config = load_config()
    frame = ensure_data(
        config,
        sample=args.sample_only,
        force=args.force,
        allow_download=not args.sample_only,
    )
    print(f"Rows: {len(frame):,}")
    print(f"Customers: {frame['customer_id'].nunique():,}")
    print(f"Date range: {frame['invoice_date'].min()} -> {frame['invoice_date'].max()}")
    print(f"Raw cache: {config['data']['raw_dir']}")
    print(f"Sample: {config['data']['sample_dir']}")


if __name__ == "__main__":
    main()
