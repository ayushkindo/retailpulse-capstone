"""Build the SQLite mirror used for SQL analysis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from retailpulse.config import load_config
from retailpulse.pipeline import load_sqlite


def main() -> None:
    config = load_config()
    clean_path = Path(config["data"]["processed_dir"]) / "transactions_clean.parquet"
    if not clean_path.exists():
        raise FileNotFoundError(f"Run the pipeline first: {clean_path} missing")
    clean = pd.read_parquet(clean_path)
    db = load_sqlite(clean, Path(config["data"]["sqlite_dir"]) / "retailpulse.db")
    print(f"SQLite database: {db}")


if __name__ == "__main__":
    main()
