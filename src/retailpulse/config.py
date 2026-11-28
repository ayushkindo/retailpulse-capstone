"""Configuration loading and project paths."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

_PATH_KEYS = (
    "raw_dir",
    "sample_dir",
    "interim_dir",
    "processed_dir",
    "reference_dir",
    "sqlite_dir",
)


def load_config(path: str | Path | None = None, create_dirs: bool = True) -> dict[str, Any]:
    """Load the YAML config and resolve data paths against the project root."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    data_cfg = config.setdefault("data", {})
    for key in _PATH_KEYS:
        if key in data_cfg:
            raw_value = Path(data_cfg[key])
            resolved = raw_value if raw_value.is_absolute() else PROJECT_ROOT / raw_value
            data_cfg[key] = str(resolved)
            if create_dirs:
                resolved.mkdir(parents=True, exist_ok=True)

    config["_project_root"] = str(PROJECT_ROOT)
    config["_config_path"] = str(config_path)
    return config


def path_for(config: dict[str, Any], key: str, *parts: str) -> Path:
    """Return a path inside a configured data directory."""
    base = Path(config["data"][key])
    result = base.joinpath(*parts)
    result.parent.mkdir(parents=True, exist_ok=True)
    return result


def setup_logging(level: int = logging.INFO) -> None:
    """Configure a consistent console logger for scripts and notebooks."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
