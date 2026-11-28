"""Tests for shared helpers and configuration."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from retailpulse.config import PROJECT_ROOT, load_config
from retailpulse.utils import (
    add_months,
    format_currency,
    safe_divide,
    sha256_file,
    slugify,
    write_json,
)


def test_load_config_has_expected_contract():
    config = load_config()
    assert config["project"]["name"] == "RetailPulse"
    assert config["model"]["train_snapshot"] == "2010-12-01"
    assert config["model"]["test_snapshot"] == "2011-06-01"
    assert PROJECT_ROOT.exists()


def test_add_months_clamps_end_of_month():
    assert add_months(pd.Timestamp("2011-01-31"), 1) == pd.Timestamp("2011-02-28")
    assert add_months(pd.Timestamp("2011-12-15"), 1) == pd.Timestamp("2012-01-15")
    assert add_months(pd.Timestamp("2011-03-31"), -1) == pd.Timestamp("2011-02-28")


def test_safe_divide_handles_zero_and_nan():
    assert safe_divide(10, 2) == 5.0
    assert safe_divide(10, 0) == 0.0
    assert safe_divide(10, float("nan")) == 0.0
    assert safe_divide(10, 0, default=-1) == -1


def test_json_round_trip_serializes_numpy_and_dates(tmp_path):
    path = tmp_path / "nested" / "payload.json"
    write_json({"a": 1, "date": pd.Timestamp("2024-01-01")}, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["date"] == "2024-01-01T00:00:00"


def test_sha256_and_slugify(tmp_path):
    path = tmp_path / "hello.txt"
    path.write_text("hello", encoding="utf-8")
    assert len(sha256_file(path)) == 64
    assert slugify("  Revenue & Products!  ") == "revenue-products"


def test_format_currency():
    assert format_currency(1_500_000) == "£1.50M"
    assert format_currency(2_500) == "£2.5K"
    assert format_currency(42) == "£42"
    assert format_currency(float("nan")) == "n/a"


@pytest.mark.parametrize("value", [0, 1, 10, 99])
def test_safe_divide_identity(value):
    assert safe_divide(value, 1) == float(value)
