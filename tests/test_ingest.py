"""Tests for ingestion helpers and API fallback behaviour."""

from __future__ import annotations

import pandas as pd
import pytest

from retailpulse.ingest import download as download_module
from retailpulse.ingest.api import (
    COUNTRY_ALIASES,
    FALLBACK_REGIONS,
    _fallback_frame,
    enrich_country_region,
    fetch_countries,
)
from retailpulse.ingest.download import create_sample, normalize_raw_columns


def test_create_sample_keeps_rows_and_customers(raw_transactions, config):
    config["data"]["sample_rows"] = 20
    config["data"]["sample_customers"] = 4
    sample = create_sample(raw_transactions, config)
    assert len(sample) <= 20
    assert sample["customer_id"].nunique(dropna=True) >= 2
    assert sample["invoice_date"].is_monotonic_increasing


def test_create_sample_is_deterministic(raw_transactions, config):
    config["data"]["sample_rows"] = 20
    config["data"]["sample_customers"] = 4
    first = create_sample(raw_transactions, config)
    second = create_sample(raw_transactions, config)
    pd.testing.assert_frame_equal(first, second)


def test_download_file_reuses_existing_file(tmp_path):
    path = tmp_path / "already.zip"
    path.write_bytes(b"cached")
    result = download_module.download_file("https://example.invalid/none.zip", path)
    assert result == path
    assert path.read_bytes() == b"cached"


def test_country_aliases_cover_uci_variants():
    assert COUNTRY_ALIASES["EIRE"] == "Ireland"
    assert COUNTRY_ALIASES["USA"] == "United States"
    assert COUNTRY_ALIASES["CHANNEL ISLANDS"] == "Jersey"
    assert "Unknown" in FALLBACK_REGIONS


def test_fallback_country_frame_is_complete():
    frame = _fallback_frame()
    assert not frame.empty
    assert {"country_name", "region", "source"}.issubset(frame.columns)
    assert (frame["source"] == "fallback").all()


def test_enrich_country_region_preserves_unknown_and_adds_canonical():
    frame = pd.DataFrame({"country": ["EIRE", "USA", "Atlantis"]})
    enriched = enrich_country_region(frame, countries=None)
    assert enriched["country_canonical"].tolist() == ["Ireland", "United States", "Atlantis"]
    assert enriched.loc[2, "country_region"] == "Unknown"
    assert enriched.loc[2, "country_subregion"] == "Unknown"


def test_fetch_countries_uses_cache_without_network(tmp_path, monkeypatch):
    cache = tmp_path / "countries.json"
    cache.write_text('[{"country_name":"Ireland","region":"Europe"}]', encoding="utf-8")

    def fail(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("network should not be used")

    monkeypatch.setattr(download_module.requests, "get", fail)
    frame = fetch_countries("https://example.invalid", cache)
    assert frame.loc[0, "country_name"] == "Ireland"


def test_fetch_countries_falls_back_offline(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr("retailpulse.ingest.api.requests.get", fail)
    monkeypatch.setattr("retailpulse.ingest.api.time.sleep", lambda _: None)
    frame = fetch_countries("https://example.invalid", tmp_path / "countries.json", retries=1)
    assert (frame["source"] == "fallback").all()


def test_normalize_raw_columns_handles_missing_optional_columns():
    frame = pd.DataFrame(
        {
            "Invoice": ["1"],
            "StockCode": ["A"],
            "Quantity": [1],
            "InvoiceDate": ["2010-01-01"],
            "Price": [1.0],
        }
    )
    normalized = normalize_raw_columns(frame)
    assert normalized.loc[0, "description"] is pd.NA
    assert normalized.loc[0, "country"] is pd.NA


@pytest.mark.parametrize("value", ["EIRE", "eire", " Eire "])
def test_enrich_country_region_is_case_insensitive(value):
    frame = pd.DataFrame({"country": [value]})
    enriched = enrich_country_region(frame, countries=None)
    assert enriched.loc[0, "country_canonical"] == "Ireland"
