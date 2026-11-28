"""Tests for cleaning, normalization, and country enrichment."""

from __future__ import annotations

import pandas as pd

from retailpulse.clean import (
    build_customer_text,
    clean_transactions,
    derive_product_category,
    revenue_transactions,
    sales_transactions,
)
from retailpulse.ingest.api import enrich_country_region
from retailpulse.ingest.download import normalize_raw_columns


def test_normalize_raw_columns_maps_uci_names():
    raw = pd.DataFrame(
        {
            "Invoice": [489465],
            "StockCode": ["MUG01"],
            "Description": [" White  Mug "],
            "Quantity": [2],
            "InvoiceDate": ["2010-01-01 10:00"],
            "Price": [4.5],
            "Customer ID": [12345.0],
            "Country": ["United Kingdom"],
        }
    )
    normalized = normalize_raw_columns(raw, source_sheet="Year 2010-2011")
    assert normalized.loc[0, "invoice_no"] == "489465"
    assert normalized.loc[0, "description"] == "White Mug"
    assert normalized.loc[0, "customer_id"] == 12345
    assert normalized.loc[0, "source_sheet"] == "Year 2010-2011"


def test_clean_transactions_flags_and_derives(raw_transactions, config, country_reference):
    clean, log = clean_transactions(raw_transactions, config, countries=country_reference)
    assert len(clean) == len(raw_transactions)
    assert log["output_rows"] == len(clean)
    assert set(["is_return", "is_cancellation", "is_missing_customer", "revenue"]).issubset(clean.columns)
    assert (clean["revenue"] - clean["quantity"] * clean["unit_price"]).abs().max() < 1e-9
    assert clean.loc[clean["invoice_no"] == "C2000", "is_return"].all()
    assert clean.loc[clean["invoice_no"] == "C2000", "is_cancellation"].all()
    assert clean.loc[clean["customer_id"].isna(), "is_missing_customer"].all()
    assert set(clean["invoice_weekday"].unique()).issubset(set(range(7)))
    assert clean["product_category"].notna().all()


def test_country_alias_enrichment(raw_transactions, config, country_reference):
    clean, _ = clean_transactions(raw_transactions, config, countries=country_reference)
    ireland = clean.loc[clean["country"] == "EIRE"]
    assert not ireland.empty
    assert (ireland["country_region"] == "Europe & Central Asia").all()


def test_enrich_country_region_without_reference_uses_fallback():
    frame = pd.DataFrame({"country": ["United Kingdom", "United States", "Atlantis"]})
    enriched = enrich_country_region(frame, countries=None)
    assert enriched.loc[0, "country_region"] == "Europe & Central Asia"
    assert enriched.loc[1, "country_region"] == "North America"
    assert enriched.loc[2, "country_region"] == "Unknown"


def test_sales_and_revenue_views_exclude_anonymous_and_cancellations(raw_transactions, config, country_reference):
    clean, _ = clean_transactions(raw_transactions, config, countries=country_reference)
    sales = sales_transactions(clean)
    revenue = revenue_transactions(clean)
    assert sales["customer_id"].notna().all()
    assert not sales["is_cancellation"].any()
    assert (sales["quantity"] > 0).all()
    assert revenue["customer_id"].isna().any()
    assert not revenue["is_cancellation"].any()


def test_product_category_rules():
    categories = derive_product_category(pd.Series(["CHRISTMAS SANTA MUG", "RED PURSE", "PLAIN WIDGET"]))
    assert categories.tolist() == ["Christmas", "Bags & Accessories", "Other"]


def test_build_customer_text_is_unique_and_truncated(raw_transactions, config, country_reference):
    clean, _ = clean_transactions(raw_transactions, config, countries=country_reference)
    text = build_customer_text(sales_transactions(clean), max_chars=25)
    assert text["product_text"].str.len().max() <= 25
    assert text["customer_id"].is_unique
