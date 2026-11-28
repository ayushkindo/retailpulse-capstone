"""Tests for the schema gate and the data-quality report."""

from __future__ import annotations

import pandas as pd

from retailpulse.clean import clean_transactions
from retailpulse.validate import DataValidationError, validate_transactions, write_validation_report


def _clean(raw_transactions, config, country_reference):
    clean, _ = clean_transactions(raw_transactions, config, countries=country_reference)
    return clean


def test_validation_passes_for_clean_fixture(raw_transactions, config, country_reference):
    clean = _clean(raw_transactions, config, country_reference)
    result = validate_transactions(clean, config)
    assert result.passed
    assert set(result.checks["Status"]).issubset({"PASS", "WARN"})
    assert result.summary["rows"] == len(clean)
    assert result.summary["duplicate_invoice_lines"] == 0


def test_validation_flags_negative_price_as_warning(raw_transactions, config, country_reference):
    clean = _clean(raw_transactions, config, country_reference)
    clean.loc[clean.index[0], "unit_price"] = -100.0
    clean["revenue"] = clean["quantity"] * clean["unit_price"]
    result = validate_transactions(clean, config)
    assert result.passed
    warning = result.checks.set_index("Check").loc["Negative prices flagged (warning)"]
    assert warning["Status"] == "WARN"


def test_validation_blocks_excess_missing_customers(raw_transactions, config, country_reference):
    clean = _clean(raw_transactions, config, country_reference)
    clean["customer_id"] = pd.NA
    clean["is_missing_customer"] = True
    config["validation"]["max_missing_customer_id"] = 0.10
    result = validate_transactions(clean, config)
    assert not result.passed
    assert any("Customer ID" in error for error in result.errors)


def test_validation_raise_on_fail(raw_transactions, config, country_reference):
    clean = _clean(raw_transactions, config, country_reference)
    clean["customer_id"] = pd.NA
    clean["is_missing_customer"] = True
    config["validation"]["max_missing_customer_id"] = 0.10
    try:
        validate_transactions(clean, config, raise_on_fail=True)
    except DataValidationError as exc:
        assert "Customer ID" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected DataValidationError")


def test_validation_html_report_written(raw_transactions, config, country_reference, tmp_path):
    clean = _clean(raw_transactions, config, country_reference)
    result = validate_transactions(clean, config)
    path = write_validation_report(result, tmp_path / "quality.html", clean, config)
    html = path.read_text(encoding="utf-8")
    assert "RetailPulse — Data Quality Report" in html
    assert "Validation checks" in html
    assert "PASSED" in html
