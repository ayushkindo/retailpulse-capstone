"""Shared deterministic fixtures for the RetailPulse test suite."""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from retailpulse.config import load_config


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["_project_root"] = str(tmp_path)
    cfg["validation"]["min_rows"] = 5
    cfg["cleaning"]["min_invoice_date"] = "2009-01-01"
    cfg["cleaning"]["max_invoice_date"] = "2012-12-31"
    cfg["features"]["min_orders_observation"] = 1
    cfg["model"]["n_iter_search"] = 2
    cfg["model"]["cv_folds"] = 2
    return cfg


def _invoice_rows(customer_id: int, invoice_no: str, when: str, country: str = "United Kingdom") -> list[dict]:
    return [
        {
            "invoice_no": invoice_no,
            "stock_code": "MUG01",
            "description": "WHITE HANGING HEART MUG",
            "quantity": 2,
            "invoice_date": pd.Timestamp(when),
            "unit_price": 4.5,
            "customer_id": customer_id,
            "country": country,
        },
        {
            "invoice_no": invoice_no,
            "stock_code": "BAG02",
            "description": "RED RETROSPOT BAG",
            "quantity": 1,
            "invoice_date": pd.Timestamp(when),
            "unit_price": 12.0,
            "customer_id": customer_id,
            "country": country,
        },
    ]


@pytest.fixture()
def raw_transactions() -> pd.DataFrame:
    """Small but deliberately realistic transaction table with future labels."""
    purchases = {
        1: ["2010-01-15", "2010-06-10", "2011-02-20"],
        2: ["2010-02-11", "2010-08-19"],
        3: ["2010-03-05", "2010-09-14", "2010-12-15", "2011-03-22"],
        4: ["2010-04-07", "2010-10-21", "2011-07-18"],
        5: ["2010-05-02", "2010-11-11", "2011-01-09", "2011-08-30"],
        6: ["2010-09-09", "2011-04-14", "2011-09-02"],
        7: ["2010-07-16", "2011-05-25"],
        8: ["2010-10-03", "2011-02-14", "2011-10-11"],
    }
    rows: list[dict] = []
    invoice_counter = 1000
    for customer_id, dates in purchases.items():
        country = "EIRE" if customer_id == 3 else "United Kingdom"
        for when in dates:
            invoice_counter += 1
            rows.extend(_invoice_rows(customer_id, f"INV{invoice_counter}", when, country=country))
    # A return row and an anonymous row keep the cleaning flags exercised.
    rows.append(
        {
            "invoice_no": "C2000",
            "stock_code": "MUG01",
            "description": "WHITE HANGING HEART MUG",
            "quantity": -1,
            "invoice_date": pd.Timestamp("2010-08-20"),
            "unit_price": 4.5,
            "customer_id": 2,
            "country": "United Kingdom",
        }
    )
    rows.append(
        {
            "invoice_no": "INV2001",
            "stock_code": "MUG01",
            "description": "WHITE HANGING HEART MUG",
            "quantity": 1,
            "invoice_date": pd.Timestamp("2010-09-01"),
            "unit_price": 4.5,
            "customer_id": None,
            "country": "United Kingdom",
        }
    )
    frame = pd.DataFrame(rows)
    frame["invoice_date"] = pd.to_datetime(frame["invoice_date"])
    return frame


@pytest.fixture()
def country_reference() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"country_name": "United Kingdom", "cca2": "GB", "region": "Europe & Central Asia", "subregion": "Northern Europe", "source": "test"},
            {"country_name": "Ireland", "cca2": "IE", "region": "Europe & Central Asia", "subregion": "Northern Europe", "source": "test"},
        ]
    )
