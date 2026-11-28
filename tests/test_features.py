"""Tests for leakage-safe snapshot features, labels, RFM, and risk bands."""

from __future__ import annotations

import pandas as pd

from retailpulse.clean import clean_transactions
from retailpulse.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TEXT_FEATURE,
    add_rfm_segments,
    add_risk_bands,
    build_customer_features,
    build_snapshot_dataset,
    build_train_test,
    feature_columns,
    feature_data_dictionary,
)


def _clean(raw_transactions, config, country_reference):
    clean, _ = clean_transactions(raw_transactions, config, countries=country_reference)
    return clean


def test_customer_features_exclude_future_transactions(raw_transactions, config, country_reference):
    clean = _clean(raw_transactions, config, country_reference)
    features = build_customer_features(clean, "2010-12-01", config)
    customer_3 = features.set_index("customer_id").loc[3]
    # Two pre-snapshot invoices of £21 each. The 2010-12-15 invoice is future data.
    assert customer_3["frequency_orders"] == 2
    assert customer_3["monetary_total"] == 42.0
    assert customer_3["recency_days"] == 78
    assert "future_revenue" not in features.columns
    assert set(feature_columns()["numeric"]).issubset(features.columns)


def test_churn_labels_use_only_future_window(raw_transactions, config, country_reference):
    clean = _clean(raw_transactions, config, country_reference)
    dataset = build_snapshot_dataset(clean, "2010-12-01", config)
    labels = dataset.set_index("customer_id")["churn"]
    assert labels.loc[2] == 1  # no future purchase
    assert labels.loc[3] == 0  # purchases in Dec 2010 and Mar 2011
    assert labels.loc[4] == 1  # next purchase is outside the six-month label window
    assert dataset["future_orders"].notna().all()
    assert (dataset.loc[dataset["churn"] == 0, "future_orders"] > 0).all()
    assert (dataset.loc[dataset["churn"] == 1, "future_orders"] == 0).all()


def test_out_of_time_split_is_not_random(raw_transactions, config, country_reference):
    clean = _clean(raw_transactions, config, country_reference)
    train, test, metadata = build_train_test(clean, config)
    assert metadata["train_snapshot"] == "2010-12-01"
    assert metadata["test_snapshot"] == "2011-06-01"
    assert len(train) == 8
    assert len(test) == 8
    assert train["snapshot_date"].unique().tolist() == ["2010-12-01"]
    assert test["snapshot_date"].unique().tolist() == ["2011-06-01"]
    assert 0 < train["churn"].mean() < 1
    assert 0 < test["churn"].mean() < 1


def test_snapshot_dataset_has_no_label_columns_as_features(raw_transactions, config, country_reference):
    clean = _clean(raw_transactions, config, country_reference)
    dataset = build_snapshot_dataset(clean, "2010-12-01", config)
    columns = feature_columns()
    model_columns = columns["numeric"] + columns["categorical"] + columns["text"]
    assert "churn" not in model_columns
    assert "future_orders" not in model_columns
    assert "future_revenue" not in model_columns
    assert set(model_columns).issubset(dataset.columns)


def test_rfm_segments_and_risk_bands(raw_transactions, config, country_reference):
    clean = _clean(raw_transactions, config, country_reference)
    dataset = build_snapshot_dataset(clean, "2011-06-01", config)
    rfm = add_rfm_segments(dataset)
    assert set(["r_score", "f_score", "m_score", "rfm_score", "rfm_segment"]).issubset(rfm.columns)
    assert rfm["rfm_segment"].notna().all()
    probabilities = pd.Series([0.1, 0.4, 0.7, 0.9] * 2)
    scored = add_risk_bands(rfm, probabilities, config)
    assert set(scored["risk_band"].dropna().unique()) == {"Low", "Medium", "High"}


def test_feature_data_dictionary_covers_model_contract():
    dictionary = feature_data_dictionary()
    names = set(dictionary["Feature"])
    assert set(NUMERIC_FEATURES).issubset(names)
    assert set(CATEGORICAL_FEATURES).issubset(names)
    assert TEXT_FEATURE in names
    assert "churn" in names
