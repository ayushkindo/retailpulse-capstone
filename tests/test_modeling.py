"""Tests for the modelling pipeline, metrics, and exported prediction contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from retailpulse.clean import clean_transactions
from retailpulse.features import build_train_test, feature_columns
from retailpulse.modeling import (
    _model_specs,
    build_pipeline,
    choose_threshold,
    evaluate_model,
    predict_frame,
)


@pytest.fixture()
def snapshot_frames(raw_transactions, config, country_reference):
    clean, _ = clean_transactions(raw_transactions, config, countries=country_reference)
    train, test, _ = build_train_test(clean, config)
    columns = feature_columns()
    all_columns = columns["numeric"] + columns["categorical"] + columns["text"]
    return train[all_columns], train["churn"], test[all_columns], test["churn"]


def test_build_pipeline_fits_and_predicts(snapshot_frames, config):
    X_train, y_train, X_test, _ = snapshot_frames
    model = LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")
    pipeline = build_pipeline(model, config, use_smote=False, y_train=y_train)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    assert len(probabilities) == len(X_test)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_smote_pipeline_handles_minority_class(snapshot_frames, config):
    X_train, y_train, X_test, _ = snapshot_frames
    model = LogisticRegression(max_iter=2000, solver="liblinear")
    pipeline = build_pipeline(model, config, use_smote=True, y_train=y_train)
    pipeline.fit(X_train, y_train)
    assert pipeline.predict_proba(X_test).shape == (len(X_test), 2)


def test_choose_threshold_returns_ordered_values():
    y_true = pd.Series([0, 0, 1, 1, 0, 1, 0, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.6])
    thresholds = choose_threshold(y_true, probabilities, recall_target=0.5)
    assert 0 <= thresholds["f1_threshold"] <= 1
    assert 0 <= thresholds["recall_target_threshold"] <= 1
    assert thresholds["best_f1"] > 0


def test_evaluate_model_writes_evidence(snapshot_frames, config, tmp_path):
    X_train, y_train, X_test, y_test = snapshot_frames
    model = LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")
    pipeline = build_pipeline(model, config, use_smote=False, y_train=y_train)
    pipeline.fit(X_train, y_train)
    metrics, paths = evaluate_model(pipeline, X_test, y_test, config, tmp_path, "test_model")
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["pr_auc"] <= 1
    assert "f1_threshold" in metrics
    assert (tmp_path / "test_model_confusion_matrix.png").exists()
    assert (tmp_path / "test_model_thresholds.csv").exists()
    assert "confusion_matrix" in paths


def test_predict_frame_returns_probability_and_band(snapshot_frames, config):
    X_train, y_train, X_test, _ = snapshot_frames
    model = LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")
    pipeline = build_pipeline(model, config, use_smote=False, y_train=y_train)
    pipeline.fit(X_train, y_train)
    scored = predict_frame(pipeline, X_test)
    assert "churn_probability" in scored.columns
    assert "risk_band" in scored.columns
    assert scored["churn_probability"].between(0, 1).all()


def test_model_specs_cover_baseline_and_imbalance_variants():
    specs = _model_specs({"model": {"random_state": 42}})
    assert "dummy" in specs
    assert "logistic" in specs
    assert "random_forest" in specs
    assert "hist_gradient_boosting" in specs
    assert any(use_smote for _, use_smote in specs.values())


def test_predict_frame_rejects_missing_features(snapshot_frames, config):
    X_train, y_train, _, _ = snapshot_frames
    model = LogisticRegression(max_iter=2000, solver="liblinear")
    pipeline = build_pipeline(model, config, use_smote=False, y_train=y_train)
    pipeline.fit(X_train, y_train)
    with pytest.raises(ValueError, match="Missing required feature columns"):
        predict_frame(pipeline, X_train.drop(columns=["recency_days"]))
