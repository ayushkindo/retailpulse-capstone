"""Leakage-safe customer feature engineering and churn labels."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from retailpulse.clean import build_customer_text
from retailpulse.utils import add_months, safe_divide

LOGGER = logging.getLogger(__name__)

NUMERIC_FEATURES = [
    "recency_days",
    "tenure_days",
    "frequency_orders",
    "monetary_total",
    "avg_order_value",
    "items_total",
    "items_per_order",
    "unique_products",
    "avg_unit_price",
    "max_order_value",
    "avg_basket_items",
    "purchase_interval_mean",
    "purchase_interval_std",
    "weekend_order_share",
    "q4_revenue_share",
    "nov_dec_revenue_share",
    "orders_last_30d",
    "orders_last_90d",
    "monetary_last_90d",
    "return_rate",
    "cancellation_rate",
]
CATEGORICAL_FEATURES = ["country", "country_region"]
TEXT_FEATURE = "product_text"
ID_COLUMNS = ["customer_id", "snapshot_date", "churn", "future_orders", "future_revenue"]


def feature_columns() -> dict[str, list[str]]:
    return {
        "numeric": NUMERIC_FEATURES.copy(),
        "categorical": CATEGORICAL_FEATURES.copy(),
        "text": [TEXT_FEATURE],
    }


def _mode_or_unknown(series: pd.Series) -> str:
    modes = series.dropna().mode()
    return str(modes.iloc[0]) if not modes.empty else "Unknown"


def _safe_interval(series: pd.Series, stat: str) -> float:
    dates = pd.Series(series).dropna().drop_duplicates().sort_values()
    if len(dates) < 2:
        return 0.0
    diffs = dates.diff().dt.days.dropna()
    if diffs.empty:
        return 0.0
    return float(diffs.mean() if stat == "mean" else diffs.std(ddof=0))


def build_customer_features(
    clean: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build features using only transactions strictly before the snapshot date."""
    snapshot = pd.Timestamp(snapshot_date)
    observation_months = int(config["features"]["observation_months"])
    start = add_months(snapshot, -observation_months)
    text_max_chars = int(config["features"]["text_max_chars"])

    base = clean.dropna(subset=["customer_id"]).copy()
    base["customer_id"] = base["customer_id"].astype("int64")
    window = base[(base["invoice_date"] >= start) & (base["invoice_date"] < snapshot)]
    sales = window[
        (window["quantity"] > 0) & (window["unit_price"] > 0) & (~window["is_cancellation"])
    ].copy()
    if sales.empty:
        LOGGER.warning("No sales in observation window for snapshot %s", snapshot.date())
        return pd.DataFrame(columns=["customer_id", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TEXT_FEATURE])

    grouped = sales.groupby("customer_id", observed=True)
    features = grouped.agg(
        first_purchase=("invoice_date", "min"),
        last_purchase=("invoice_date", "max"),
        frequency_orders=("invoice_no", "nunique"),
        monetary_total=("revenue", "sum"),
        items_total=("quantity", "sum"),
        unique_products=("stock_code", "nunique"),
        avg_unit_price=("unit_price", "mean"),
        country=("country", _mode_or_unknown),
        country_region=("country_region", _mode_or_unknown),
    ).reset_index()

    features["recency_days"] = (snapshot - features["last_purchase"]).dt.days
    features["tenure_days"] = (snapshot - features["first_purchase"]).dt.days
    features["avg_order_value"] = features["monetary_total"] / features["frequency_orders"].replace(0, np.nan)
    features["items_per_order"] = features["items_total"] / features["frequency_orders"].replace(0, np.nan)

    invoice_totals = (
        sales.groupby(["customer_id", "invoice_no"], observed=True)
        .agg(order_revenue=("revenue", "sum"), order_items=("quantity", "sum"), weekend=("is_weekend", "max"))
        .reset_index()
    )
    order_stats = (
        invoice_totals.groupby("customer_id", observed=True)
        .agg(
            max_order_value=("order_revenue", "max"),
            avg_basket_items=("order_items", "mean"),
            weekend_order_share=("weekend", "mean"),
        )
        .reset_index()
    )
    features = features.merge(order_stats, on="customer_id", how="left")

    interval_stats = (
        sales.groupby("customer_id", observed=True)["invoice_date"]
        .agg(
            purchase_interval_mean=lambda s: _safe_interval(s, "mean"),
            purchase_interval_std=lambda s: _safe_interval(s, "std"),
        )
        .reset_index()
    )
    features = features.merge(interval_stats, on="customer_id", how="left")

    q4 = sales.assign(is_q4=sales["invoice_month"].isin([10, 11, 12]))
    nov_dec = sales.assign(is_nov_dec=sales["invoice_month"].isin([11, 12]))
    seasonality = (
        q4.groupby("customer_id", observed=True)
        .apply(lambda g: safe_divide(g.loc[g["is_q4"], "revenue"].sum(), g["revenue"].sum()), include_groups=False)
        .rename("q4_revenue_share")
        .reset_index()
    )
    seasonality = seasonality.merge(
        nov_dec.groupby("customer_id", observed=True)
        .apply(
            lambda g: safe_divide(g.loc[g["is_nov_dec"], "revenue"].sum(), g["revenue"].sum()),
            include_groups=False,
        )
        .rename("nov_dec_revenue_share")
        .reset_index(),
        on="customer_id",
        how="left",
    )
    features = features.merge(seasonality, on="customer_id", how="left")

    recent_30 = sales[sales["invoice_date"] >= snapshot - pd.Timedelta(days=30)]
    recent_90 = sales[sales["invoice_date"] >= snapshot - pd.Timedelta(days=90)]
    features = features.merge(
        recent_30.groupby("customer_id", observed=True)["invoice_no"].nunique().rename("orders_last_30d").reset_index(),
        on="customer_id",
        how="left",
    )
    features = features.merge(
        recent_90.groupby("customer_id", observed=True)
        .agg(orders_last_90d=("invoice_no", "nunique"), monetary_last_90d=("revenue", "sum"))
        .reset_index(),
        on="customer_id",
        how="left",
    )

    returns = window[window["is_return"]].copy()
    return_stats = (
        returns.groupby("customer_id", observed=True)["quantity"]
        .apply(lambda s: float(s.abs().sum()))
        .rename("returned_items")
        .reset_index()
    )
    features = features.merge(return_stats, on="customer_id", how="left")
    features["returned_items"] = features["returned_items"].fillna(0)
    features["return_rate"] = features["returned_items"] / (
        features["items_total"] + features["returned_items"]
    ).replace(0, np.nan)

    all_window = window
    cancellation_stats = (
        all_window.groupby("customer_id", observed=True)
        .agg(
            cancellation_count=("is_cancellation", "sum"),
            invoice_count=("invoice_no", "nunique"),
        )
        .reset_index()
    )
    features = features.merge(cancellation_stats, on="customer_id", how="left")
    features["cancellation_rate"] = features["cancellation_count"] / features["invoice_count"].replace(0, np.nan)

    text = build_customer_text(sales, max_chars=text_max_chars)
    features = features.merge(text, on="customer_id", how="left")

    for column in NUMERIC_FEATURES:
        if column not in features.columns:
            features[column] = 0.0
        features[column] = pd.to_numeric(features[column], errors="coerce").fillna(0.0)
    features[TEXT_FEATURE] = features[TEXT_FEATURE].fillna("")
    features["country"] = features["country"].fillna("Unknown")
    features["country_region"] = features["country_region"].fillna("Unknown")
    features["snapshot_date"] = snapshot.strftime("%Y-%m-%d")

    keep = ["customer_id", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TEXT_FEATURE, "snapshot_date"]
    features = features[keep].reset_index(drop=True)
    LOGGER.info(
        "Features for %s: %s customers × %s columns",
        snapshot.date(),
        f"{len(features):,}",
        len(features.columns),
    )
    return features


def build_churn_labels(
    clean: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    config: dict[str, Any],
    eligible_customers: pd.Series | list[int] | None = None,
) -> pd.DataFrame:
    """Label churn from the future window, never from the observation window."""
    snapshot = pd.Timestamp(snapshot_date)
    label_end = add_months(snapshot, int(config["features"]["label_months"]))
    base = clean.dropna(subset=["customer_id"]).copy()
    base["customer_id"] = base["customer_id"].astype("int64")

    if eligible_customers is None:
        eligible = base.loc[
            (base["invoice_date"] >= add_months(snapshot, -int(config["features"]["observation_months"])))
            & (base["invoice_date"] < snapshot)
            & (base["quantity"] > 0)
            & (base["unit_price"] > 0)
            & (~base["is_cancellation"]),
            "customer_id",
        ].unique()
    else:
        eligible = pd.Series(eligible_customers).astype("int64").unique()

    future = base[
        (base["customer_id"].isin(eligible))
        & (base["invoice_date"] >= snapshot)
        & (base["invoice_date"] < label_end)
        & (base["quantity"] > 0)
        & (base["unit_price"] > 0)
        & (~base["is_cancellation"])
    ]
    future_stats = (
        future.groupby("customer_id", observed=True)
        .agg(future_orders=("invoice_no", "nunique"), future_revenue=("revenue", "sum"))
        .reset_index()
    )
    labels = pd.DataFrame({"customer_id": eligible})
    labels = labels.merge(future_stats, on="customer_id", how="left")
    labels[["future_orders", "future_revenue"]] = labels[["future_orders", "future_revenue"]].fillna(0)
    labels["churn"] = (labels["future_orders"] == 0).astype("int8")
    labels["label_window_start"] = snapshot.strftime("%Y-%m-%d")
    labels["label_window_end"] = label_end.strftime("%Y-%m-%d")
    LOGGER.info(
        "Labels for %s: %s customers, churn rate %.1f%%",
        snapshot.date(),
        f"{len(labels):,}",
        labels["churn"].mean() * 100,
    )
    return labels


def build_snapshot_dataset(
    clean: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Combine observation-window features with future-window churn labels."""
    features = build_customer_features(clean, snapshot_date, config)
    if features.empty:
        return features
    labels = build_churn_labels(clean, snapshot_date, config, features["customer_id"])
    dataset = features.merge(labels, on="customer_id", how="left")
    min_orders = int(config["features"]["min_orders_observation"])
    dataset = dataset[dataset["frequency_orders"] >= min_orders].copy()
    dataset["churn"] = dataset["churn"].fillna(1).astype("int8")
    return dataset.reset_index(drop=True)


def build_train_test(
    clean: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build an out-of-time train/test split from two snapshots."""
    train_snapshot = config["model"]["train_snapshot"]
    test_snapshot = config["model"]["test_snapshot"]
    train = build_snapshot_dataset(clean, train_snapshot, config)
    test = build_snapshot_dataset(clean, test_snapshot, config)
    metadata = {
        "train_snapshot": train_snapshot,
        "test_snapshot": test_snapshot,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_churn_rate": float(train["churn"].mean()) if len(train) else None,
        "test_churn_rate": float(test["churn"].mean()) if len(test) else None,
        "observation_months": int(config["features"]["observation_months"]),
        "label_months": int(config["features"]["label_months"]),
    }
    LOGGER.info("Train/test split: %s", metadata)
    return train, test, metadata


def _rfm_score(series: pd.Series, ascending: bool) -> pd.Series:
    if series.nunique(dropna=True) < 2:
        return pd.Series(3, index=series.index, dtype="int64")
    ranks = series.rank(method="first", ascending=ascending)
    try:
        binned = pd.qcut(ranks, 5, labels=False, duplicates="drop")
    except ValueError:
        binned = pd.cut(ranks, bins=5, labels=False)
    return (binned.fillna(0).astype(int) + 1).clip(1, 5)


def add_rfm_segments(features: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable RFM scores and business-friendly segment names."""
    result = features.copy()
    result["r_score"] = _rfm_score(result["recency_days"], ascending=False)
    result["f_score"] = _rfm_score(result["frequency_orders"], ascending=True)
    result["m_score"] = _rfm_score(result["monetary_total"], ascending=True)
    result["rfm_score"] = (
        result["r_score"].astype(str) + result["f_score"].astype(str) + result["m_score"].astype(str)
    )

    def segment(row: pd.Series) -> str:
        r, f, m = int(row["r_score"]), int(row["f_score"]), int(row["m_score"])
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        if f >= 4 and m >= 3:
            return "Loyal"
        if r >= 4 and f <= 2:
            return "New / Promising"
        if r <= 2 and (f >= 3 or m >= 3):
            return "At Risk"
        if r <= 2 and f <= 2:
            return "Hibernating"
        return "Need Attention"

    result["rfm_segment"] = result.apply(segment, axis=1)
    return result


def add_risk_bands(
    features: pd.DataFrame,
    probabilities: np.ndarray | pd.Series,
    config: dict[str, Any],
) -> pd.DataFrame:
    result = features.copy()
    result["churn_probability"] = np.asarray(probabilities, dtype=float)
    high = float(config["dashboard"]["risk_threshold_high"])
    medium = float(config["dashboard"]["risk_threshold_medium"])
    result["risk_band"] = pd.cut(
        result["churn_probability"],
        bins=[-0.001, medium, high, 1.0],
        labels=["Low", "Medium", "High"],
    ).astype("string")
    return result


def feature_data_dictionary() -> pd.DataFrame:
    descriptions = {
        "recency_days": "Days since the customer's last purchase in the observation window.",
        "tenure_days": "Days between first and snapshot purchase.",
        "frequency_orders": "Distinct invoices in the observation window.",
        "monetary_total": "Total revenue from the customer in the observation window.",
        "avg_order_value": "Mean revenue per invoice.",
        "items_total": "Total units purchased.",
        "items_per_order": "Mean units per invoice.",
        "unique_products": "Distinct stock codes purchased.",
        "avg_unit_price": "Mean unit price paid.",
        "max_order_value": "Largest single invoice value.",
        "avg_basket_items": "Mean units per basket.",
        "purchase_interval_mean": "Mean days between distinct purchase dates.",
        "purchase_interval_std": "Standard deviation of days between purchases.",
        "weekend_order_share": "Share of orders placed on Saturday or Sunday.",
        "q4_revenue_share": "Share of revenue earned in Oct–Dec.",
        "nov_dec_revenue_share": "Share of revenue earned in Nov–Dec.",
        "orders_last_30d": "Orders in the 30 days before the snapshot.",
        "orders_last_90d": "Orders in the 90 days before the snapshot.",
        "monetary_last_90d": "Revenue in the 90 days before the snapshot.",
        "return_rate": "Returned units divided by purchased plus returned units.",
        "cancellation_rate": "Cancelled invoices divided by all invoices.",
        "country": "Most frequent customer country.",
        "country_region": "World Bank region for the customer country (API enriched).",
        "product_text": "Concatenated product descriptions purchased in the observation window (TF-IDF input).",
        "churn": "Target: 1 when the customer has no purchase in the future label window.",
        "future_orders": "Orders in the label window (evaluation only; never a feature).",
        "future_revenue": "Revenue in the label window (evaluation only; never a feature).",
        "snapshot_date": "Feature cutoff date.",
    }
    rows = [
        {"Feature": name, "Type": "numeric" if name in NUMERIC_FEATURES else "categorical/text/target", "Description": description}
        for name, description in descriptions.items()
    ]
    return pd.DataFrame(rows)
