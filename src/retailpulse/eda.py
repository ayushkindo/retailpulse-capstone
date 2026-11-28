"""Exploratory analysis and publication-quality figures."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from retailpulse.clean import revenue_transactions
from retailpulse.features import NUMERIC_FEATURES, add_rfm_segments
from retailpulse.utils import month_start, safe_divide, write_json

LOGGER = logging.getLogger(__name__)

PALETTE = {
    "ink": "#12263a",
    "teal": "#0f766e",
    "amber": "#b45309",
    "coral": "#c2410c",
    "slate": "#64748b",
    "light": "#e2e8f0",
    "red": "#b91c1c",
    "blue": "#1d4ed8",
}
SEGMENT_COLORS = {
    "Champions": "#0f766e",
    "Loyal": "#0e7490",
    "New / Promising": "#2563eb",
    "Need Attention": "#b45309",
    "At Risk": "#c2410c",
    "Hibernating": "#64748b",
}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "font.family": "Segoe UI",
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "figure.dpi": 120,
        }
    )


def _currency_formatter(value: float, _position: int) -> str:
    if abs(value) >= 1_000_000:
        return f"£{value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"£{value / 1_000:.0f}K"
    return f"£{value:.0f}"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Saved figure: %s", path)


def monthly_summary(clean: pd.DataFrame) -> pd.DataFrame:
    sales = revenue_transactions(clean)
    sales = sales.assign(month=month_start(sales["invoice_date"]))
    returns = clean[clean["is_return"]].assign(month=month_start(clean.loc[clean["is_return"], "invoice_date"]))
    monthly = (
        sales.groupby("month", observed=True)
        .agg(revenue=("revenue", "sum"), orders=("invoice_no", "nunique"), customers=("customer_id", "nunique"))
        .reset_index()
    )
    returns_monthly = returns.groupby("month", observed=True)["quantity"].apply(lambda s: s.abs().sum()).rename("returned_units").reset_index()
    monthly = monthly.merge(returns_monthly, on="month", how="left").fillna({"returned_units": 0})
    monthly["return_rate"] = monthly["returned_units"] / (
        monthly["returned_units"] + sales.groupby("month", observed=True)["quantity"].sum().values
    )
    monthly["aov"] = monthly["revenue"] / monthly["orders"].replace(0, np.nan)
    return monthly


def plot_monthly_revenue(clean: pd.DataFrame, path: Path) -> pd.DataFrame:
    monthly = monthly_summary(clean)
    fig, ax1 = plt.subplots(figsize=(12, 5.2))
    ax1.plot(monthly["month"], monthly["revenue"], color=PALETTE["teal"], linewidth=2.6, marker="o", markersize=4)
    ax1.fill_between(monthly["month"], monthly["revenue"], color=PALETTE["teal"], alpha=0.10)
    ax1.set_title("Revenue peaks in Q4, with a strong November–December seasonal lift")
    ax1.set_ylabel("Revenue")
    ax1.yaxis.set_major_formatter(FuncFormatter(_currency_formatter))
    ax1.tick_params(axis="x", rotation=35)
    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["orders"], color=PALETTE["amber"], linewidth=1.8, linestyle="--", alpha=0.9)
    ax2.set_ylabel("Orders")
    ax2.grid(False)
    ax1.text(
        0.01,
        0.95,
        "Solid: revenue   ·   dashed: orders",
        transform=ax1.transAxes,
        fontsize=9,
        color=PALETTE["slate"],
    )
    fig.tight_layout()
    _save(fig, path)
    return monthly


def plot_country_revenue(clean: pd.DataFrame, path: Path, html_path: Path | None = None) -> pd.DataFrame:
    sales = revenue_transactions(clean)
    country = (
        sales.groupby("country", observed=True)
        .agg(revenue=("revenue", "sum"), customers=("customer_id", "nunique"), orders=("invoice_no", "nunique"))
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    country["share"] = country["revenue"] / country["revenue"].sum()
    top = country.head(12).sort_values("revenue")
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.barh(top["country"], top["revenue"], color=[PALETTE["teal"] if c == "United Kingdom" else "#94a3b8" for c in top["country"]])
    ax.set_title("The UK dominates revenue; Germany, Ireland and France are the next markets")
    ax.set_xlabel("Revenue")
    ax.xaxis.set_major_formatter(FuncFormatter(_currency_formatter))
    for idx, value in enumerate(top["revenue"]):
        ax.text(value, idx, f"  {value / country['revenue'].sum():.1%}", va="center", fontsize=8, color=PALETTE["slate"])
    fig.tight_layout()
    _save(fig, path)

    if html_path is not None:
        plot_df = country.head(20).copy()
        fig_html = px.bar(
            plot_df.sort_values("revenue"),
            x="revenue",
            y="country",
            orientation="h",
            color="share",
            color_continuous_scale=["#ccfbf1", "#0f766e"],
            labels={"revenue": "Revenue (£)", "country": "", "share": "Share"},
            title="Revenue by country",
        )
        fig_html.update_layout(template="plotly_white", height=560, coloraxis_showscale=False)
        fig_html.write_html(html_path, include_plotlyjs="cdn")
    return country


def plot_products(clean: pd.DataFrame, figures_dir: Path, html_path: Path | None = None) -> pd.DataFrame:
    sales = revenue_transactions(clean)
    products = (
        sales.groupby(["stock_code", "description"], observed=True)
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"), orders=("invoice_no", "nunique"))
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    products["cum_share"] = products["revenue"].cumsum() / products["revenue"].sum()
    products["rank"] = np.arange(1, len(products) + 1)
    top = products.head(15).sort_values("revenue")

    fig, ax = plt.subplots(figsize=(10, 6.2))
    labels = top["description"].fillna("Unknown").str.slice(0, 46)
    ax.barh(labels, top["revenue"], color=PALETTE["teal"])
    ax.set_title("A small set of gift and homeware lines carries a large share of revenue")
    ax.set_xlabel("Revenue")
    ax.xaxis.set_major_formatter(FuncFormatter(_currency_formatter))
    fig.tight_layout()
    _save(fig, figures_dir / "03_top_products.png")

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(products["rank"], products["cum_share"], color=PALETTE["teal"], linewidth=2.4)
    ax.axhline(0.8, color=PALETTE["amber"], linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_title("Product revenue follows a Pareto pattern")
    ax.set_xlabel("Product rank (log scale)")
    ax.set_ylabel("Cumulative revenue share")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.annotate("80% of revenue", xy=(products["rank"].max() * 0.55, 0.8), color=PALETTE["amber"], fontsize=9)
    fig.tight_layout()
    _save(fig, figures_dir / "04_product_pareto.png")

    if html_path is not None:
        plot_df = top.sort_values("revenue")
        fig_html = px.bar(
            plot_df,
            x="revenue",
            y="description",
            orientation="h",
            hover_data=["units", "orders"],
            title="Top products by revenue",
            color_discrete_sequence=[PALETTE["teal"]],
        )
        fig_html.update_layout(template="plotly_white", height=600, yaxis_title="", xaxis_title="Revenue (£)")
        fig_html.write_html(html_path, include_plotlyjs="cdn")
    return products


def plot_category_mix(clean: pd.DataFrame, path: Path) -> pd.DataFrame:
    sales = revenue_transactions(clean)
    category = (
        sales.groupby("product_category", observed=True)
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"))
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 5.2))
    sns.barplot(data=category, x="revenue", y="product_category", color=PALETTE["teal"], ax=ax)
    ax.set_title("Product category mix: home, kitchen and seasonal gifting lead")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(FuncFormatter(_currency_formatter))
    fig.tight_layout()
    _save(fig, path)
    return category


def plot_returns(clean: pd.DataFrame, path: Path) -> pd.DataFrame:
    monthly = monthly_summary(clean)
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.plot(monthly["month"], monthly["return_rate"], color=PALETTE["coral"], linewidth=2.4, marker="o", markersize=4)
    ax.fill_between(monthly["month"], monthly["return_rate"], color=PALETTE["coral"], alpha=0.12)
    ax.set_title("Returns are a persistent margin risk, not a one-off anomaly")
    ax.set_ylabel("Returned units / sold units")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1%}"))
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    _save(fig, path)
    return monthly


def plot_rfm(features: pd.DataFrame, figures_dir: Path) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame()
    rfm = add_rfm_segments(features)
    summary = (
        rfm.groupby("rfm_segment", observed=True)
        .agg(customers=("customer_id", "nunique"), revenue=("monetary_total", "sum"), churn_rate=("churn", "mean"))
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(10, 5.2))
    sns.barplot(
        data=summary,
        x="rfm_segment",
        y="revenue",
        hue="rfm_segment",
        palette=SEGMENT_COLORS,
        legend=False,
        ax=ax,
    )
    ax.set_title("Champions and Loyal customers generate most of the revenue")
    ax.set_xlabel("")
    ax.set_ylabel("Revenue in observation window")
    ax.yaxis.set_major_formatter(FuncFormatter(_currency_formatter))
    ax.tick_params(axis="x", rotation=20)
    for idx, row in summary.iterrows():
        ax.text(idx, row["revenue"], f"{row['customers']:,} customers", ha="center", va="bottom", fontsize=8, color=PALETTE["slate"])
    fig.tight_layout()
    _save(fig, figures_dir / "07_rfm_segments.png")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(
        data=summary.sort_values("churn_rate", ascending=False),
        x="rfm_segment",
        y="churn_rate",
        hue="rfm_segment",
        palette=SEGMENT_COLORS,
        legend=False,
        ax=ax,
    )
    ax.set_title("At Risk and Hibernating segments carry the highest churn rate")
    ax.set_xlabel("")
    ax.set_ylabel("Churn rate")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    _save(fig, figures_dir / "08_churn_by_segment.png")
    return summary


def plot_correlation(features: pd.DataFrame, path: Path) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame()
    columns = [column for column in NUMERIC_FEATURES if column in features.columns]
    corr = features[columns + ["churn"]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        corr,
        cmap="vlag",
        center=0,
        annot=False,
        linewidths=0.4,
        cbar_kws={"shrink": 0.7},
        ax=ax,
    )
    ax.set_title("Correlation structure: recency and frequency move with churn")
    fig.tight_layout()
    _save(fig, path)
    return corr


def plot_cohort_retention(clean: pd.DataFrame, path: Path) -> pd.DataFrame:
    sales = revenue_transactions(clean).dropna(subset=["customer_id"]).copy()
    if sales.empty:
        return pd.DataFrame()
    sales["month"] = month_start(sales["invoice_date"])
    sales["cohort"] = sales.groupby("customer_id", observed=True)["month"].transform("min")
    sales["cohort_index"] = (
        (sales["month"].dt.year - sales["cohort"].dt.year) * 12
        + (sales["month"].dt.month - sales["cohort"].dt.month)
    )
    cohorts = sales.groupby("cohort", observed=True)["customer_id"].nunique().rename("cohort_size")
    retention = (
        sales.groupby(["cohort", "cohort_index"], observed=True)["customer_id"]
        .nunique()
        .reset_index()
        .merge(cohorts, on="cohort", how="left")
    )
    retention["rate"] = retention["customer_id"] / retention["cohort_size"]
    pivot = retention.pivot(index="cohort", columns="cohort_index", values="rate").iloc[:18, :13]
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(pivot, cmap="YlGnBu", annot=False, fmt=".0%", cbar_kws={"label": "Retention"}, ax=ax)
    ax.set_title("Cohort retention: the first repeat purchase is the hardest")
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Acquisition cohort")
    fig.tight_layout()
    _save(fig, path)
    return pivot


def plot_distributions(features: pd.DataFrame, path: Path) -> None:
    if features.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    sns.histplot(features["recency_days"], bins=30, color=PALETTE["teal"], ax=axes[0])
    axes[0].set_title("Recency")
    axes[0].set_xlabel("Days since last purchase")
    sns.histplot(features["monetary_total"].clip(upper=features["monetary_total"].quantile(0.99)), bins=30, color=PALETTE["amber"], ax=axes[1])
    axes[1].set_title("Monetary value (99th percentile clipped)")
    axes[1].set_xlabel("Revenue")
    sns.histplot(features["frequency_orders"], bins=30, color=PALETTE["blue"], ax=axes[2])
    axes[2].set_title("Frequency")
    axes[2].set_xlabel("Orders")
    fig.suptitle("Customer value is heavily right-skewed — models need robust scaling and imputation", y=1.02, fontsize=12)
    fig.tight_layout()
    _save(fig, path)


def write_profile_report(clean: pd.DataFrame, features: pd.DataFrame, path: Path) -> None:
    """Lightweight automated profiling report (no external profiling dependency)."""
    numeric = clean.select_dtypes(include=np.number).describe().T.reset_index(names="Column")
    missing = (
        clean.isna().sum().rename("Missing").to_frame().assign(**{"Missing %": lambda d: (d["Missing"] / len(clean) * 100).round(2)}).reset_index(names="Column")
    )
    categories = (
        clean.groupby("product_category", observed=True)
        .agg(Rows=("invoice_no", "size"), Revenue=("revenue", "sum"))
        .sort_values("Revenue", ascending=False)
        .reset_index()
    )
    country = (
        clean.groupby("country", observed=True)
        .agg(Rows=("invoice_no", "size"), Revenue=("revenue", "sum"))
        .sort_values("Revenue", ascending=False)
        .head(15)
        .reset_index()
    )
    feature_numeric = features.select_dtypes(include=np.number).describe().T.reset_index(names="Feature") if not features.empty else pd.DataFrame()
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>RetailPulse Profile</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;background:#f6f8fb;color:#12263a;margin:0}} .wrap{{max-width:1200px;margin:auto;padding:32px}} h1{{border-bottom:4px solid #0f766e;padding-bottom:12px}} h2{{margin-top:32px;border-left:5px solid #0f766e;padding-left:10px}} table{{border-collapse:collapse;background:#fff;font-size:12px;width:100%}} th,td{{border:1px solid #dce4ee;padding:6px 8px;text-align:left}} th{{background:#e8f1f4}} .muted{{color:#64748b}}</style></head><body><div class="wrap">
<h1>RetailPulse — Automated Profile</h1><p class="muted">Generated from the cleaned transaction table. Use this as a first-pass EDA artifact; the narrative analysis is in notebook 03.</p>
<h2>Numeric summary</h2>{numeric.to_html(index=False, border=0)}
<h2>Missingness</h2>{missing.to_html(index=False, border=0)}
<h2>Product categories</h2>{categories.to_html(index=False, border=0)}
<h2>Top countries</h2>{country.to_html(index=False, border=0)}
<h2>Customer feature summary</h2>{feature_numeric.to_html(index=False, border=0) if not feature_numeric.empty else '<p>No features.</p>'}
</div></body></html>"""
    path.write_text(html, encoding="utf-8")


def run_eda(
    clean: pd.DataFrame,
    features: pd.DataFrame,
    config: dict[str, Any],
    reports_dir: str | Path,
) -> dict[str, Any]:
    set_style()
    reports_dir = Path(reports_dir)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    monthly = plot_monthly_revenue(clean, figures_dir / "01_monthly_revenue.png")
    country = plot_country_revenue(clean, figures_dir / "02_revenue_by_country.png", figures_dir / "02_revenue_by_country.html")
    products = plot_products(clean, figures_dir, figures_dir / "03_top_products.html")
    category = plot_category_mix(clean, figures_dir / "05_category_mix.png")
    plot_returns(clean, figures_dir / "06_returns_monthly.png")
    rfm = plot_rfm(features, figures_dir)
    plot_correlation(features, figures_dir / "09_correlation_heatmap.png")
    plot_cohort_retention(clean, figures_dir / "10_cohort_retention.png")
    plot_distributions(features, figures_dir / "11_feature_distributions.png")
    write_profile_report(clean, features, reports_dir / "profile.html")

    sales = revenue_transactions(clean)
    total_revenue = float(sales["revenue"].sum())
    top_country_share = float(country.iloc[0]["share"]) if not country.empty else None
    top20_share = float(products.head(max(1, int(len(products) * 0.2)))["revenue"].sum() / products["revenue"].sum()) if not products.empty else None
    summary = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "date_min": str(clean["invoice_date"].min()),
        "date_max": str(clean["invoice_date"].max()),
        "rows": int(len(clean)),
        "customers": int(clean["customer_id"].nunique(dropna=True)),
        "invoices": int(clean["invoice_no"].nunique()),
        "total_revenue": total_revenue,
        "orders": int(sales["invoice_no"].nunique()),
        "average_order_value": float(safe_divide(total_revenue, sales["invoice_no"].nunique())),
        "top_country": str(country.iloc[0]["country"]) if not country.empty else None,
        "top_country_share": top_country_share,
        "top_20pct_product_revenue_share": top20_share,
        "return_rate": float(safe_divide(clean.loc[clean["is_return"], "quantity"].abs().sum(), clean.loc[clean["quantity"] > 0, "quantity"].sum())),
        "churn_rate": float(features["churn"].mean()) if not features.empty and "churn" in features else None,
        "rfm_segments": rfm.to_dict(orient="records") if not rfm.empty else [],
        "monthly_revenue": monthly.assign(month=monthly["month"].astype(str)).to_dict(orient="records"),
        "top_categories": category.to_dict(orient="records"),
    }
    write_json(summary, reports_dir / "eda_summary.json")
    LOGGER.info("EDA complete: %s", reports_dir)
    return summary
