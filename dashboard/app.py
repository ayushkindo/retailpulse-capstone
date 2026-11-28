"""RetailPulse interactive dashboard.

Run with:
    uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from retailpulse.config import PROJECT_ROOT, load_config
from retailpulse.features import feature_columns

CONFIG = load_config()
DATA_DIR = Path(CONFIG["data"]["processed_dir"]) / "dashboard"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

TEAL = "#0f766e"
AMBER = "#b45309"
CORAL = "#c2410c"
INK = "#12263a"
SLATE = "#64748b"
PALETTE = ["#0f766e", "#0e7490", "#2563eb", "#b45309", "#c2410c", "#64748b", "#7c3aed", "#0891b2"]
SEGMENT_COLORS = {
    "Champions": "#0f766e",
    "Loyal": "#0e7490",
    "New / Promising": "#2563eb",
    "Need Attention": "#b45309",
    "At Risk": "#c2410c",
    "Hibernating": "#64748b",
}
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


st.set_page_config(
    page_title="RetailPulse · Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  :root { --ink:#12263a; --teal:#0f766e; --paper:#f6f8fb; --muted:#64748b; }
  .stApp { background: var(--paper); }
  .block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1480px; }
  h1, h2, h3 { color: var(--ink); letter-spacing: -0.02em; }
  .hero { background: linear-gradient(120deg,#0f766e 0%,#115e59 55%,#134e4a 100%); color:white; padding:24px 28px; border-radius:16px; margin-bottom:18px; }
  .hero h1 { color:white; margin:0 0 6px; font-size:32px; }
  .hero p { color:#ccfbf1; margin:0; font-size:14px; }
  .kpi { background:white; border:1px solid #dce4ee; border-radius:14px; padding:14px 16px; min-height:92px; box-shadow:0 1px 2px rgba(16,24,40,.04); }
  .kpi .label { color:#64748b; font-size:11px; text-transform:uppercase; letter-spacing:.55px; }
  .kpi .value { color:#12263a; font-size:23px; font-weight:750; margin-top:4px; }
  .kpi .hint { color:#94a3b8; font-size:11px; margin-top:2px; }
  .insight { background:#ecfdf5; border-left:5px solid #0f766e; padding:13px 16px; border-radius:8px; color:#134e4a; font-size:14px; margin:8px 0 14px; }
  .warn { background:#fff7ed; border-left:5px solid #b45309; padding:13px 16px; border-radius:8px; color:#7c2d12; font-size:14px; }
  .small { color:#64748b; font-size:12px; }
  div[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid #e2e8f0; }
  div[data-testid="stSidebar"] h2 { font-size:18px; }
  .stDataFrame { border:1px solid #e2e8f0; border-radius:10px; }
  footer { visibility:hidden; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_tables(data_dir: str) -> dict[str, Any]:
    base = Path(data_dir)
    required = ["transactions", "monthly", "country", "products", "categories", "customers", "segments", "cohort", "top_risk"]
    missing = [name for name in required if not (base / f"{name}.parquet").exists()]
    if missing:
        raise FileNotFoundError(f"Missing dashboard tables: {missing}")
    tables = {name: pd.read_parquet(base / f"{name}.parquet") for name in required}
    tables["summary"] = json.loads((base / "dashboard_summary.json").read_text(encoding="utf-8"))
    return tables


@st.cache_data(show_spinner=False)
def read_csv(path: str) -> pd.DataFrame:
    file = Path(path)
    return pd.read_csv(file) if file.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def filter_transactions(
    data: pd.DataFrame,
    start: str,
    end: str,
    countries: tuple[str, ...],
    categories: tuple[str, ...],
) -> pd.DataFrame:
    frame = data
    mask = (frame["invoice_date"] >= pd.Timestamp(start)) & (frame["invoice_date"] <= pd.Timestamp(end))
    if countries:
        mask &= frame["country"].isin(countries)
    if categories:
        mask &= frame["product_category"].isin(categories)
    return frame.loc[mask].copy()


@st.cache_data(show_spinner=False)
def filtered_aggregates(
    data: pd.DataFrame,
    start: str,
    end: str,
    countries: tuple[str, ...],
    categories: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = filter_transactions(data, start, end, countries, categories)
    sales = frame[(frame["quantity"] > 0) & (frame["unit_price"] > 0) & (~frame["is_cancellation"])].copy()
    sales["month"] = sales["invoice_date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        sales.groupby("month", observed=True)
        .agg(revenue=("revenue", "sum"), orders=("invoice_no", "nunique"), customers=("customer_id", "nunique"))
        .reset_index()
    )
    country = (
        sales.groupby("country", observed=True)
        .agg(revenue=("revenue", "sum"), orders=("invoice_no", "nunique"))
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    category = (
        sales.groupby("product_category", observed=True)
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"))
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    products = (
        sales.groupby(["stock_code", "description"], observed=True)
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"), orders=("invoice_no", "nunique"))
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    return monthly, country, category, products


def kpi(label: str, value: str, hint: str = "") -> None:
    st.markdown(
        f"<div class='kpi'><div class='label'>{label}</div><div class='value'>{value}</div><div class='hint'>{hint}</div></div>",
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 380, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        title=dict(font=dict(size=15, color=INK), x=0.01),
        font=dict(family="Segoe UI, Arial", color=INK, size=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e8eef5", zeroline=False)
    return fig


def line_revenue(monthly: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["revenue"],
            name="Revenue",
            mode="lines+markers",
            line=dict(color=TEAL, width=3),
            fill="tozeroy",
            fillcolor="rgba(15,118,110,0.08)",
            marker=dict(size=5),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["orders"],
            name="Orders",
            mode="lines",
            line=dict(color=AMBER, width=2, dash="dot"),
        ),
        secondary_y=True,
    )
    fig.update_layout(title="Revenue and orders over time")
    fig.update_yaxes(title_text="Revenue (£)", tickprefix="£", secondary_y=False)
    fig.update_yaxes(title_text="Orders", secondary_y=True, showgrid=False)
    return style_fig(fig, height=390, legend=True)


def bar_country(country: pd.DataFrame) -> go.Figure:
    top = country.head(12).sort_values("revenue")
    fig = px.bar(
        top,
        x="revenue",
        y="country",
        orientation="h",
        color="revenue",
        color_continuous_scale=["#ccfbf1", TEAL],
        labels={"revenue": "Revenue (£)", "country": ""},
        title="Revenue by country",
    )
    fig.update_layout(coloraxis_showscale=False)
    return style_fig(fig, height=390)


def donut_category(category: pd.DataFrame) -> go.Figure:
    fig = px.pie(
        category,
        names="product_category",
        values="revenue",
        hole=0.58,
        color_discrete_sequence=PALETTE,
        title="Product category mix",
    )
    fig.update_traces(textposition="inside", textinfo="percent", domain=dict(x=[0.0, 0.55], y=[0.0, 1.0]))
    fig = style_fig(fig, height=390, legend=True)
    fig.update_layout(
        legend=dict(orientation="v", x=0.57, xanchor="left", y=0.5, yanchor="middle", font=dict(size=11)),
    )
    return fig


def pareto(products: pd.DataFrame) -> go.Figure:
    frame = products.head(30).copy()
    frame["cum_share"] = frame["revenue"].cumsum() / products["revenue"].sum()
    frame["rank"] = np.arange(1, len(frame) + 1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=frame["rank"], y=frame["revenue"], name="Revenue", marker_color=TEAL), secondary_y=False)
    fig.add_trace(
        go.Scatter(x=frame["rank"], y=frame["cum_share"], name="Cumulative share", line=dict(color=AMBER, width=2.5)),
        secondary_y=True,
    )
    fig.update_layout(title="Top products: revenue concentration")
    fig.update_xaxes(title_text="Product rank")
    fig.update_yaxes(title_text="Revenue (£)", tickprefix="£", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative share", tickformat=".0%", range=[0, 1.02], secondary_y=True, showgrid=False)
    return style_fig(fig, height=400, legend=True)


def seasonality_heatmap(data: pd.DataFrame) -> go.Figure:
    sales = data[(data["quantity"] > 0) & (data["unit_price"] > 0) & (~data["is_cancellation"])].copy()
    sales["month"] = sales["invoice_date"].dt.month
    pivot = sales.pivot_table(index="invoice_weekday", columns="month", values="revenue", aggfunc="sum", fill_value=0)
    pivot = pivot.reindex(index=range(7), columns=range(1, 13), fill_value=0)
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[pd.Timestamp(2024, m, 1).strftime("%b") for m in pivot.columns],
            y=[WEEKDAYS[i] for i in pivot.index],
            colorscale="YlGnBu",
            hovertemplate="Month: %{x}<br>Weekday: %{y}<br>Revenue: £%{z:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(title="Revenue seasonality: month × weekday")
    return style_fig(fig, height=360)


def returns_chart(data: pd.DataFrame) -> go.Figure:
    frame = data.copy()
    frame["month"] = frame["invoice_date"].dt.to_period("M").dt.to_timestamp()
    sales = frame[(frame["quantity"] > 0) & (~frame["is_cancellation"])].groupby("month", observed=True)["quantity"].sum()
    returns = frame[frame["is_return"]].groupby("month", observed=True)["quantity"].apply(lambda s: s.abs().sum())
    rate = (returns / (sales + returns).replace(0, np.nan)).fillna(0).reset_index(name="return_rate")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rate["month"], y=rate["return_rate"], mode="lines+markers", line=dict(color=CORAL, width=2.5), fill="tozeroy", fillcolor="rgba(194,65,12,0.08)"))
    fig.update_layout(title="Returned units as a share of sold units")
    fig.update_yaxes(tickformat=".1%")
    return style_fig(fig, height=330)


def rfm_chart(segments: pd.DataFrame) -> go.Figure:
    frame = segments.sort_values("revenue")
    labels = frame.apply(
        lambda row: f"{int(row['customers']):,} customers<br>{row['churn_rate']:.0%} churn",
        axis=1,
    )
    fig = go.Figure(
        go.Bar(
            x=frame["revenue"],
            y=frame["rfm_segment"],
            orientation="h",
            marker_color=[SEGMENT_COLORS.get(segment, TEAL) for segment in frame["rfm_segment"]],
            text=labels,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Revenue: £%{x:,.0f}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(title="RFM segments: revenue and churn risk", showlegend=False)
    fig.update_xaxes(title_text="Revenue (£)", tickprefix="£", range=[0, frame["revenue"].max() * 1.32])
    return style_fig(fig, height=430)


def cohort_heatmap(cohort: pd.DataFrame) -> go.Figure:
    pivot = cohort.pivot(index="cohort", columns="cohort_index", values="retention_rate")
    pivot = pivot.iloc[:18, :13]
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[f"M{int(col)}" for col in pivot.columns],
            y=[pd.Timestamp(row).strftime("%b %Y") for row in pivot.index],
            colorscale="YlGnBu",
            hovertemplate="Cohort: %{y}<br>Month: %{x}<br>Retention: %{z:.0%}<extra></extra>",
        )
    )
    fig.update_layout(title="Cohort retention by acquisition month")
    return style_fig(fig, height=440)


def risk_histogram(customers: pd.DataFrame, threshold: float) -> go.Figure:
    fig = px.histogram(
        customers,
        x="churn_probability",
        nbins=35,
        color="risk_band",
        color_discrete_map={"Low": "#0f766e", "Medium": "#b45309", "High": "#c2410c"},
        title="Distribution of predicted churn probability",
        labels={"churn_probability": "Churn probability", "risk_band": "Risk band"},
    )
    fig.add_vline(x=threshold, line_dash="dash", line_color=INK, annotation_text=f"threshold {threshold:.2f}", annotation_position="top")
    return style_fig(fig, height=360, legend=True)


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    try:
        tables = load_tables(str(DATA_DIR))
    except Exception as exc:  # noqa: BLE001 - user-facing setup error
        st.error(f"Dashboard data not found. Run `uv run python -m retailpulse.pipeline` first.\n\n{exc}")
        st.stop()

    summary = tables["summary"]
    kpis = summary["kpis"]
    transactions = tables["transactions"]
    customers = tables["customers"].copy()
    segments = tables["segments"].copy()

    min_date = pd.Timestamp(transactions["invoice_date"].min()).date()
    max_date = pd.Timestamp(transactions["invoice_date"].max()).date()
    all_countries = sorted(transactions["country"].dropna().unique().tolist())
    all_categories = sorted(transactions["product_category"].dropna().unique().tolist())
    all_segments = sorted(customers["rfm_segment"].dropna().unique().tolist())

    with st.sidebar:
        st.markdown("## 📊 RetailPulse")
        st.caption("AI-ready customer churn & revenue intelligence")
        page = st.radio(
            "Navigate",
            ["Executive Overview", "Revenue & Products", "Customer Intelligence", "Churn Lab", "Data Quality & Lineage"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("### Filters")
        date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
        else:
            start_date, end_date = min_date, max_date
        selected_countries = st.multiselect("Country", all_countries, default=[])
        selected_categories = st.multiselect("Product category", all_categories, default=[])
        selected_segments = st.multiselect("RFM segment", all_segments, default=[])
        st.markdown("---")
        st.caption(f"Snapshot: {kpis['snapshot']} · {kpis['test_rows']:,} scored customers")
        st.caption(f"Source: UCI Online Retail II · {kpis['date_min'][:10]} → {kpis['date_max'][:10]}")

    start = str(start_date)
    end = str(end_date)
    monthly, country, category, products = filtered_aggregates(
        transactions, start, end, tuple(selected_countries), tuple(selected_categories)
    )
    if selected_countries:
        customers = customers[customers["country"].isin(selected_countries)]
    if selected_segments:
        customers = customers[customers["rfm_segment"].isin(selected_segments)]

    if page == "Executive Overview":
        render_hero(
            "Revenue is healthy, but a measurable share of value is at risk",
            "Executive view · transaction performance, customer health and model signal in one place",
        )
        cols = st.columns(4)
        with cols[0]:
            kpi("Revenue", f"£{kpis['total_revenue']:,.0f}", f"{kpis['date_min'][:4]}–{kpis['date_max'][:4]}")
        with cols[1]:
            kpi("Orders", f"{kpis['total_orders']:,}", f"AOV £{kpis['average_order_value']:,.0f}")
        with cols[2]:
            kpi("Customers", f"{kpis['total_customers']:,}", "with a customer ID")
        with cols[3]:
            kpi("Return rate", f"{kpis['return_rate']:.1%}", "returned / sold units")
        cols = st.columns(4)
        with cols[0]:
            kpi("Churn rate", f"{kpis['churn_rate']:.1%}", f"label window · {kpis['snapshot']}")
        with cols[1]:
            kpi("High-risk customers", f"{kpis['high_risk_customers']:,}", f"{kpis['high_risk_share']:.1%} of scored base")
        with cols[2]:
            kpi("Revenue at risk", f"£{kpis['high_risk_revenue']:,.0f}", "high-risk customer historical value")
        with cols[3]:
            kpi("Model PR-AUC", f"{kpis['model_pr_auc']:.3f}" if kpis.get("model_pr_auc") else "n/a", f"capture@10% {kpis.get('model_capture_at_10pct', 0):.0%}" if kpis.get("model_capture_at_10pct") else "")

        st.markdown(
            f"<div class='insight'><b>Five-second takeaway:</b> the retailer earns £{kpis['total_revenue']:,.0f} from "
            f"{kpis['total_customers']:,} identified customers; {kpis['high_risk_share']:.0%} of the scored base is high-risk, "
            f"representing £{kpis['high_risk_revenue']:,.0f} of historical customer value. Retention should prioritise the "
            f"high-risk, high-monetary segment rather than discounting everyone.</div>",
            unsafe_allow_html=True,
        )
        left, right = st.columns([1.7, 1])
        with left:
            st.plotly_chart(line_revenue(monthly), use_container_width=True, config={"displayModeBar": False})
            st.caption("December 2011 is a partial month: the source data ends on 9 December 2011.")
        with right:
            st.plotly_chart(donut_category(category), use_container_width=True, config={"displayModeBar": False})
        left, right = st.columns([1.25, 1])
        with left:
            st.plotly_chart(bar_country(country), use_container_width=True, config={"displayModeBar": False})
        with right:
            st.markdown("### What the data says")
            st.markdown(
                f"""
- **Seasonality is the biggest revenue lever.** Q4 and the November–December gifting peak drive a disproportionate share of annual revenue.
- **The UK is the anchor market.** International markets are smaller but offer diversification.
- **Returns are persistent.** A return-rate of {kpis['return_rate']:.1%} means product and fulfilment quality are part of the churn story.
- **Value is concentrated.** The top RFM segments (Champions and Loyal) generate most revenue, so small retention gains are financially meaningful.
"""
            )
            st.caption("Titles state the finding, not the chart type. Hover any Plotly chart for exact values.")

    elif page == "Revenue & Products":
        render_hero("Revenue is concentrated in a small product tail — and Q4", "Product, country and seasonality diagnostics for commercial planning")
        cols = st.columns(4)
        with cols[0]:
            kpi("Filtered revenue", f"£{monthly['revenue'].sum():,.0f}", f"{start} → {end}")
        with cols[1]:
            kpi("Filtered orders", f"{monthly['orders'].sum():,}", "distinct invoices")
        with cols[2]:
            kpi("Top product share", f"{products.iloc[0]['revenue'] / products['revenue'].sum():.1%}" if not products.empty else "n/a", "single SKU")
        with cols[3]:
            kpi("Top 20% SKU share", f"{products.head(max(1, int(len(products) * 0.2)))['revenue'].sum() / products['revenue'].sum():.1%}" if not products.empty else "n/a", "Pareto concentration")
        left, right = st.columns([1.45, 1])
        with left:
            st.plotly_chart(pareto(products), use_container_width=True, config={"displayModeBar": False})
        with right:
            st.plotly_chart(seasonality_heatmap(filter_transactions(transactions, start, end, tuple(selected_countries), tuple(selected_categories))), use_container_width=True, config={"displayModeBar": False})
        left, right = st.columns([1, 1])
        with left:
            st.plotly_chart(returns_chart(filter_transactions(transactions, start, end, tuple(selected_countries), tuple(selected_categories))), use_container_width=True, config={"displayModeBar": False})
        with right:
            st.plotly_chart(bar_country(country), use_container_width=True, config={"displayModeBar": False})
        st.markdown("### Top products")
        display = products.head(25).copy()
        display["revenue"] = display["revenue"].map(lambda value: f"£{value:,.0f}")
        display["share"] = (products.head(25)["revenue"] / products["revenue"].sum()).map(lambda value: f"{value:.1%}")
        st.dataframe(
            display.rename(columns={"stock_code": "SKU", "description": "Description", "revenue": "Revenue", "units": "Units", "orders": "Orders", "share": "Share"}),
            use_container_width=True,
            hide_index=True,
            height=360,
        )

    elif page == "Customer Intelligence":
        render_hero("Champions and Loyal customers carry the revenue; At Risk customers carry the exposure", "RFM segmentation, cohort retention and churn-risk distribution")
        cols = st.columns(4)
        with cols[0]:
            kpi("Scored customers", f"{len(customers):,}", "out-of-time snapshot")
        with cols[1]:
            kpi("High-risk revenue", f"£{customers.loc[customers['risk_band'] == 'High', 'monetary_total'].sum():,.0f}", "historical value")
        with cols[2]:
            kpi("Average churn probability", f"{customers['churn_probability'].mean():.1%}", "model score")
        with cols[3]:
            kpi("At Risk + Hibernating", f"{(customers['rfm_segment'].isin(['At Risk', 'Hibernating'])).sum():,}", "customers")
        left, right = st.columns([1.4, 1])
        with left:
            st.plotly_chart(rfm_chart(segments), use_container_width=True, config={"displayModeBar": False})
        with right:
            st.markdown("### Segment playbook")
            st.markdown(
                """
- **Champions / Loyal** — protect with early access and service quality, not blanket discounts.
- **At Risk** — highest priority for human outreach; pair model score with monetary value.
- **New / Promising** — onboarding and second-purchase nudges.
- **Hibernating** — low-cost reactivation only; avoid expensive campaigns.
"""
            )
            st.caption("RFM scores are computed from the observation window only; churn is measured in the future window.")
        st.plotly_chart(cohort_heatmap(tables["cohort"]), use_container_width=True, config={"displayModeBar": False})
        left, right = st.columns([1, 1])
        with left:
            fig = px.box(
                customers,
                x="rfm_segment",
                y="monetary_total",
                color="rfm_segment",
                color_discrete_map=SEGMENT_COLORS,
                title="Customer value is concentrated in Champions and Loyal",
                labels={"monetary_total": "Revenue in observation window (£)", "rfm_segment": ""},
            )
            fig.update_yaxes(range=[0, customers["monetary_total"].quantile(0.95)])
            st.plotly_chart(style_fig(fig, height=380), use_container_width=True, config={"displayModeBar": False})
        with right:
            fig = px.scatter(
                customers,
                x="recency_days",
                y="monetary_total",
                color="risk_band",
                size="frequency_orders",
                hover_data=["customer_id", "country", "rfm_segment"],
                color_discrete_map={"Low": "#0f766e", "Medium": "#b45309", "High": "#c2410c"},
                title="High-value customers with long recency are the retention target",
                labels={"recency_days": "Days since last purchase", "monetary_total": "Revenue (£)", "risk_band": "Risk"},
            )
            fig.update_yaxes(range=[0, customers["monetary_total"].quantile(0.95)])
            st.plotly_chart(style_fig(fig, height=380, legend=True), use_container_width=True, config={"displayModeBar": False})

    elif page == "Churn Lab":
        render_hero("The model finds churners early enough to act — with a transparent threshold trade-off", "Model comparison, threshold simulation, feature drivers and batch scoring")
        metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8")) if (MODELS_DIR / "model_metadata.json").exists() else {}
        metrics = metadata.get("metrics", {})
        cols = st.columns(4)
        with cols[0]:
            kpi("Selected model", metadata.get("best_label", "n/a"), "out-of-time test")
        with cols[1]:
            kpi("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}", "discrimination")
        with cols[2]:
            kpi("PR-AUC", f"{metrics.get('pr_auc', 0):.3f}", "churn-class precision/recall")
        with cols[3]:
            kpi("Lift @ 10%", f"{metrics.get('lift_at_10pct', 0):.2f}×", f"captures {metrics.get('capture_at_10pct', 0):.0%} of churners")
        comparison = read_csv(str(REPORTS_DIR / "model_comparison.csv"))
        if not comparison.empty:
            st.markdown("### Experiment comparison")
            show = comparison[["label", "roc_auc", "pr_auc", "precision", "recall", "f1", "lift_at_10pct"]].copy()
            show.columns = ["Model", "ROC-AUC", "PR-AUC", "Precision", "Recall", "F1", "Lift@10%"]
            st.dataframe(show.style.format({c: "{:.3f}" for c in ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"]}).format({"Lift@10%": "{:.2f}×"}), use_container_width=True, hide_index=True)
        left, right = st.columns([1.2, 1])
        with left:
            roc_path = REPORTS_DIR / "figures" / "12_roc_pr_curves.png"
            if roc_path.exists():
                st.image(str(roc_path), caption="ROC and precision–recall curves across models", use_container_width=True)
        with right:
            st.markdown("### Threshold simulator")
            threshold_csv = REPORTS_DIR / "figures" / f"{metadata.get('best_model', 'random_forest')}_thresholds.csv"
            thresholds = pd.read_csv(threshold_csv) if threshold_csv.exists() else pd.DataFrame()
            if not thresholds.empty:
                threshold = st.slider("Churn probability threshold", 0.05, 0.95, float(metrics.get("chosen_threshold", 0.5)), 0.01)
                nearest = thresholds.iloc[(thresholds["threshold"] - threshold).abs().argsort()[:1]].iloc[0]
                c1, c2, c3 = st.columns(3)
                c1.metric("Precision", f"{nearest['precision']:.1%}")
                c2.metric("Recall", f"{nearest['recall']:.1%}")
                c3.metric("F1", f"{nearest['f1']:.3f}")
                selected = customers[customers["churn_probability"] >= threshold]
                st.caption(f"{len(selected):,} customers above threshold · £{selected['monetary_total'].sum():,.0f} historical value")
            else:
                threshold = 0.5
            st.plotly_chart(risk_histogram(customers, threshold), use_container_width=True, config={"displayModeBar": False})
        left, right = st.columns([1, 1])
        with left:
            cm_path = REPORTS_DIR / "figures" / f"{metadata.get('best_model', 'random_forest')}_confusion_matrix.png"
            if cm_path.exists():
                st.image(str(cm_path), caption="Confusion matrix at the F1-optimised threshold", use_container_width=True)
        with right:
            fi_path = REPORTS_DIR / "figures" / f"{metadata.get('best_model', 'random_forest')}_feature_importance.png"
            if fi_path.exists():
                st.image(str(fi_path), caption="Top model drivers", use_container_width=True)
        shap_path = REPORTS_DIR / "figures" / "14_shap_summary.png"
        if shap_path.exists():
            st.image(str(shap_path), caption="SHAP summary: direction and magnitude of feature effects", use_container_width=True)
        st.markdown("### Highest-risk customers")
        top = tables["top_risk"].copy()
        top["churn_probability"] = top["churn_probability"].map(lambda value: f"{value:.1%}")
        top["monetary_total"] = top["monetary_total"].map(lambda value: f"£{value:,.0f}")
        st.dataframe(top.head(50), use_container_width=True, hide_index=True, height=320)
        st.download_button(
            "Download risk list (CSV)",
            data=tables["top_risk"].to_csv(index=False).encode("utf-8"),
            file_name="retailpulse_high_risk_customers.csv",
            mime="text/csv",
        )
        with st.expander("Batch score a customer feature CSV"):
            uploaded = st.file_uploader("Upload CSV with the model feature columns", type=["csv"])
            if uploaded is not None:
                try:
                    frame = pd.read_csv(uploaded)
                    model_path = MODELS_DIR / "churn_pipeline.joblib"
                    model = joblib.load(model_path)
                    cols = feature_columns()["numeric"] + feature_columns()["categorical"] + feature_columns()["text"]
                    missing = [column for column in cols if column not in frame.columns]
                    if missing:
                        st.error(f"Missing columns: {missing}")
                    else:
                        frame["churn_probability"] = model.predict_proba(frame[cols])[:, 1]
                        st.dataframe(frame.sort_values("churn_probability", ascending=False).head(25), use_container_width=True, hide_index=True)
                        st.download_button("Download scored CSV", frame.to_csv(index=False).encode("utf-8"), "scored_customers.csv", "text/csv")
                except Exception as exc:  # noqa: BLE001 - user-facing
                    st.error(f"Could not score file: {exc}")

    else:
        render_hero("Trust the data before you trust the model", "Validation gate, missingness, outlier flags and pipeline lineage")
        validation = summary.get("validation", {})
        checks = pd.DataFrame(validation.get("checks", []))
        missingness = pd.DataFrame(validation.get("missingness", []))
        cols = st.columns(4)
        with cols[0]:
            kpi("Validation status", "PASS" if validation.get("passed") else "FAIL", "blocking schema gate")
        with cols[1]:
            kpi("Rows validated", f"{validation.get('summary', {}).get('rows', 0):,}", "cleaned transactions")
        with cols[2]:
            kpi("Missing Customer ID", f"{validation.get('summary', {}).get('missing_customer_share', 0):.2%}", "retained but flagged")
        with cols[3]:
            kpi("Outliers flagged", f"{validation.get('summary', {}).get('outlier_share', 0):.2%}", "IQR, not dropped")
        st.markdown("### Validation checks")
        if not checks.empty:
            st.dataframe(checks, use_container_width=True, hide_index=True)
        left, right = st.columns([1.2, 1])
        with left:
            st.markdown("### Missingness")
            if not missingness.empty:
                st.dataframe(missingness.head(25), use_container_width=True, hide_index=True, height=380)
        with right:
            st.markdown("### Pipeline lineage")
            manifest = summary.get("manifest", {})
            st.markdown(
                f"""
- **Source:** UCI Online Retail II
- **Downloaded:** {manifest.get('generated_at', 'n/a')}
- **Raw parquet SHA-256:** `{manifest.get('files', {}).get('raw_parquet', {}).get('sha256', 'n/a')[:20]}…`
- **Sample SHA-256:** `{manifest.get('files', {}).get('sample_parquet', {}).get('sha256', 'n/a')[:20]}…`
- **Training snapshot:** {kpis['snapshot']}
- **Train / test rows:** {kpis['train_rows']:,} / {kpis['test_rows']:,}
- **Model artifact:** `models/churn_pipeline.joblib`
"""
            )
            st.markdown(
                "<div class='warn'><b>Known limitation:</b> transactions without a Customer ID are excluded from customer-level modelling. "
                "This is a real data-quality constraint, not a modelling convenience; it is documented in the report.</div>",
                unsafe_allow_html=True,
            )
        st.markdown("### Data dictionary")
        dict_path = PROJECT_ROOT / "docs" / "data_dictionary.md"
        if dict_path.exists():
            st.markdown(dict_path.read_text(encoding="utf-8"))
        st.caption("Full HTML evidence report: reports/data_quality.html · notebook evidence: notebooks/02_cleaning_validation.ipynb")

    st.markdown("---")
    st.caption("RetailPulse · AML001 capstone · source: UCI Online Retail II (Chen, 2012) · built with pandas, scikit-learn, MLflow, Plotly and Streamlit")


if __name__ == "__main__":
    main()
