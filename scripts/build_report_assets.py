"""Generate the architecture, timeline, and star-schema diagrams used in the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#12263a"
TEAL = "#0f766e"
BLUE = "#1d4ed8"
AMBER = "#b45309"
CORAL = "#c2410c"
SLATE = "#64748b"
PAPER = "#f8fafc"
EDGE = "#cbd5e1"


def box(ax, x, y, w, h, title, subtitle="", face=TEAL, edge=EDGE, text_color="white", title_size=11):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.2,
        facecolor=face,
        edgecolor=edge,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * (0.62 if subtitle else 0.5), title, ha="center", va="center", color=text_color, fontsize=title_size, fontweight="bold")
    if subtitle:
        ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center", color=text_color, fontsize=8.5, alpha=0.92)


def arrow(ax, start, end, color=SLATE):
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, color=color, linewidth=1.6, shrinkA=2, shrinkB=2)
    ax.add_patch(patch)


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 6.6))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.2, 0.2), 12.8, 6.2, boxstyle="round,pad=0.02", facecolor=PAPER, edgecolor=EDGE))

    ax.text(0.5, 6.05, "RetailPulse system architecture", fontsize=16, fontweight="bold", color=INK)
    ax.text(0.5, 5.72, "Reproducible acquisition → quality gate → leakage-safe features → tracked models → decision surface", fontsize=10, color=SLATE)

    # Row 1: data layer
    box(ax, 0.55, 4.55, 2.35, 0.85, "UCI Online Retail II", "1,067,371 raw rows", face="#0f766e")
    box(ax, 3.35, 4.55, 2.35, 0.85, "World Bank country API", "region enrichment", face="#0e7490")
    box(ax, 6.15, 4.55, 2.35, 0.85, "Committed sample", "80,000 offline rows", face="#64748b")
    box(ax, 8.95, 4.55, 3.6, 0.85, "Raw cache + manifest", "parquet, SHA-256, provenance", face="#1d4ed8")

    arrow(ax, (2.9, 4.97), (3.35, 4.97))
    arrow(ax, (5.7, 4.97), (6.15, 4.97))
    arrow(ax, (8.5, 4.97), (8.95, 4.97))

    # Row 2: engineering layer
    box(ax, 0.55, 3.1, 2.35, 0.9, "Cleaning", "flags, categories, dates", face=BLUE)
    box(ax, 3.35, 3.1, 2.35, 0.9, "Pandera validation", "schema + thresholds", face=BLUE)
    box(ax, 6.15, 3.1, 2.35, 0.9, "Snapshot features", "2010-12 & 2011-06", face=BLUE)
    box(ax, 8.95, 3.1, 3.6, 0.9, "ML-ready train / test", "4,266 / 4,338 customers", face=BLUE)

    for x in [1.72, 4.52, 7.32]:
        arrow(ax, (x, 4.55), (x, 4.0))

    # Row 3: analytics / model layer
    box(ax, 0.55, 1.55, 2.35, 0.9, "EDA + SQLite", "16 figures, SQL mirror", face=AMBER)
    box(ax, 3.35, 1.55, 2.35, 0.9, "7 model runs", "baseline / LR / RF / HGB", face=AMBER)
    box(ax, 6.15, 1.55, 2.35, 0.9, "MLflow 2.22", "metrics, artifacts, registry", face=CORAL)
    box(ax, 8.95, 1.55, 3.6, 0.9, "joblib pipeline", "model card + batch scoring", face=CORAL)

    arrow(ax, (4.52, 3.1), (4.52, 2.45))
    arrow(ax, (7.32, 3.1), (7.32, 2.45))
    arrow(ax, (5.7, 2.0), (6.15, 2.0))
    arrow(ax, (8.5, 2.0), (8.95, 2.0))

    # Row 4: consumption
    box(ax, 1.4, 0.5, 3.0, 0.7, "Streamlit + Plotly dashboard", "5 pages, filters, simulation", face=TEAL)
    box(ax, 4.9, 0.5, 3.0, 0.7, "Docx + PDF capstone report", "evidence, screenshots, tables", face=TEAL)
    box(ax, 8.4, 0.5, 3.0, 0.7, "Public GitHub repository", "README, CI, reproducible run", face=TEAL)

    arrow(ax, (7.32, 1.55), (7.32, 1.25))
    arrow(ax, (6.4, 0.85), (4.4, 0.85))
    arrow(ax, (7.7, 0.85), (8.4, 0.85))
    arrow(ax, (10.75, 1.55), (10.75, 1.2))
    arrow(ax, (4.4, 0.85), (2.9, 0.85))

    fig.tight_layout()
    fig.savefig(OUT / "00_architecture.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def timeline() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 4.6))
    ax.set_xlim(0, 27)
    ax.set_ylim(-1.4, 2.6)
    ax.axis("off")

    ax.text(0.2, 2.3, "Leakage-safe out-of-time evaluation", fontsize=16, fontweight="bold", color=INK)
    ax.text(0.2, 1.95, "Features only see the past; the label is defined in a separate future window", fontsize=10, color=SLATE)

    ax.hlines(0.7, 0.5, 26.5, color=EDGE, linewidth=6)
    # Train observation window
    ax.add_patch(plt.Rectangle((1.0, 0.45), 7.5, 0.5, color=TEAL, alpha=0.9))
    ax.add_patch(plt.Rectangle((8.5, 0.45), 3.7, 0.5, color=CORAL, alpha=0.85))
    ax.text(4.7, 0.7, "Train observation (12 months)", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    ax.text(10.35, 0.7, "Train label (6 months)", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")

    # Test observation window
    ax.add_patch(plt.Rectangle((8.5, -0.35), 7.5, 0.5, color=BLUE, alpha=0.9))
    ax.add_patch(plt.Rectangle((16.0, -0.35), 3.7, 0.5, color=CORAL, alpha=0.85))
    ax.text(12.25, -0.1, "Test observation (12 months)", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    ax.text(17.85, -0.1, "Test label (6 months)", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")

    for x, label in [(8.5, "Train snapshot\n2010-12-01"), (16.0, "Test snapshot\n2011-06-01")]:
        ax.vlines(x, -0.6, 1.35, color=AMBER, linewidth=1.8, linestyle="--")
        ax.text(x, 1.5, label, ha="center", va="bottom", fontsize=9.5, color=AMBER, fontweight="bold")

    ax.text(1.0, -1.15, "Rule: no feature may be computed from a transaction dated on or after its snapshot date.", fontsize=9.5, color=INK)
    ax.text(1.0, -1.42, "`future_orders` and `future_revenue` are evaluation-only columns and are excluded from the model contract.", fontsize=9.5, color=SLATE)

    fig.tight_layout()
    fig.savefig(OUT / "00_timeline.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def star_schema() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 6.0))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    ax.text(0.3, 5.6, "Analytical star schema for BI tools", fontsize=16, fontweight="bold", color=INK)
    ax.text(0.3, 5.28, "Exported as CSV under data/processed/star_schema/", fontsize=10, color=SLATE)

    def table(x, y, w, h, name, rows, face):
        box(ax, x, y, w, h, name, face=face, title_size=11)
        ax.text(x + w / 2, y - 0.16, "\n".join(rows), ha="center", va="top", fontsize=8.5, color=INK)

    table(4.55, 2.1, 2.7, 0.9, "fact_sales", ["invoice_no · stock_code · customer_id", "date_key · quantity · revenue"], AMBER)
    table(0.7, 3.7, 2.7, 0.8, "dim_customer", ["customer_id · country", "country_region"], TEAL)
    table(8.4, 3.7, 2.7, 0.8, "dim_product", ["stock_code · description", "product_category"], TEAL)
    table(0.7, 0.8, 2.7, 0.8, "dim_date", ["date_key · year · quarter", "month · weekday · is_weekend"], TEAL)
    table(8.4, 0.8, 2.7, 0.8, "model outputs", ["customer_id · churn_probability", "rfm_segment · risk_band"], CORAL)

    arrow(ax, (3.4, 4.1), (4.55, 2.75))
    arrow(ax, (8.4, 4.1), (7.25, 2.75))
    arrow(ax, (3.4, 1.2), (4.55, 2.35))
    arrow(ax, (7.25, 2.2), (8.4, 1.2), color=CORAL)

    fig.tight_layout()
    fig.savefig(OUT / "00_star_schema.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    architecture()
    timeline()
    star_schema()
    print(f"Wrote diagrams to {OUT}")


if __name__ == "__main__":
    main()
