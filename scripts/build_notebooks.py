"""Build and execute the seven evidence notebooks from real pipeline artifacts."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
NOTEBOOKS.mkdir(exist_ok=True)


def md(text: str):
    return new_markdown_cell(text.strip())


def code(text: str):
    return new_code_cell(text.strip())


def build(name: str, cells: list) -> Path:
    notebook = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "retailpulse": {"generated_by": "scripts/build_notebooks.py", "source": "real pipeline artifacts"},
        },
    )
    client = NotebookClient(
        notebook,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    client.execute()
    path = NOTEBOOKS / name
    nbformat.write(notebook, path)
    print(f"Executed {path}")
    return path


def notebook_01() -> None:
    cells = [
        md(
            """
# 01 · Data acquisition and provenance

**RetailPulse — AI-Ready Customer Churn & Revenue Intelligence**

This notebook documents where the data came from, how the offline sample was built, and what the
provenance manifest proves. It deliberately avoids trusting a local file: every artifact has a source,
a row count, and a SHA-256 hash.
"""
        ),
        code(
            """
import json
from pathlib import Path

import pandas as pd
from IPython.display import display

ROOT = Path.cwd()
manifest = json.loads((ROOT / "data/sample/manifest.json").read_text())
summary = json.loads((ROOT / "reports/pipeline_summary.json").read_text())

print("Project:", manifest["project"])
print("Source:", manifest["source"]["name"])
print("Dataset page:", manifest["source"]["dataset_page"])
print("Citation:", manifest["source"]["citation"])
print("Generated:", manifest["generated_at"])
print("Sample mode used for final run:", summary["sample_mode"])
"""
        ),
        md("## Provenance manifest\n\nThe manifest is written twice: next to the raw cache and next to the committed sample. This is the audit trail a reviewer can verify without downloading the 43 MB archive."),
        code(
            """
rows = []
for name, entry in manifest["files"].items():
    rows.append(
        {
            "artifact": name,
            "rows": entry.get("rows"),
            "MB": round(entry["bytes"] / 1024**2, 2),
            "sha256 (first 20)": entry["sha256"][:20],
        }
    )
display(pd.DataFrame(rows))
"""
        ),
        md("## Raw dataset shape and coverage"),
        code(
            """
raw = pd.read_parquet(ROOT / "data/raw/online_retail_ii_raw.parquet")
print(f"Raw rows: {len(raw):,}")
print(f"Columns: {list(raw.columns)}")
print(f"Date range: {raw['invoice_date'].min()} -> {raw['invoice_date'].max()}")
print(f"Identified customers: {raw['customer_id'].nunique():,}")
print(f"Invoices: {raw['invoice_no'].nunique():,}")
raw.head(8)
"""
        ),
        md("## Committed offline sample\n\nThe sample is customer-complete (it keeps all rows for sampled customers), retains a deliberate share of anonymous rows, and is small enough to clone from GitHub. It is the fallback for demos and CI."),
        code(
            """
sample = pd.read_parquet(ROOT / "data/sample/online_retail_sample.parquet")
print(f"Sample rows: {len(sample):,}")
print(f"Sample customers: {sample['customer_id'].nunique():,}")
print(f"Sample invoices: {sample['invoice_no'].nunique():,}")
print(f"Sample date range: {sample['invoice_date'].min()} -> {sample['invoice_date'].max()}")
sample.head(5)
"""
        ),
        md("## API enrichment source\n\nCountry labels in the UCI file include legacy aliases such as `EIRE`, `USA`, and `Channel Islands`. RetailPulse normalizes those aliases and enriches the result with World Bank region metadata. The result is cached so the pipeline remains reproducible offline."),
        code(
            """
countries = pd.read_json(ROOT / "data/reference/countries.json")
print(f"Country records: {len(countries):,}")
print(countries["source"].value_counts().to_dict())
countries[countries["country_name"].isin(["United Kingdom", "Ireland", "United States", "Czechia"])]
"""
        ),
        md("## Initial data-quality observations\n\nThese are the problems the cleaning stage must handle explicitly rather than silently drop."),
        code(
            """
checks = pd.DataFrame(
    [
        {"issue": "Missing Customer ID", "rows": int(raw["customer_id"].isna().sum())},
        {"issue": "Cancellation invoices (C-prefixed)", "rows": int(raw["invoice_no"].astype(str).str.upper().str.startswith("C").sum())},
        {"issue": "Negative quantity", "rows": int((raw["quantity"] < 0).sum())},
        {"issue": "Zero or negative price", "rows": int((raw["unit_price"] <= 0).sum())},
        {"issue": "Missing description", "rows": int(raw["description"].isna().sum())},
    ]
)
checks["share"] = (checks["rows"] / len(raw)).map(lambda value: f"{value:.2%}")
display(checks)
"""
        ),
        md(
            """
## What this notebook establishes

- The project uses a **real, citable dataset**, not a synthetic toy table.
- The raw file is cached as parquet and hashed; the committed sample is independently hashed.
- Missing Customer IDs are **22.8% of raw rows**, so excluding them from customer modelling is a
  material design decision, not a footnote.
- Country enrichment is reproducible and falls back to a static mapping if the API is unavailable.

Next: [02_cleaning_validation.ipynb](02_cleaning_validation.ipynb)
"""
        ),
    ]
    build("01_data_acquisition.ipynb", cells)


def notebook_02() -> None:
    cells = [
        md(
            """
# 02 · Cleaning, validation, and the quality gate

The cleaning stage preserves auditability: it **flags** suspicious rows instead of deleting them.
Validation is a separate, blocking gate. This separation matters because a model can be accurate on a
silently filtered dataset while the business still cannot reconcile revenue.
"""
        ),
        code(
            """
import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
cleaning = json.loads((ROOT / "reports/cleaning_log.json").read_text())
quality = json.loads((ROOT / "reports/data_quality.json").read_text())

print(f"Input rows: {cleaning['input_rows']:,}")
print(f"Output rows: {cleaning['output_rows']:,}")
print(f"Customers: {cleaning['customers']:,}")
print(f"Missing Customer ID: {cleaning['missing_customer_share']:.2%}")
print(f"Returns: {cleaning['return_rows']:,}")
print(f"Cancellations: {cleaning['cancellation_rows']:,}")
print(f"Outlier quantity rows: {cleaning['outlier_quantity_rows']:,}")
print(f"Outlier price rows: {cleaning['outlier_price_rows']:,}")
"""
        ),
        md("## Cleaning steps and row impact"),
        code(
            """
steps = pd.DataFrame(cleaning["steps"])
steps["rows_removed"] = steps["rows_removed"].astype(int)
steps["step"] = steps["step"].str.replace("_", " ").str.title()
display(steps)
"""
        ),
        md("## Validation checks\n\nThe Pandera schema is declared in `src/retailpulse/validate.py`. It enforces dtypes and value rules; the additional checks enforce business thresholds."),
        code(
            """
checks = pd.DataFrame(quality["checks"])
checks
"""
        ),
        md("## Missingness profile"),
        code(
            """
missing = pd.DataFrame(quality["missingness"]).sort_values("Missing count", ascending=False)
display(missing.head(15))
print("Missing Customer ID share:", f"{quality['summary']['missing_customer_share']:.2%}")
"""
        ),
        md("## Special rows retained and flagged"),
        code(
            """
clean = pd.read_parquet(ROOT / "data/processed/transactions_clean.parquet")
flags = pd.DataFrame(
    [
        {"flag": "is_return", "rows": int(clean["is_return"].sum())},
        {"flag": "is_cancellation", "rows": int(clean["is_cancellation"].sum())},
        {"flag": "is_missing_customer", "rows": int(clean["is_missing_customer"].sum())},
        {"flag": "is_outlier_quantity", "rows": int(clean["is_outlier_quantity"].sum())},
        {"flag": "is_outlier_price", "rows": int(clean["is_outlier_price"].sum())},
        {"flag": "is_zero_or_negative_price", "rows": int(clean["is_zero_or_negative_price"].sum())},
    ]
)
flags["share"] = (flags["rows"] / len(clean)).map(lambda value: f"{value:.2%}")
display(flags)
"""
        ),
        md("## The negative-price case\n\nFive rows are accounting adjustments labelled **“Adjust bad debt”** with negative prices. They are real rows, not corrupt records. The validation contract therefore warns, flags, and excludes them from sales/revenue views instead of failing the pipeline."),
        code(
            """
bad_debt = clean.loc[clean["unit_price"] < 0, ["invoice_no", "stock_code", "description", "quantity", "unit_price", "customer_id"]]
bad_debt
"""
        ),
        md("## HTML quality report\n\nThe full evidence report is written to `reports/data_quality.html` and captured as a screenshot in the capstone document."),
        code(
            """
quality_html = ROOT / "reports/data_quality.html"
print("Report exists:", quality_html.exists(), "| bytes:", quality_html.stat().st_size)
screenshot = ROOT / "docs/screenshots/03_data_quality_report.png"
if screenshot.exists():
    display(Image(filename=str(screenshot), width=950))
else:
    print("Screenshot is generated by scripts/capture_screenshots.py after the dashboard build.")
"""
        ),
        md(
            """
## What this notebook establishes

- 1,033,034 rows pass a **blocking** schema and threshold gate.
- Missing Customer IDs are retained for revenue analysis but flagged; they are excluded from
  customer-level features.
- Returns, cancellations, outliers, and accounting adjustments remain auditable.
- Validation is reproducible and emits both machine-readable JSON and a human-readable HTML report.

Next: [03_eda_insights.ipynb](03_eda_insights.ipynb)
"""
        ),
    ]
    build("02_cleaning_validation.ipynb", cells)


def notebook_03() -> None:
    cells = [
        md(
            """
# 03 · Exploratory analysis: where revenue and risk live

The EDA is organised around decisions, not chart types: seasonality, geographic concentration,
product concentration, returns, customer value, and churn by segment.
"""
        ),
        code(
            """
import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
eda = json.loads((ROOT / "reports/eda_summary.json").read_text())
figures = ROOT / "reports/figures"

summary = pd.DataFrame(
    [
        {"metric": "Rows", "value": f"{eda['rows']:,}"},
        {"metric": "Customers", "value": f"{eda['customers']:,}"},
        {"metric": "Invoices", "value": f"{eda['invoices']:,}"},
        {"metric": "Revenue", "value": f"£{eda['total_revenue']:,.0f}"},
        {"metric": "Average order value", "value": f"£{eda['average_order_value']:,.2f}"},
        {"metric": "Top country", "value": f"{eda['top_country']} ({eda['top_country_share']:.1%})"},
        {"metric": "Top 20% SKU revenue share", "value": f"{eda['top_20pct_product_revenue_share']:.1%}"},
        {"metric": "Return rate", "value": f"{eda['return_rate']:.1%}"},
        {"metric": "Test churn rate", "value": f"{eda['churn_rate']:.1%}"},
    ]
)
display(summary)
"""
        ),
        md("## Revenue and orders over time\n\nThe November–December gifting peak is the dominant seasonal pattern. This matters for churn because a customer acquired in November may look active at a December snapshot even if their underlying repeat behaviour is weak."),
        code("display(Image(filename=str(figures / '01_monthly_revenue.png'), width=980))"),
        md("## Geographic concentration\n\nThe UK is the anchor market. International markets are smaller, but their retention economics differ; the dashboard keeps country as a filter and a churn-risk dimension."),
        code("display(Image(filename=str(figures / '02_revenue_by_country.png'), width=900))"),
        md("## Product concentration\n\nA small set of gift and homeware lines carries a large share of revenue. The top 20% of SKUs account for roughly four-fifths of revenue, so assortment changes can move the churn base."),
        code("display(Image(filename=str(figures / '03_top_products.png'), width=920))"),
        code("display(Image(filename=str(figures / '04_product_pareto.png'), width=820))"),
        md("## Category mix"),
        code("display(Image(filename=str(figures / '05_category_mix.png'), width=880))"),
        md("## Returns are persistent\n\nReturns are not a one-off anomaly. They are a margin risk and a signal that product/fit expectations may be part of the churn story."),
        code("display(Image(filename=str(figures / '06_returns_monthly.png'), width=980))"),
        md("## RFM segments and churn\n\nRFM scores are computed **only from the observation window**. The churn label is future data, so this chart is descriptive evidence, not a leakage path."),
        code("display(Image(filename=str(figures / '07_rfm_segments.png'), width=900))"),
        code("display(Image(filename=str(figures / '08_churn_by_segment.png'), width=900))"),
        md("## Correlation and cohort retention"),
        code("display(Image(filename=str(figures / '09_correlation_heatmap.png'), width=860))"),
        code("display(Image(filename=str(figures / '10_cohort_retention.png'), width=940))"),
        md("## Distribution of customer value\n\nThe heavy right tail is why the modelling pipeline uses median imputation, standard scaling inside the pipeline, and tree-based models."),
        code("display(Image(filename=str(figures / '11_feature_distributions.png'), width=980))"),
        md("## Segment economics"),
        code(
            """
segments = pd.DataFrame(eda["rfm_segments"]).sort_values("revenue", ascending=False)
segments["revenue"] = segments["revenue"].map(lambda value: f"£{value:,.0f}")
segments["churn_rate"] = segments["churn_rate"].map(lambda value: f"{value:.1%}")
segments
"""
        ),
        md(
            """
## What this notebook establishes

- Revenue is **seasonal and concentrated**: Q4 gifting and a small product tail dominate.
- The UK accounts for **85%** of revenue; international markets are a diversification opportunity.
- Returns run at about **9%** of sold units, so quality and fulfilment belong in the churn narrative.
- RFM segments give the business an interpretable bridge between raw transactions and model scores.

Next: [04_feature_engineering.ipynb](04_feature_engineering.ipynb)
"""
        ),
    ]
    build("03_eda_insights.ipynb", cells)


def notebook_04() -> None:
    cells = [
        md(
            """
# 04 · Leakage-safe feature engineering and selection

This is the most important notebook for model credibility. The feature snapshot and the label window
are separated in time. The code asserts that future columns never enter the model contract.
"""
        ),
        code(
            """
import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

from retailpulse.features import feature_columns, feature_data_dictionary

ROOT = Path.cwd()
train = pd.read_parquet(ROOT / "data/processed/train.parquet")
test = pd.read_parquet(ROOT / "data/processed/test.parquet")
split = json.loads((ROOT / "reports/split_metadata.json").read_text())
selection = json.loads((ROOT / "reports/feature_selection_summary.json").read_text())
figures = ROOT / "reports/figures"

print("Train:", train.shape, "| Test:", test.shape)
print("Train snapshot:", split["train_snapshot"], "| Test snapshot:", split["test_snapshot"])
print("Observation months:", split["observation_months"], "| Label months:", split["label_months"])
print("Train churn rate:", f"{split['train_churn_rate']:.1%}")
print("Test churn rate:", f"{split['test_churn_rate']:.1%}")
"""
        ),
        md("## The feature contract\n\nOnly these 24 columns are allowed into the preprocessor. `future_orders`, `future_revenue`, and `churn` are intentionally absent."),
        code(
            """
columns = feature_columns()
model_columns = columns["numeric"] + columns["categorical"] + columns["text"]
print(f"{len(model_columns)} model inputs")
display(pd.DataFrame({"numeric": pd.Series(columns["numeric"]), "categorical": pd.Series(columns["categorical"]), "text": pd.Series(columns["text"])}))
"""
        ),
        code(
            """
forbidden = {"churn", "future_orders", "future_revenue"}
assert forbidden.isdisjoint(model_columns), "Label leakage detected"
assert train["snapshot_date"].nunique() == 1
assert test["snapshot_date"].nunique() == 1
print("Leakage assertion passed: no label or future column is a model input.")
"""
        ),
        md("## What a row means\n\nEach row is one customer at one snapshot date. The features summarise the preceding 12 months; the label summarises the following 6 months."),
        code(
            """
show = [
    "customer_id", "snapshot_date", "recency_days", "frequency_orders", "monetary_total",
    "return_rate", "country", "country_region", "product_text", "churn", "future_orders", "future_revenue"
]
display(train[show].head(8))
"""
        ),
        md("## Feature dictionary"),
        code("display(feature_data_dictionary())"),
        md("## Missing values are handled inside the pipeline\n\nThe table below is evidence that imputation is necessary, not a reason to drop customers."),
        code(
            """
missing = train[model_columns].isna().mean().sort_values(ascending=False)
display(missing[missing > 0].rename("missing_share").to_frame().assign(missing_share=lambda d: (d["missing_share"] * 100).round(2)))
print("Columns with no missing values:", int((missing == 0).sum()))
"""
        ),
        md("## Feature selection: filter, wrapper, embedded\n\nMutual information, RFE with logistic regression, and random-forest importance are compared. The selection is evidence for the report; the final model still uses the full feature contract, because the CV difference is small and the full set is more stable."),
        code(
            """
filter_table = pd.read_csv(ROOT / "reports/feature_selection.csv")
display(filter_table.head(20))
"""
        ),
        code(
            """
comparison = pd.read_csv(ROOT / "reports/feature_selection_comparison.csv")
display(comparison)
print("Selected features:", ", ".join(selection["selected_features"]))
print("CV PR-AUC all numeric:", round(selection["cv_all_pr_auc"], 4))
print("CV PR-AUC selected:", round(selection["cv_selected_pr_auc"], 4))
"""
        ),
        md("## PCA and t-SNE views\n\nThese are diagnostic views, not model inputs. They show that churn is not a simple linear separation in feature space, which supports using tree-based models."),
        code("display(Image(filename=str(figures / '15_pca_projection.png'), width=800))"),
        code("display(Image(filename=str(figures / '16_tsne_projection.png'), width=800))"),
        md(
            """
## What this notebook establishes

- **No future leakage:** the feature contract and an executable assertion exclude labels and future
  aggregates.
- **Out-of-time design:** train and test snapshots are six months apart, and each row uses only its
  own observation window.
- **Selection evidence:** filter, wrapper, and embedded methods are compared; the full feature set is
  retained for stability.
- **Preprocessing is inside the pipeline:** imputation, scaling, one-hot encoding, TF-IDF, and SVD are
  fitted only on training folds.

Next: [05_modeling_experiments.ipynb](05_modeling_experiments.ipynb)
"""
        ),
    ]
    build("04_feature_engineering.ipynb", cells)


def notebook_05() -> None:
    cells = [
        md(
            """
# 05 · Modelling experiments and MLflow tracking

Seven runs compare a prior-only baseline, logistic regression, random forest, and
HistGradientBoosting, each with and without SMOTE. Selection uses **average precision (PR-AUC)** on
the out-of-time test set, because the positive class is the business-relevant minority.
"""
        ),
        code(
            """
import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
comparison = pd.read_csv(ROOT / "reports/model_comparison.csv")
metadata = json.loads((ROOT / "models/model_metadata.json").read_text())
metrics = json.loads((ROOT / "reports/metrics.json").read_text())
figures = ROOT / "reports/figures"

show = comparison[["label", "roc_auc", "pr_auc", "precision", "recall", "f1", "lift_at_10pct", "capture_at_10pct"]].copy()
show.columns = ["Model", "ROC-AUC", "PR-AUC", "Precision", "Recall", "F1", "Lift@10%", "Capture@10%"]
display(show.style.format({c: "{:.3f}" for c in ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"]}).format({"Lift@10%": "{:.2f}×", "Capture@10%": "{:.1%}"}))
"""
        ),
        md("## Selected model and test-set composition"),
        code(
            """
print("Selected model:", metadata["best_label"])
print("Train snapshot:", metadata["train_snapshot"], "| rows:", f"{metadata['train_rows']:,}")
print("Test snapshot:", metadata["test_snapshot"], "| rows:", f"{metadata['test_rows']:,}")
print("Train churn rate:", f"{metadata['train_churn_rate']:.1%}")
print("Test churn rate:", f"{metadata['test_churn_rate']:.1%}")
print("MLflow run ID:", metadata["mlflow_run_id"])
"""
        ),
        md("## Discrimination and ranking quality"),
        code(
            """
metric_table = pd.DataFrame(
    [
        {"metric": "ROC-AUC", "value": metrics["roc_auc"]},
        {"metric": "PR-AUC (average precision)", "value": metrics["pr_auc"]},
        {"metric": "Brier score", "value": metrics["brier_score"]},
        {"metric": "Lift @ top 10%", "value": metrics["lift_at_10pct"]},
        {"metric": "Churner capture @ top 10%", "value": metrics["capture_at_10pct"]},
        {"metric": "Lift @ top 20%", "value": metrics["lift_at_20pct"]},
        {"metric": "Churner capture @ top 20%", "value": metrics["capture_at_20pct"]},
    ]
)
display(metric_table)
"""
        ),
        code("display(Image(filename=str(figures / '12_roc_pr_curves.png'), width=1000))"),
        md("## Threshold trade-off\n\nThe F1-optimised threshold is about 0.49. If the retention team wants higher recall, the threshold can be lowered; the dashboard exposes this trade-off directly."),
        code(
            """
thresholds = pd.DataFrame(
    [
        {"policy": "Default 0.50", **metrics["default_threshold"]},
        {"policy": "F1-optimised", **metrics["f1_threshold"]},
        {"policy": "Recall target 0.60", **metrics["recall_target_threshold"]},
    ]
)
display(thresholds[["policy", "threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn"]])
"""
        ),
        md("## Confusion matrix and calibration"),
        code("display(Image(filename=str(figures / 'random_forest_confusion_matrix.png'), width=520))"),
        code("display(Image(filename=str(figures / 'random_forest_calibration.png'), width=620))"),
        md("## Lift table"),
        code(
            """
lift = pd.read_csv(figures / "random_forest_lift.csv")
display(lift.style.format({"capture_rate": "{:.1%}", "churn_rate_in_bucket": "{:.1%}", "lift": "{:.2f}×"}))
"""
        ),
        md("## MLflow experiment log\n\nMLflow uses a SQLite backend so the experiment history is local, portable, and inspectable."),
        code(
            """
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["retailpulse-churn"])
cols = ["run_id", "tags.mlflow.runName", "metrics.roc_auc", "metrics.pr_auc", "metrics.f1", "metrics.lift_at_10pct", "status"]
available = [c for c in cols if c in runs.columns]
display(runs[available].sort_values("metrics.pr_auc", ascending=False).head(10))
"""
        ),
        md(
            """
## What this notebook establishes

- The baseline has ROC-AUC 0.500 and PR-AUC equal to the base rate; the selected model adds real
  ranking signal.
- The random forest wins on PR-AUC (0.697), narrowly ahead of the SMOTE variant.
- At the F1 threshold, recall is 0.886 with precision 0.583, which is appropriate for a retention
  shortlist that will be reviewed by humans.
- Lift at the top 10% is **1.85×**, so a campaign aimed at the top decile is materially more efficient
  than random targeting.

Next: [06_explainability.ipynb](06_explainability.ipynb)
"""
        ),
    ]
    build("05_modeling_experiments.ipynb", cells)


def notebook_06() -> None:
    cells = [
        md(
            """
# 06 · Explainability and business interpretation

A churn score is only useful if a retention team can understand and challenge it. This notebook
combines impurity importance, permutation importance, SHAP, and the highest-risk customer list.
"""
        ),
        code(
            """
import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
figures = ROOT / "reports/figures"
metadata = json.loads((ROOT / "models/model_metadata.json").read_text())
metrics = json.loads((ROOT / "reports/metrics.json").read_text())
top_risk = pd.read_parquet(ROOT / "data/processed/dashboard/top_risk.parquet")

print("Explaining:", metadata["best_label"])
print("Chosen threshold:", metrics["chosen_threshold"])
"""
        ),
        md("## Impurity importance\n\nImpurity importance is fast and model-specific. It is a useful first look, but it can inflate continuous or high-cardinality features."),
        code("display(Image(filename=str(figures / 'random_forest_feature_importance.png'), width=900))"),
        md("## Permutation importance\n\nPermutation importance measures the drop in ROC-AUC when a feature is shuffled on the **out-of-time test set**. It is slower but more honest about generalization."),
        code("display(Image(filename=str(figures / '13_permutation_importance.png'), width=900))"),
        md("## SHAP summary\n\nSHAP shows direction as well as magnitude. Recency, frequency, monetary value, and recent order behaviour dominate, which is consistent with the churn definition and the RFM narrative."),
        code("display(Image(filename=str(figures / '14_shap_summary.png'), width=950))"),
        md("## Highest-risk customers\n\nThe operational output is a ranked list with probability, RFM segment, value, recency, and frequency. A retention team can sort by value or probability depending on the campaign budget."),
        code(
            """
show = top_risk.head(25).copy()
show["churn_probability"] = show["churn_probability"].map(lambda value: f"{value:.1%}")
show["monetary_total"] = show["monetary_total"].map(lambda value: f"£{value:,.0f}")
display(show)
"""
        ),
        md("## Segment-level reading"),
        code(
            """
segments = pd.read_parquet(ROOT / "data/processed/dashboard/segments.parquet")
segments["revenue"] = segments["revenue"].map(lambda value: f"£{value:,.0f}")
segments["avg_probability"] = segments["avg_probability"].map(lambda value: f"{value:.1%}")
segments["churn_rate"] = segments["churn_rate"].map(lambda value: f"{value:.1%}")
segments
"""
        ),
        md("## Business interpretation\n\n- **Recency is the strongest signal.** Customers who have not purchased recently are more likely to be labelled churners.\n- **Frequency and monetary value interact.** High-value customers with long recency are the most expensive false negatives, so the risk list should be value-weighted.\n- **Returns and cancellations** add nuance: a customer with high return activity may be dissatisfied rather than merely inactive.\n- **Country and product text** provide context but are not causal levers. A retention action should be tested, not assumed."),
        md(
            """
## What this notebook establishes

- The model's drivers are consistent with domain expectations, which is a sanity check, not proof of
  causality.
- The highest-risk list is directly usable for human review and campaign prioritisation.
- Explainability is integrated into the artifact pipeline, not bolted on after the fact.

Next: [07_dashboard_walkthrough.ipynb](07_dashboard_walkthrough.ipynb)
"""
        ),
    ]
    build("06_explainability.ipynb", cells)


def notebook_07() -> None:
    cells = [
        md(
            """
# 07 · Dashboard, deployment, and limitations

The dashboard is the decision surface: it turns the model and the transaction store into filters,
segments, threshold simulation, and an exportable risk list. This notebook documents the five pages
and the exported scoring artifact.
"""
        ),
        code(
            """
import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
shots = ROOT / "docs/screenshots"
summary = json.loads((ROOT / "data/processed/dashboard/dashboard_summary.json").read_text())
kpis = summary["kpis"]

pd.DataFrame(
    [
        {"KPI": "Revenue", "Value": f"£{kpis['total_revenue']:,.0f}"},
        {"KPI": "Orders", "Value": f"{kpis['total_orders']:,}"},
        {"KPI": "Customers", "Value": f"{kpis['total_customers']:,}"},
        {"KPI": "Churn rate", "Value": f"{kpis['churn_rate']:.1%}"},
        {"KPI": "High-risk customers", "Value": f"{kpis['high_risk_customers']:,}"},
        {"KPI": "High-risk value", "Value": f"£{kpis['high_risk_revenue']:,.0f}"},
        {"KPI": "Model PR-AUC", "Value": f"{kpis['model_pr_auc']:.3f}"},
    ]
)
"""
        ),
        md("## Executive Overview"),
        code(
            """
path = shots / "08_dashboard_executive.png"
display(Image(filename=str(path), width=1000)) if path.exists() else print("Run scripts/capture_screenshots.py to generate dashboard evidence.")
"""
        ),
        md("## Revenue & Products"),
        code(
            """
path = shots / "09_dashboard_revenue.png"
display(Image(filename=str(path), width=1000)) if path.exists() else print("Screenshot pending.")
"""
        ),
        md("## Customer Intelligence"),
        code(
            """
path = shots / "10_dashboard_customers.png"
display(Image(filename=str(path), width=1000)) if path.exists() else print("Screenshot pending.")
"""
        ),
        md("## Churn Lab"),
        code(
            """
path = shots / "11_dashboard_churn_lab.png"
display(Image(filename=str(path), width=1000)) if path.exists() else print("Screenshot pending.")
"""
        ),
        md("## Data Quality & Lineage"),
        code(
            """
path = shots / "12_dashboard_data_quality.png"
display(Image(filename=str(path), width=1000)) if path.exists() else print("Screenshot pending.")
"""
        ),
        md("## Batch scoring artifact\n\nThe exported joblib pipeline contains preprocessing and the fitted model, so scoring does not depend on the notebook session."),
        code(
            """
import joblib

from retailpulse.features import feature_columns
from retailpulse.modeling import predict_frame

model = joblib.load(ROOT / "models/churn_pipeline.joblib")
test = pd.read_parquet(ROOT / "data/processed/test.parquet")
scored = predict_frame(model, test)
display(scored[["customer_id", "country", "monetary_total", "churn_probability", "risk_band"]].sort_values("churn_probability", ascending=False).head(10))
print("Scored rows:", len(scored))
print("Mean churn probability:", round(scored["churn_probability"].mean(), 3))
"""
        ),
        md("## Model card excerpt"),
        code("print((ROOT / 'models/model_card.md').read_text()[:2400])"),
        md("## Limitations and next steps\n\n- **Fixed-window churn** is a proxy. A rolling survival model would answer “when” as well as “whether”.\n- **No causal uplift.** The model prioritises who is at risk; it does not estimate the effect of a discount or call.\n- **Anonymous transactions** are excluded from customer modelling, which may understate the active base.\n- **Drift monitoring** should track feature distributions, calibration, and capture rate before retraining.\n- **Operational integration** would add a CRM export, campaign holdout, and a feedback loop."),
        md("## Run it locally\n\n```bash\nuv run streamlit run dashboard/app.py\nuv run mlflow ui --backend-store-uri sqlite:///mlflow.db\n```\n\nThe dashboard reads `data/processed/dashboard/*.parquet` and starts without retraining."),
    ]
    build("07_dashboard_walkthrough.ipynb", cells)


def main() -> None:
    notebook_01()
    notebook_02()
    notebook_03()
    notebook_04()
    notebook_05()
    notebook_06()
    print("Notebooks 01–06 complete. Run notebook_07 after screenshots.")


if __name__ == "__main__":
    main()
