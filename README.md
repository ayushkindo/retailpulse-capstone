# RetailPulse — AI-Ready Customer Churn & Revenue Intelligence

RetailPulse is an end-to-end data-engineering, analytics, and machine-learning platform built on the
real **UCI Online Retail II** dataset. It converts messy transaction data into a validated analytical
store, leakage-safe customer features, tracked churn experiments, an explainable exported model, and a
five-page decision dashboard.

The capstone question is deliberately practical:

> **Which customers are likely to stop buying, how much revenue is exposed, and what evidence would a
> retention team need to act before the churn happens?**

![RetailPulse architecture](reports/figures/00_architecture.png)

## Headline results

| Metric | Result |
|---|---:|
| Raw transactions | 1,067,371 |
| Cleaned, validated transactions | 1,033,034 |
| Identified customers | 5,942 |
| Invoices | 53,628 |
| Revenue in scope | £20.48M |
| Train snapshot | 2010-12-01 (4,266 customers) |
| Out-of-time test snapshot | 2011-06-01 (4,338 customers) |
| Test churn rate | 43.1% |
| Selected model | Random forest |
| ROC-AUC (out-of-time) | 0.784 |
| PR-AUC / average precision | 0.697 |
| Recall at F1 threshold | 0.886 |
| Lift at top 10% | 1.85× |
| Churners captured in top 10% | 18.5% |
| High-risk customers | 2,283 |
| High-risk historical value | £1.19M |

The dataset is imbalanced and the positive class is the business-relevant one, so **PR-AUC, recall,
lift, and capture** are reported alongside ROC-AUC. The model is a prioritisation signal, not a causal
claim or an automated denial system.

## Why this project is AI-ready

- **Provenance:** source URL, citation, SHA-256 manifest, row counts, and a committed offline sample.
- **Quality gate:** Pandera schema plus range, uniqueness, missingness, and flag-consistency checks.
- **Leakage-safe design:** features use only the 12-month observation window; the label uses the next
  6 months. `future_orders` and `future_revenue` are evaluation-only and never model inputs.
- **Out-of-time validation:** train on the 2010-12 snapshot, test on the 2011-06 snapshot.
- **Reproducible experiments:** seven tracked MLflow runs (Dummy, Logistic, Random Forest,
  HistGradientBoosting, with and without SMOTE).
- **Explainability:** impurity importance, permutation importance, SHAP, calibration, lift, and
  threshold trade-offs.
- **Reusable artifact:** a joblib preprocessing + model pipeline, a model card, and a batch-scoring CLI.
- **Decision surface:** an interactive Streamlit/Plotly dashboard with filters, RFM segments, cohort
  retention, churn simulation, batch upload, and a data-quality page.
- **Engineering discipline:** 47+ unit tests, ruff linting, GitHub Actions CI, and a deterministic
  sample mode for offline demos.

## Repository map

```text
retailpulse-capstone/
├─ config/config.yaml               # paths, snapshots, thresholds, model settings
├─ dashboard/app.py                 # five-page Streamlit application
├─ data/
│  ├─ sample/                       # committed 80k-row sample + manifest
│  ├─ raw/                          # downloaded cache (git-ignored)
│  ├─ processed/                    # clean parquet, train/test, star schema (git-ignored)
│  └─ sqlite/                       # SQL analysis mirror (git-ignored)
├─ docs/
│  ├─ data_dictionary.md
│  ├─ screenshots/                  # evidence captured with Playwright
│  └─ RetailPulse_Capstone_Report.docx / .pdf
├─ models/
│  ├─ churn_pipeline.joblib         # exported preprocessing + model
│  ├─ model_card.md
│  └─ model_metadata.json
├─ notebooks/                       # executed 01–07 evidence notebooks
├─ reports/                         # figures, data-quality HTML, metrics, logs
├─ scripts/                         # download, SQLite, screenshots, report, notebooks
├─ src/retailpulse/
│  ├─ ingest/                       # UCI download, sample, World Bank API
│  ├─ clean.py                      # flags, categories, date features
│  ├─ validate.py                   # Pandera schema + HTML quality report
│  ├─ features.py                   # leakage-safe RFM/date/text features
│  ├─ eda.py                        # publication figures + profile
│  ├─ selection.py                  # filter/wrapper/embedded + PCA/t-SNE
│  ├─ modeling.py                   # models, SMOTE, metrics, MLflow, SHAP
│  ├─ dashboard_data.py             # precomputed dashboard aggregates
│  ├─ predict.py                    # batch scoring
│  ├─ pipeline.py                   # eight-stage orchestrator
│  └─ cli.py                        # `retailpulse` command
└─ tests/                           # unit and integration tests
```

## Quickstart

### 1. Install

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and Git.

```bash
git clone <repository-url>
cd retailpulse-capstone
uv sync --all-extras
```

### 2. Download and build the cache

```bash
uv run python scripts/download_data.py --force
```

This downloads the 43 MB UCI archive, reads both yearly sheets, writes a parquet cache, creates the
committed 80,000-row sample, and records SHA-256 hashes in `data/raw/manifest.json` and
`data/sample/manifest.json`.

### 3. Run the full pipeline

```bash
uv run python -m retailpulse.pipeline
```

Stages: acquisition → country enrichment → cleaning → validation → snapshot features/labels → EDA →
feature selection + seven MLflow runs → dashboard data + SQLite + star schema.

For a fast, offline demo:

```bash
uv run python -m retailpulse.pipeline --sample
```

Disable tracking or EDA when iterating:

```bash
uv run python -m retailpulse.pipeline --sample --skip-mlflow --skip-eda
```

### 4. Explore the evidence

```bash
uv run streamlit run dashboard/app.py
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

- Dashboard: <http://localhost:8501>
- MLflow: <http://localhost:5000>
- Data-quality report: `reports/data_quality.html`
- EDA profile: `reports/profile.html`
- Figures: `reports/figures/`

### 5. Score new customers

```bash
uv run python -m retailpulse.predict \
  --input data/processed/test.parquet \
  --output reports/scored_customers.csv \
  --model models/churn_pipeline.joblib
```

The CSV must contain the 24 feature columns documented in `docs/data_dictionary.md`. The output adds
`churn_probability` and `risk_band`.

## Dashboard

The Streamlit app has five pages:

1. **Executive Overview** — revenue, orders, customers, return rate, churn rate, revenue at risk.
2. **Revenue & Products** — monthly revenue, country mix, product Pareto, seasonality heatmap, returns.
3. **Customer Intelligence** — RFM segments, cohort retention, value/recency scatter, risk distribution.
4. **Churn Lab** — model comparison, ROC/PR, threshold simulator, confusion matrix, SHAP, top-risk list,
   CSV download, and batch scoring.
5. **Data Quality & Lineage** — validation checks, missingness, provenance hashes, limitations.

The dashboard reads precomputed parquet tables, so it starts in seconds and does not retrain models.

## Model card (short form)

- **Task:** predict no purchase in the 6-month label window after a snapshot.
- **Training:** 2010-12-01 snapshot, 4,266 customers, 51.9% churn.
- **Out-of-time test:** 2011-06-01 snapshot, 4,338 customers, 43.1% churn.
- **Selected model:** Random forest (`n_estimators=300`, `min_samples_leaf=3`, balanced subsampling,
  tuned with `RandomizedSearchCV` on average precision).
- **Features:** 21 numeric RFM/behaviour features, 2 categorical country features, and a TF-IDF +
  TruncatedSVD representation of purchased product descriptions.
- **Imbalance:** class weights and SMOTE variants compared; the non-SMOTE random forest won on PR-AUC.
- **Intended use:** retention prioritisation, analyst investigation, campaign targeting.
- **Not intended for:** credit, service denial, automated individual decisions, or causal uplift claims.
- **Limitations:** UK-centric data, anonymous transactions excluded from customer modelling, fixed
  time-window definition, and no guarantee of transportability to another retailer.

See [`models/model_card.md`](models/model_card.md) for the full card.

## Reproducibility

- Python 3.12, dependencies pinned by `uv.lock`.
- Random seed `42` for sampling, splits, models, and searches.
- MLflow tracking URI: `sqlite:///mlflow.db`; experiment: `retailpulse-churn`.
- All report numbers are regenerated from `reports/pipeline_summary.json`, `reports/metrics.json`,
  `reports/model_comparison.csv`, and `reports/eda_summary.json`.
- The committed sample allows the complete pipeline to run without network access.

## Testing and quality

```bash
uv run ruff check src tests scripts dashboard
uv run pytest -q
uv run pytest --cov=retailpulse --cov-report=term-missing
```

The suite covers helper functions, raw-column normalization, cleaning flags, country aliases, API
fallback, Pandera validation, HTML reporting, snapshot leakage, churn labels, RFM/risk bands, SMOTE
pipelines, metric generation, and the prediction contract.

GitHub Actions runs lint and tests on every push and pull request.

## Data source and citation

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository.
DOI: [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D).
Dataset page: <https://archive.ics.uci.edu/dataset/502/online+retail+ii>.

Country metadata is enriched from the World Bank Countries API:
<https://api.worldbank.org/v2/country?format=json&per_page=400>.

The dataset contains transactions from a UK-based non-store online retailer between 2009-12-01 and
2011-12-09. Customer IDs are anonymous. The project retains missing-ID rows for revenue analysis but
excludes them from customer-level churn modelling, and documents that trade-off explicitly.

## Limitations

- Churn is defined as **no purchase in a fixed 6-month window**, not as a permanent state.
- The label window for the test snapshot ends at 2011-12-01, just before the dataset ends, so the test
  set is genuinely out-of-time.
- The model uses historical behaviour, not campaign response; reported lift is prioritisation lift,
  not causal uplift.
- Product text is a TF-IDF/SVD compression, which is interpretable at a high level but not a full NLP
  solution.
- Drift monitoring and retraining triggers are designed for, but not deployed in, this capstone.

## License

Code is released under the MIT License. The dataset remains subject to the UCI terms of use.
