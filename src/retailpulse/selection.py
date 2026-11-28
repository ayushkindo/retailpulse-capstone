"""Feature selection, PCA and t-SNE evidence for Unit 4."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from retailpulse.features import NUMERIC_FEATURES
from retailpulse.utils import write_json

LOGGER = logging.getLogger(__name__)


def _numeric_matrix(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    columns = [column for column in NUMERIC_FEATURES if column in train.columns]
    X = train[columns].copy()
    y = train["churn"].astype(int)
    return X, y, columns


def _prep(X: pd.DataFrame) -> np.ndarray:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    return scaler.fit_transform(imputer.fit_transform(X))


def run_feature_selection(
    train: pd.DataFrame,
    config: dict[str, Any],
    reports_dir: str | Path,
) -> dict[str, Any]:
    reports_dir = Path(reports_dir)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    X, y, columns = _numeric_matrix(train)
    if X.empty or y.nunique() < 2:
        LOGGER.warning("Feature selection skipped: insufficient data")
        return {}

    prepared = _prep(X)
    k = min(int(config["model"]["top_k_features"]), len(columns))

    # Filter method
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    selector.fit(prepared, y)
    filter_scores = pd.DataFrame(
        {"feature": columns, "mutual_information": selector.scores_, "selected": selector.get_support()}
    ).sort_values("mutual_information", ascending=False)

    # Wrapper method
    rfe = RFE(
        estimator=LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear"),
        n_features_to_select=k,
        step=1,
    )
    rfe.fit(prepared, y)
    wrapper = pd.DataFrame(
        {"feature": columns, "rfe_rank": rfe.ranking_, "selected": rfe.support_}
    ).sort_values("rfe_rank")

    # Embedded method
    forest = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=int(config["model"]["random_state"]),
        n_jobs=-1,
    )
    forest.fit(prepared, y)
    embedded = pd.DataFrame(
        {"feature": columns, "tree_importance": forest.feature_importances_}
    ).sort_values("tree_importance", ascending=False)
    embedded["selected"] = False
    embedded.loc[embedded.head(k).index, "selected"] = True

    combined = (
        filter_scores.rename(columns={"selected": "filter_selected"})
        .merge(wrapper.rename(columns={"selected": "wrapper_selected"}), on="feature", how="outer")
        .merge(embedded.rename(columns={"selected": "embedded_selected"}), on="feature", how="outer")
        .sort_values("mutual_information", ascending=False)
    )
    combined.to_csv(reports_dir / "feature_selection.csv", index=False)

    selected = sorted(
        set(filter_scores.loc[filter_scores["selected"], "feature"])
        | set(wrapper.loc[wrapper["selected"], "feature"])
        | set(embedded.loc[embedded["selected"], "feature"])
    )
    write_json({"selected_features": selected, "k": k}, reports_dir / "selected_features.json")

    # Cross-validated comparison: all numeric vs selected numeric.
    cv = StratifiedKFold(n_splits=min(3, max(2, int(y.value_counts().min()))), shuffle=True, random_state=int(config["model"]["random_state"]))
    base_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")),
        ]
    )
    cv_all = cross_val_score(base_pipeline, X, y, cv=cv, scoring="average_precision", n_jobs=-1)
    cv_selected = cross_val_score(base_pipeline, X[selected], y, cv=cv, scoring="average_precision", n_jobs=-1)
    comparison = pd.DataFrame(
        [
            {"variant": "All numeric features", "n_features": len(columns), "mean_pr_auc": cv_all.mean(), "std": cv_all.std()},
            {"variant": "Selected numeric features", "n_features": len(selected), "mean_pr_auc": cv_selected.mean(), "std": cv_selected.std()},
        ]
    )
    comparison.to_csv(reports_dir / "feature_selection_comparison.csv", index=False)

    # PCA
    pca = PCA(n_components=min(10, prepared.shape[1]), random_state=int(config["model"]["random_state"]))
    components = pca.fit_transform(prepared)
    pca_frame = pd.DataFrame(components[:, :2], columns=["PC1", "PC2"])
    pca_frame["churn"] = y.values
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=pca_frame, x="PC1", y="PC2", hue="churn", palette={0: "#0f766e", 1: "#c2410c"}, alpha=0.55, s=16, ax=ax)
    ax.set_title(f"PCA projection · {pca.explained_variance_ratio_[:2].sum():.1%} of variance in two components")
    fig.tight_layout()
    fig.savefig(figures_dir / "15_pca_projection.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, len(pca.explained_variance_ratio_) + 1)],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative": np.cumsum(pca.explained_variance_ratio_),
        }
    ).to_csv(reports_dir / "pca_explained_variance.csv", index=False)

    # t-SNE on a sample for readability and runtime.
    sample_n = min(1800, len(prepared))
    rng = np.random.default_rng(int(config["model"]["random_state"]))
    idx = rng.choice(len(prepared), size=sample_n, replace=False)
    tsne = TSNE(n_components=2, perplexity=30, random_state=int(config["model"]["random_state"]), init="pca", learning_rate="auto")
    embedding = tsne.fit_transform(prepared[idx])
    tsne_frame = pd.DataFrame(embedding, columns=["TSNE1", "TSNE2"])
    tsne_frame["churn"] = y.iloc[idx].values
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=tsne_frame, x="TSNE1", y="TSNE2", hue="churn", palette={0: "#0f766e", 1: "#c2410c"}, alpha=0.55, s=14, ax=ax)
    ax.set_title("t-SNE view of customer behaviour (sample)")
    fig.tight_layout()
    fig.savefig(figures_dir / "16_tsne_projection.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "selected_features": selected,
        "n_selected": len(selected),
        "cv_all_pr_auc": float(cv_all.mean()),
        "cv_selected_pr_auc": float(cv_selected.mean()),
        "pca_two_component_variance": float(pca.explained_variance_ratio_[:2].sum()),
        "tsne_sample": int(sample_n),
    }
    write_json(summary, reports_dir / "feature_selection_summary.json")
    LOGGER.info("Feature selection: %s selected; CV PR-AUC all=%.4f selected=%.4f", len(selected), cv_all.mean(), cv_selected.mean())
    return summary
