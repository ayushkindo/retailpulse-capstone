"""Model training, evaluation, explainability, and MLflow tracking."""

from __future__ import annotations

import inspect
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from retailpulse.config import PROJECT_ROOT
from retailpulse.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TEXT_FEATURE,
    feature_columns,
)
from retailpulse.utils import safe_divide, utc_now_iso, write_json

LOGGER = logging.getLogger(__name__)

COLORS = {
    "dummy": "#94a3b8",
    "logistic": "#2563eb",
    "logistic_smote": "#1d4ed8",
    "random_forest": "#0f766e",
    "random_forest_smote": "#0e7490",
    "hist_gradient_boosting": "#b45309",
    "hist_gradient_boosting_smote": "#c2410c",
}
MODEL_LABELS = {
    "dummy": "Dummy baseline",
    "logistic": "Logistic regression",
    "logistic_smote": "Logistic + SMOTE",
    "random_forest": "Random forest",
    "random_forest_smote": "Random forest + SMOTE",
    "hist_gradient_boosting": "HistGradientBoosting",
    "hist_gradient_boosting_smote": "HistGradientBoosting + SMOTE",
}


class ChurnPyfuncWrapper(mlflow.pyfunc.PythonModel):
    """MLflow pyfunc wrapper that exposes churn probability from a joblib pipeline."""

    def load_context(self, context) -> None:  # noqa: ANN001 - MLflow API
        self.pipeline = joblib.load(context.artifacts["pipeline"])

    def predict(
        self,
        context: Any,  # noqa: ANN401 - MLflow API
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.Series:
        probabilities = self.pipeline.predict_proba(model_input)[:, 1]
        return pd.Series(probabilities, name="churn_probability")


def build_preprocessor(config: dict[str, Any]) -> ColumnTransformer:
    seed = int(config["model"]["random_state"])
    max_features = int(config["features"]["top_product_terms"])
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    text = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    min_df=1,
                    stop_words="english",
                ),
            ),
            ("svd", TruncatedSVD(n_components=12, random_state=seed)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("text", text, TEXT_FEATURE),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _smote_k(y_train: pd.Series) -> int:
    counts = y_train.value_counts()
    if len(counts) < 2:
        return 0
    return max(1, min(5, int(counts.min()) - 1))


def build_pipeline(
    model: Any,
    config: dict[str, Any],
    *,
    use_smote: bool,
    y_train: pd.Series,
) -> ImbPipeline:
    steps: list[tuple[str, Any]] = [("preprocess", build_preprocessor(config))]
    k = _smote_k(y_train) if use_smote else 0
    if use_smote and k >= 1:
        steps.append(("smote", SMOTE(random_state=int(config["model"]["random_state"]), k_neighbors=k)))
    steps.append(("model", model))
    return ImbPipeline(steps=steps)


def _model_specs(config: dict[str, Any]) -> dict[str, tuple[Any, bool]]:
    seed = int(config["model"]["random_state"])
    hgb_kwargs = {
        "max_iter": 300,
        "learning_rate": 0.06,
        "max_leaf_nodes": 31,
        "l2_regularization": 0.1,
        "random_state": seed,
    }
    if "class_weight" in inspect.signature(HistGradientBoostingClassifier).parameters:
        hgb_kwargs["class_weight"] = "balanced"
    return {
        "dummy": (DummyClassifier(strategy="prior"), False),
        "logistic": (
            LogisticRegression(max_iter=3000, class_weight="balanced", solver="liblinear", random_state=seed),
            False,
        ),
        "logistic_smote": (
            LogisticRegression(max_iter=3000, solver="liblinear", random_state=seed),
            True,
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
            False,
        ),
        "random_forest_smote": (
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=seed),
            True,
        ),
        "hist_gradient_boosting": (HistGradientBoostingClassifier(**hgb_kwargs), False),
        "hist_gradient_boosting_smote": (
            HistGradientBoostingClassifier(
                **{k: v for k, v in hgb_kwargs.items() if k != "class_weight"}
            ),
            True,
        ),
    }


def _search_space(name: str) -> dict[str, list[Any]]:
    if name.startswith("logistic"):
        return {"model__C": [0.05, 0.1, 0.5, 1.0, 3.0, 10.0]}
    if name.startswith("random_forest"):
        return {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 12, 24],
            "model__min_samples_leaf": [1, 3, 6],
            "model__max_features": ["sqrt", 0.6],
        }
    if name.startswith("hist_gradient"):
        return {
            "model__max_iter": [200, 350],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__l2_regularization": [0.0, 0.1, 0.5],
        }
    return {}


def choose_threshold(y_true: pd.Series, y_prob: np.ndarray, recall_target: float) -> dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision = precision[:-1]
    recall = recall[:-1]
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = int(np.argmax(f1)) if len(f1) else 0
    best_f1_threshold = float(thresholds[best_idx]) if len(thresholds) else 0.5
    valid = np.where(recall >= recall_target)[0]
    recall_threshold = float(thresholds[valid[-1]]) if len(valid) else best_f1_threshold
    return {
        "f1_threshold": round(best_f1_threshold, 4),
        "recall_target_threshold": round(recall_threshold, 4),
        "best_f1": round(float(f1[best_idx]), 4) if len(f1) else 0.0,
    }


def _threshold_table(y_true: pd.Series, y_prob: np.ndarray) -> pd.DataFrame:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision = precision[:-1]
    recall = recall[:-1]
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    )


def _lift_table(y_true: pd.Series, y_prob: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"y": np.asarray(y_true), "prob": y_prob}).sort_values("prob", ascending=False)
    base_rate = frame["y"].mean()
    rows = []
    for pct in [0.05, 0.10, 0.20, 0.30, 0.50]:
        n = max(1, int(len(frame) * pct))
        top = frame.head(n)
        capture = safe_divide(top["y"].sum(), frame["y"].sum())
        rows.append(
            {
                "top_pct": pct,
                "customers": n,
                "churners_captured": int(top["y"].sum()),
                "capture_rate": round(capture, 4),
                "churn_rate_in_bucket": round(float(top["y"].mean()), 4),
                "lift": round(safe_divide(top["y"].mean(), base_rate), 4),
            }
        )
    return pd.DataFrame(rows)


def _metrics_at_threshold(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def evaluate_model(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: dict[str, Any],
    output_dir: Path,
    run_name: str,
) -> tuple[dict[str, Any], dict[str, Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_true = pd.Series(y_test).reset_index(drop=True)
    y_prob = pd.Series(y_prob).reset_index(drop=True)

    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    thresholds = choose_threshold(y_true, y_prob, float(config["model"]["recall_target"]))
    default = _metrics_at_threshold(y_true, y_prob, 0.5)
    f1_metrics = _metrics_at_threshold(y_true, y_prob, thresholds["f1_threshold"])
    recall_metrics = _metrics_at_threshold(y_true, y_prob, thresholds["recall_target_threshold"])
    lift = _lift_table(y_true, y_prob)
    threshold_df = _threshold_table(y_true, y_prob)

    paths: dict[str, Path] = {}
    threshold_path = output_dir / f"{run_name}_thresholds.csv"
    threshold_df.to_csv(threshold_path, index=False)
    lift_path = output_dir / f"{run_name}_lift.csv"
    lift.to_csv(lift_path, index=False)
    paths["thresholds"] = threshold_path
    paths["lift"] = lift_path

    # Confusion matrix at the F1 threshold.
    cm = np.array([[f1_metrics["tn"], f1_metrics["fp"]], [f1_metrics["fn"], f1_metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(f"Confusion matrix · {MODEL_LABELS.get(run_name, run_name)}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticklabels(["Retained", "Churn"])
    ax.set_yticklabels(["Retained", "Churn"], rotation=0)
    fig.tight_layout()
    cm_path = output_dir / f"{run_name}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    paths["confusion_matrix"] = cm_path

    # Calibration curve.
    try:
        fraction_positive, mean_predicted = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Perfectly calibrated")
        ax.plot(mean_predicted, fraction_positive, marker="o", color=COLORS.get(run_name, "#0f766e"), label="Model")
        ax.set_title("Calibration curve")
        ax.set_xlabel("Mean predicted churn probability")
        ax.set_ylabel("Observed churn rate")
        ax.legend(frameon=False)
        fig.tight_layout()
        cal_path = output_dir / f"{run_name}_calibration.png"
        fig.savefig(cal_path, dpi=170, bbox_inches="tight")
        plt.close(fig)
        paths["calibration"] = cal_path
    except Exception as exc:  # noqa: BLE001 - optional chart
        LOGGER.debug("Calibration plot skipped: %s", exc)

    report = classification_report(y_true, y_prob >= 0.5, output_dict=True, zero_division=0)
    metrics = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "default_threshold": default,
        "f1_threshold": f1_metrics,
        "recall_target_threshold": recall_metrics,
        "chosen_threshold": f1_metrics["threshold"],
        "lift_at_10pct": float(lift.loc[lift["top_pct"] == 0.10, "lift"].iloc[0]) if not lift.empty else None,
        "capture_at_10pct": float(lift.loc[lift["top_pct"] == 0.10, "capture_rate"].iloc[0]) if not lift.empty else None,
        "lift_at_20pct": float(lift.loc[lift["top_pct"] == 0.20, "lift"].iloc[0]) if not lift.empty else None,
        "capture_at_20pct": float(lift.loc[lift["top_pct"] == 0.20, "capture_rate"].iloc[0]) if not lift.empty else None,
        "classification_report": report,
        "threshold_search": thresholds,
    }
    return metrics, paths


def _feature_names(pipeline: Any) -> list[str]:
    try:
        return [str(name) for name in pipeline.named_steps["preprocess"].get_feature_names_out()]
    except Exception:  # noqa: BLE001 - optional names
        return []


def plot_feature_importance(
    pipeline: Any,
    output_path: Path,
    run_name: str,
    top_n: int = 25,
) -> Path | None:
    model = pipeline.named_steps["model"]
    names = _feature_names(pipeline)
    values: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_).ravel())
    if values is None or len(names) != len(values):
        return None
    importance = pd.DataFrame({"feature": names, "importance": values}).sort_values("importance", ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(9, max(4.0, len(importance) * 0.28)))
    sns.barplot(data=importance.sort_values("importance"), x="importance", y="feature", color=COLORS.get(run_name, "#0f766e"), ax=ax)
    ax.set_title(f"Top drivers · {MODEL_LABELS.get(run_name, run_name)}")
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_roc_pr(
    evaluations: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for evaluation in evaluations:
        name = evaluation["run_name"]
        y_true = evaluation["y_test"]
        y_prob = evaluation["y_prob"]
        color = COLORS.get(name, "#334155")
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        axes[0].plot(fpr, tpr, label=f"{MODEL_LABELS.get(name, name)} (AUC {roc_auc_score(y_true, y_prob):.3f})", color=color, linewidth=1.8)
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        axes[1].plot(recall, precision, label=f"{MODEL_LABELS.get(name, name)} (AP {average_precision_score(y_true, y_prob):.3f})", color=color, linewidth=1.8)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1)
    axes[0].set_title("ROC curves")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[1].set_title("Precision–recall curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, loc="best")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_permutation_importance(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: Path,
    config: dict[str, Any],
) -> Path | None:
    try:
        sample = X_test.sample(n=min(1200, len(X_test)), random_state=int(config["model"]["random_state"]))
        result = permutation_importance(
            pipeline,
            sample,
            y_test.loc[sample.index],
            scoring="roc_auc",
            n_repeats=3,
            random_state=int(config["model"]["random_state"]),
            n_jobs=-1,
        )
        frame = pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance": result.importances_mean,
                "std": result.importances_std,
            }
        ).sort_values("importance", ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.barplot(data=frame.sort_values("importance"), x="importance", y="feature", color="#0f766e", ax=ax)
        ax.set_title("Permutation importance on the out-of-time test set")
        ax.set_xlabel("Drop in ROC-AUC when shuffled")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(output_path, dpi=170, bbox_inches="tight")
        plt.close(fig)
        return output_path
    except Exception as exc:  # noqa: BLE001 - optional evidence
        LOGGER.warning("Permutation importance skipped: %s", exc)
        return None


def plot_shap_summary(
    pipeline: Any,
    X_test: pd.DataFrame,
    output_path: Path,
    config: dict[str, Any],
) -> Path | None:
    try:
        import shap

        sample = X_test.sample(n=min(300, len(X_test)), random_state=int(config["model"]["random_state"]))
        preprocessor = pipeline.named_steps["preprocess"]
        transformed = preprocessor.transform(sample)
        names = _feature_names(pipeline)
        model = pipeline.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(transformed)
        else:
            explainer = shap.LinearExplainer(model, transformed)
            values = explainer.shap_values(transformed)
        if isinstance(values, list):
            values = values[1] if len(values) > 1 else values[0]
        shap.summary_plot(values, transformed, feature_names=names, show=False, max_display=18)
        fig = plt.gcf()
        fig.set_size_inches(10, 6.5)
        fig.tight_layout()
        fig.savefig(output_path, dpi=170, bbox_inches="tight")
        plt.close(fig)
        return output_path
    except Exception as exc:  # noqa: BLE001 - optional evidence
        LOGGER.warning("SHAP summary skipped: %s", exc)
        return None


def _flatten_params(params: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            flat[key] = value
        else:
            flat[key] = str(value)
    return flat


def _log_mlflow_run(
    run_name: str,
    pipeline: Any,
    metrics: dict[str, Any],
    artifact_paths: list[Path],
    X_train: pd.DataFrame,
    config: dict[str, Any],
) -> str | None:
    try:
        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment_name"])
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "model": run_name,
                    "snapshot_train": config["model"]["train_snapshot"],
                    "snapshot_test": config["model"]["test_snapshot"],
                    "imbalance": "smote" if "smote" in run_name else "class_weight_or_baseline",
                    "seed": config["model"]["random_state"],
                }
            )
            mlflow.log_metrics(
                {
                    "roc_auc": float(metrics["roc_auc"]),
                    "pr_auc": float(metrics["pr_auc"]),
                    "brier_score": float(metrics["brier_score"]),
                    "precision": float(metrics["f1_threshold"]["precision"]),
                    "recall": float(metrics["f1_threshold"]["recall"]),
                    "f1": float(metrics["f1_threshold"]["f1"]),
                    "lift_at_10pct": float(metrics["lift_at_10pct"] or 0),
                    "capture_at_10pct": float(metrics["capture_at_10pct"] or 0),
                }
            )
            for path in artifact_paths:
                if path and Path(path).exists():
                    mlflow.log_artifact(str(path))
            mlflow.log_dict({"feature_columns": feature_columns()}, "feature_contract.json")
            with tempfile.TemporaryDirectory() as tmp:
                pipeline_path = Path(tmp) / "pipeline.joblib"
                joblib.dump(pipeline, pipeline_path)
                mlflow.log_artifact(str(pipeline_path), artifact_path="pipeline")
                model_logged = False
                try:
                    # MLflow's pandas StringDtype enforcement rejects valid text
                    # columns on Windows; the joblib pipeline remains the source of
                    # truth and the model card documents the input contract.
                    mlflow.pyfunc.log_model(
                        artifact_path="model",
                        python_model=ChurnPyfuncWrapper(),
                        artifacts={"pipeline": str(pipeline_path)},
                    )
                    model_logged = True
                except Exception as exc:  # noqa: BLE001 - tracking should not block training
                    LOGGER.warning("MLflow pyfunc model logging skipped for %s: %s", run_name, exc)
                mlflow.set_tag("model_logged", str(model_logged))
            return run.info.run_id
    except Exception as exc:  # noqa: BLE001 - MLflow should not block the pipeline
        LOGGER.warning("MLflow logging skipped for %s: %s", run_name, exc)
        return None


def _model_card(
    best_name: str,
    metrics: dict[str, Any],
    config: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    return f"""# RetailPulse Churn Model Card

## Model
- **Selected model:** {MODEL_LABELS.get(best_name, best_name)}
- **Task:** Predict whether a customer will make no purchase in the 6-month label window.
- **Training snapshot:** {config['model']['train_snapshot']}
- **Out-of-time test snapshot:** {config['model']['test_snapshot']}
- **Target:** `churn` (1 = no purchase in the future label window)

## Performance (out-of-time test)
| Metric | Value |
|---|---:|
| ROC-AUC | {metrics['roc_auc']:.4f} |
| PR-AUC (average precision) | {metrics['pr_auc']:.4f} |
| Precision @ F1 threshold | {metrics['f1_threshold']['precision']:.4f} |
| Recall @ F1 threshold | {metrics['f1_threshold']['recall']:.4f} |
| F1 @ F1 threshold | {metrics['f1_threshold']['f1']:.4f} |
| Lift @ top 10% | {metrics['lift_at_10pct']:.2f}× |
| Churner capture @ top 10% | {metrics['capture_at_10pct']:.1%} |

## Intended use
Prioritise retention outreach and analytics investigation. The score is a decision-support signal, not a causal claim.

## Not intended for
- Denying service, credit, or support.
- Making decisions about individuals without human review.
- Assuming the model will transfer unchanged to another retailer or time period.

## Data and features
Features come only from the 12-month observation window before the snapshot. The label comes from the
following 6-month window. `future_orders` and `future_revenue` are evaluation-only and are never model inputs.

## Limitations
- The dataset is UK-centric and contains anonymous transactions with missing Customer IDs.
- Churn is defined by a fixed time window; a different window changes the base rate.
- Campaign uplift is a scenario, not a causal estimate.
- The model should be monitored for drift before production use.

## Reproducibility
- Seed: {config['model']['random_state']}
- Train rows: {metadata.get('train_rows', 'n/a')}
- Test rows: {metadata.get('test_rows', 'n/a')}
- MLflow experiment: `{config['mlflow']['experiment_name']}`
"""


def train_and_track(
    train: pd.DataFrame,
    test: pd.DataFrame,
    config: dict[str, Any],
    reports_dir: str | Path,
    models_dir: str | Path,
    *,
    enable_mlflow: bool = True,
) -> dict[str, Any]:
    reports_dir = Path(reports_dir)
    models_dir = Path(models_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = feature_columns()
    all_features = feature_cols["numeric"] + feature_cols["categorical"] + feature_cols["text"]
    X_train = train[all_features].copy()
    y_train = train["churn"].astype(int)
    X_test = test[all_features].copy()
    y_test = test["churn"].astype(int)

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Both train and test must contain churn and retained customers")

    specs = _model_specs(config)
    evaluations: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}

    for name, (model, use_smote) in specs.items():
        LOGGER.info("Training %s (smote=%s)", name, use_smote)
        try:
            pipeline = build_pipeline(model, config, use_smote=use_smote, y_train=y_train)
            space = _search_space(name)
            best_params: dict[str, Any] = {}
            if space and name != "dummy":
                search = RandomizedSearchCV(
                    pipeline,
                    param_distributions=space,
                    n_iter=min(int(config["model"]["n_iter_search"]), _space_size(space)),
                    scoring="average_precision",
                    cv=StratifiedKFold(
                        n_splits=min(int(config["model"]["cv_folds"]), max(2, int(y_train.value_counts().min()))),
                        shuffle=True,
                        random_state=int(config["model"]["random_state"]),
                    ),
                    n_jobs=-1,
                    random_state=int(config["model"]["random_state"]),
                    refit=True,
                    verbose=0,
                )
                search.fit(X_train, y_train)
                pipeline = search.best_estimator_
                best_params = search.best_params_
            else:
                pipeline.fit(X_train, y_train)

            metrics, paths = evaluate_model(pipeline, X_test, y_test, config, figures_dir, name)
            importance_path = plot_feature_importance(pipeline, figures_dir / f"{name}_feature_importance.png", name)
            if importance_path:
                paths["feature_importance"] = importance_path

            artifact_paths = list(paths.values())
            run_id = (
                _log_mlflow_run(name, pipeline, metrics, artifact_paths, X_train, config)
                if enable_mlflow
                else None
            )
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            evaluations.append({"run_name": name, "y_test": y_test, "y_prob": y_prob})
            fitted[name] = pipeline
            comparison_rows.append(
                {
                    "model": name,
                    "label": MODEL_LABELS.get(name, name),
                    "use_smote": use_smote,
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                    "precision": metrics["f1_threshold"]["precision"],
                    "recall": metrics["f1_threshold"]["recall"],
                    "f1": metrics["f1_threshold"]["f1"],
                    "lift_at_10pct": metrics["lift_at_10pct"],
                    "capture_at_10pct": metrics["capture_at_10pct"],
                    "threshold": metrics["chosen_threshold"],
                    "best_params": json.dumps(best_params, default=str),
                    "mlflow_run_id": run_id,
                }
            )
        except Exception as exc:  # noqa: BLE001 - keep other models running
            LOGGER.exception("Model %s failed: %s", name, exc)
            comparison_rows.append({"model": name, "label": MODEL_LABELS.get(name, name), "error": str(exc)})

    comparison = pd.DataFrame(comparison_rows).sort_values("pr_auc", ascending=False, na_position="last")
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)

    valid = [row for row in comparison_rows if "pr_auc" in row and pd.notna(row.get("pr_auc"))]
    if not valid:
        raise RuntimeError("No model trained successfully")
    best_row = max(valid, key=lambda row: (row["pr_auc"], row["roc_auc"]))
    best_name = best_row["model"]
    best_pipeline = fitted[best_name]
    best_metrics = next(e for e in evaluations if e["run_name"] == best_name)
    # Recompute detailed metrics for the best model.
    best_metrics, best_paths = evaluate_model(best_pipeline, X_test, y_test, config, figures_dir, best_name)

    roc_pr_path = plot_roc_pr(evaluations, figures_dir / "12_roc_pr_curves.png")
    permutation_path = plot_permutation_importance(best_pipeline, X_test, y_test, figures_dir / "13_permutation_importance.png", config)
    shap_path = plot_shap_summary(best_pipeline, X_test, figures_dir / "14_shap_summary.png", config)

    model_path = models_dir / "churn_pipeline.joblib"
    joblib.dump(best_pipeline, model_path)
    metadata = {
        "trained_at": utc_now_iso(),
        "best_model": best_name,
        "best_label": MODEL_LABELS.get(best_name, best_name),
        "train_snapshot": config["model"]["train_snapshot"],
        "test_snapshot": config["model"]["test_snapshot"],
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_churn_rate": float(y_train.mean()),
        "test_churn_rate": float(y_test.mean()),
        "feature_columns": feature_columns(),
        "metrics": best_metrics,
        "model_path": str(model_path),
        "mlflow_run_id": best_row.get("mlflow_run_id"),
    }
    write_json(metadata, models_dir / "model_metadata.json")
    (models_dir / "model_card.md").write_text(_model_card(best_name, best_metrics, config, metadata), encoding="utf-8")
    write_json(best_metrics, reports_dir / "metrics.json")

    # Register the best run's pyfunc model if tracking succeeded.
    if enable_mlflow and best_row.get("mlflow_run_id"):
        try:
            mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
            mlflow.register_model(
                f"runs:/{best_row['mlflow_run_id']}/model",
                config["mlflow"]["registry_model_name"],
            )
            LOGGER.info("Registered best model in MLflow registry")
        except Exception as exc:  # noqa: BLE001 - optional registry step
            LOGGER.warning("MLflow model registry skipped: %s", exc)

    result = {
        "best_model": best_name,
        "best_label": MODEL_LABELS.get(best_name, best_name),
        "metrics": best_metrics,
        "comparison": comparison,
        "model_path": model_path,
        "roc_pr_path": roc_pr_path,
        "permutation_path": permutation_path,
        "shap_path": shap_path,
        "metadata": metadata,
    }
    LOGGER.info("Best model: %s (PR-AUC %.4f)", best_name, best_metrics["pr_auc"])
    return result


def _space_size(space: dict[str, list[Any]]) -> int:
    size = 1
    for values in space.values():
        size *= len(values)
    return max(1, size)


def load_model(path: str | Path = "models/churn_pipeline.joblib") -> Any:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return joblib.load(path)


def predict_frame(model: Any, frame: pd.DataFrame) -> pd.DataFrame:
    feature_cols = feature_columns()
    columns = feature_cols["numeric"] + feature_cols["categorical"] + feature_cols["text"]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    probabilities = model.predict_proba(frame[columns])[:, 1]
    result = frame.copy()
    result["churn_probability"] = probabilities
    result["risk_band"] = pd.cut(
        result["churn_probability"],
        bins=[-0.001, 0.35, 0.60, 1.0],
        labels=["Low", "Medium", "High"],
    ).astype("string")
    return result
