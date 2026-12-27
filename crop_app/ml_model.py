"""Production ML training, cross-validation, and explainability artifact builder."""

from __future__ import annotations

import json
import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def _build_candidate_models() -> dict[str, dict]:
    return {
        "Random Forest": {
            "estimator": RandomForestClassifier(n_estimators=220, random_state=42, n_jobs=1),
            "family": "Bagging Ensemble",
            "uses_scaler": False,
            "description": "220 decorrelated decision trees aggregating gini-impurity splits.",
        },
        "Extra Trees": {
            "estimator": ExtraTreesClassifier(n_estimators=220, random_state=42, n_jobs=1),
            "family": "Randomized Ensemble",
            "uses_scaler": False,
            "description": "Extremely randomized split thresholds reducing variance on continuous soil sensors.",
        },
        "LightGBM": {
            "estimator": LGBMClassifier(
                n_estimators=150,
                learning_rate=0.08,
                num_leaves=31,
                random_state=42,
                n_jobs=1,
                verbose=-1,
            ),
            "family": "Gradient Boosting",
            "uses_scaler": False,
            "description": "Leaf-wise histogram gradient boosting optimized for tabular multi-class accuracy.",
        },
        "HistGradientBoosting": {
            "estimator": HistGradientBoostingClassifier(max_iter=150, random_state=42),
            "family": "Gradient Boosting",
            "uses_scaler": False,
            "description": "Native scikit-learn histogram-binned gradient boosted decision trees.",
        },
        "SVM (RBF)": {
            "estimator": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(C=10.0, kernel="rbf", probability=True, random_state=42)),
            ]),
            "family": "Kernel Margin",
            "uses_scaler": True,
            "description": "RBF kernel Support Vector Classifier wrapped with leak-free StandardScaler.",
        },
        "KNN (Weighted)": {
            "estimator": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance")),
            ]),
            "family": "Instance-Based",
            "uses_scaler": True,
            "description": "Distance-weighted 5-nearest neighbors in standardized 7D agro-climatic space.",
        },
        "Logistic Regression": {
            "estimator": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]),
            "family": "Linear Probabilistic",
            "uses_scaler": True,
            "description": "Multinomial regularized linear baseline with feature standardization.",
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=42),
            "family": "Tree Baseline",
            "uses_scaler": False,
            "description": "Single CART decision tree baseline for interpretability comparison.",
        },
    }


def _compute_dataset_profiles(df: pd.DataFrame) -> tuple[dict, dict]:
    """Compute per-crop empirical envelopes and global feature stats from dataset.csv."""
    crop_profiles: dict[str, dict] = {}
    for crop, group in df.groupby("label"):
        features_stats = {}
        for col in FEATURE_COLUMNS:
            series = group[col]
            features_stats[col] = {
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std(ddof=1) or 1e-6), 4),
                "min": round(float(series.min()), 4),
                "p10": round(float(series.quantile(0.10)), 4),
                "p25": round(float(series.quantile(0.25)), 4),
                "median": round(float(series.median()), 4),
                "p75": round(float(series.quantile(0.75)), 4),
                "p90": round(float(series.quantile(0.90)), 4),
                "max": round(float(series.max()), 4),
            }
        crop_profiles[str(crop)] = {
            "count": int(len(group)),
            "features": features_stats,
        }

    global_stats = {}
    for col in FEATURE_COLUMNS:
        series = df[col]
        global_stats[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std(ddof=1)), 4),
            "min": round(float(series.min()), 4),
            "p25": round(float(series.quantile(0.25)), 4),
            "median": round(float(series.median()), 4),
            "p75": round(float(series.quantile(0.75)), 4),
            "max": round(float(series.max()), 4),
        }

    return crop_profiles, global_stats


def train_and_save_all(base_dir: Path | str | None = None) -> dict:
    """Train all candidate pipelines, evaluate CV & holdout metrics, and persist artifacts."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    dataset_path = root / "dataset.csv"
    artifacts_dir = root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    X = df[FEATURE_COLUMNS]
    y = df["label"]
    class_labels = sorted(y.unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = _build_candidate_models()
    trained_models: dict[str, object] = {}
    metrics_table: dict[str, dict] = {}
    simple_results: dict[str, float] = {}

    champion_name = ""
    champion_score = (-1.0, -1.0, -1.0)

    for name, spec in candidates.items():
        est = spec["estimator"]
        t0 = time.perf_counter()
        est.fit(X_train, y_train)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y_pred = est.predict(X_test)
        inf_ms = (time.perf_counter() - t1) * 1000.0

        acc = float(accuracy_score(y_test, y_pred))
        f1_macro = float(f1_score(y_test, y_pred, average="macro"))
        prec_w = float(precision_score(y_test, y_pred, average="weighted"))
        rec_w = float(recall_score(y_test, y_pred, average="weighted"))

        cv_scores = cross_val_score(spec["estimator"], X, y, cv=cv, scoring="accuracy", n_jobs=1)
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        cm = confusion_matrix(y_test, y_pred, labels=class_labels).tolist()
        cls_report = classification_report(
            y_test, y_pred, labels=class_labels, output_dict=True, zero_division=0
        )
        per_class = {
            lbl: {
                "precision": round(float(cls_report[lbl]["precision"]), 4),
                "recall": round(float(cls_report[lbl]["recall"]), 4),
                "f1": round(float(cls_report[lbl]["f1-score"]), 4),
                "support": int(cls_report[lbl]["support"]),
            }
            for lbl in class_labels
        }

        trained_models[name] = est
        simple_results[name] = round(acc, 6)
        metrics_table[name] = {
            "name": name,
            "family": spec["family"],
            "uses_scaler": spec["uses_scaler"],
            "description": spec["description"],
            "accuracy": round(acc, 6),
            "f1_macro": round(f1_macro, 6),
            "precision_weighted": round(prec_w, 6),
            "recall_weighted": round(rec_w, 6),
            "cv_mean": round(cv_mean, 6),
            "cv_std": round(cv_std, 6),
            "cv_scores": [round(float(s), 6) for s in cv_scores],
            "fit_ms": round(fit_ms, 2),
            "inference_batch_ms": round(inf_ms, 2),
            "confusion_matrix": cm,
            "per_class": per_class,
        }

        score_tuple = (round(cv_mean, 6), round(acc, 6), round(f1_macro, 6))
        if score_tuple > champion_score:
            champion_score = score_tuple
            champion_name = name

    champion_model = trained_models[champion_name]

    # Permutation importance on held-out test set for unbiased XAI global rankings
    perm = permutation_importance(
        champion_model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=1
    )
    perm_means = np.maximum(perm.importances_mean, 0.0)
    perm_sum = float(perm_means.sum()) or 1.0
    gini_raw = getattr(champion_model, "feature_importances_", None)
    if gini_raw is None and hasattr(champion_model, "named_steps"):
        gini_raw = getattr(champion_model.named_steps.get("clf"), "feature_importances_", None)

    feature_importances = []
    for idx, col in enumerate(FEATURE_COLUMNS):
        gini_val = float(gini_raw[idx]) if gini_raw is not None else float(perm_means[idx] / perm_sum)
        feature_importances.append({
            "feature": col,
            "permutation_importance": round(float(perm_means[idx] / perm_sum), 4),
            "permutation_raw": round(float(perm_means[idx]), 4),
            "gini_importance": round(gini_val, 4),
        })
    feature_importances.sort(key=lambda item: item["gini_importance"], reverse=True)

    crop_profiles, global_stats = _compute_dataset_profiles(df)

    # Sort metrics table descending by CV mean then accuracy
    sorted_metrics = dict(
        sorted(
            metrics_table.items(),
            key=lambda kv: (kv[1]["cv_mean"], kv[1]["accuracy"]),
            reverse=True,
        )
    )

    bundle = {
        "version": "2.0.0",
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "num_classes": len(class_labels),
        "class_labels": class_labels,
        "feature_columns": FEATURE_COLUMNS,
        "champion_name": champion_name,
        "models": trained_models,
        "metrics": sorted_metrics,
        "feature_importances": feature_importances,
        "crop_profiles": crop_profiles,
        "global_stats": global_stats,
    }

    with open(artifacts_dir / "ml_bundle.pkl", "wb") as fh:
        pickle.dump(bundle, fh)

    # Backward-compatible root artifacts
    with open(root / "model.pkl", "wb") as fh:
        pickle.dump(champion_model, fh)

    with open(root / "results.pkl", "wb") as fh:
        pickle.dump({k: v["accuracy"] for k, v in sorted_metrics.items()}, fh)

    metadata_summary = {
        "version": bundle["version"],
        "trained_at": bundle["trained_at"],
        "dataset_rows": bundle["dataset_rows"],
        "train_rows": bundle["train_rows"],
        "test_rows": bundle["test_rows"],
        "num_classes": bundle["num_classes"],
        "champion_name": champion_name,
        "metrics": {
            k: {mk: mv for mk, mv in v.items() if mk not in ("confusion_matrix", "per_class")}
            for k, v in sorted_metrics.items()
        },
        "feature_importances": feature_importances,
    }
    with open(artifacts_dir / "ml_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata_summary, fh, indent=2)

    return bundle


if __name__ == "__main__":
    summary = train_and_save_all()
    print(f"Training complete! Champion: {summary['champion_name']}")
    for m_name, m_info in summary["metrics"].items():
        print(
            f"  {m_name:22s} | Acc={m_info['accuracy']:.4f} | "
            f"CV={m_info['cv_mean']:.4f}+-{m_info['cv_std']:.4f} | F1={m_info['f1_macro']:.4f}"
        )
