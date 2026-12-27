"""Compare GridSearchCV and RandomizedSearchCV for SVM, KNN and Random Forest."""
from __future__ import annotations

import os
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, OUTPUT_DIR, MODEL_DIR = ROOT / "data", ROOT / "outputs", ROOT / "models"
RANDOM_STATE = 42


def build_searches(cv):
    """Return model/search pairs. Scaling stays inside pipelines to avoid CV leakage."""
    svm_pipe = Pipeline([("scaler", StandardScaler()), ("model", SVC(probability=True, random_state=RANDOM_STATE))])
    knn_pipe = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())])
    rf_pipe = Pipeline([("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))])

    # Grid search evaluates every specified combination.
    searches = [
        ("SVM / GridSearchCV", GridSearchCV(
            svm_pipe,
            {"model__kernel": ["rbf", "linear"],
             "model__C": [0.1, 1, 10],
             "model__gamma": ["scale", "auto"]},
            scoring="f1", cv=cv, n_jobs=-1, refit=True)),
        ("KNN / GridSearchCV", GridSearchCV(
            knn_pipe,
            {"model__n_neighbors": [3, 5, 7, 9, 11],
             "model__weights": ["uniform", "distance"],
             "model__p": [1, 2]},
            scoring="f1", cv=cv, n_jobs=-1, refit=True)),
        # Randomized search samples a fixed number of combinations from distributions/lists.
        ("Random Forest / RandomizedSearchCV", RandomizedSearchCV(
            rf_pipe,
            {"model__n_estimators": [100, 200, 300, 400],
             "model__max_depth": [None, 5, 10, 15, 20],
             "model__min_samples_split": [2, 4, 6, 8],
             "model__min_samples_leaf": [1, 2, 3],
             "model__max_features": ["sqrt", "log2"]},
            n_iter=18, scoring="f1", cv=cv, random_state=RANDOM_STATE,
            n_jobs=-1, refit=True)),
    ]
    return searches


def evaluate(estimator, x_test, y_test):
    """Compute held-out metrics; class 1 is malignant in this dataset."""
    predictions = estimator.predict(x_test)
    probabilities = estimator.predict_proba(x_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def run_experiment():
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    dataset = load_breast_cancer(as_frame=True)
    x, y = dataset.data, dataset.target
    # Store a copy of the source dataset for reproducibility and inspection.
    frame = x.copy()
    frame["target"] = y
    frame.to_csv(DATA_DIR / "breast_cancer.csv", index=False)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], []
    mlflow_enabled = os.getenv("ENABLE_MLFLOW", "0").lower() in {"1", "true", "yes"}
    mlflow = None
    if mlflow_enabled:
        try:
            import mlflow as mlflow_module
            mlflow = mlflow_module
            mlflow.set_experiment("W3D5-Hyperparameter-Tuning")
        except ImportError:
            warnings.warn("MLflow is not installed; continuing without tracking.")
            mlflow = None

    for name, search in build_searches(cv):
        print(f"\nTuning {name} ...")
        if mlflow:
            with mlflow.start_run(run_name=name):
                search.fit(x_train, y_train)
                metrics = evaluate(search.best_estimator_, x_test, y_test)
                mlflow.log_param("search_method", "GridSearchCV" if isinstance(search, GridSearchCV) else "RandomizedSearchCV")
                mlflow.log_params({k: str(v) for k, v in search.best_params_.items()})
                mlflow.log_metric("best_cv_f1", float(search.best_score_))
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        else:
            search.fit(x_train, y_train)
            metrics = evaluate(search.best_estimator_, x_test, y_test)

        row = {"model": name, "best_cv_f1": search.best_score_,
               "best_params": str(search.best_params_), **metrics}
        rows.append(row)
        fitted.append((name, search.best_estimator_, float(search.best_score_)))
        print(f"Best CV F1: {search.best_score_:.4f}")
        print(f"Best parameters: {search.best_params_}")
        print("Test metrics:", {k: round(v, 4) for k, v in metrics.items()})

    results = pd.DataFrame(rows).sort_values("best_cv_f1", ascending=False)
    results.to_csv(OUTPUT_DIR / "tuning_results.csv", index=False)
    results[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_csv(
        OUTPUT_DIR / "test_metrics.csv", index=False
    )

    # Choose using CV score only; test metrics are for final unbiased reporting.
    best_name, best_estimator, best_cv_f1 = max(fitted, key=lambda item: item[2])
    joblib.dump(best_estimator, MODEL_DIR / "best_model.joblib")

    chart = results.sort_values("best_cv_f1")
    plt.figure(figsize=(9, 5))
    plt.barh(chart["model"], chart["best_cv_f1"])
    plt.xlabel("Best cross-validation F1")
    plt.title("Hyperparameter tuning comparison")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close()

    print(f"\nSelected model by CV F1: {best_name} ({best_cv_f1:.4f})")
    print(f"Saved results to: {OUTPUT_DIR}")
    return results


if __name__ == "__main__":
    run_experiment()
