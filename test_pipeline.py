"""Fast checks for the W3D5 tuning project."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src.tune_models import build_searches, evaluate


def test_searches_include_grid_and_random_search():
    searches = build_searches(StratifiedKFold(n_splits=3))
    assert len(searches) == 3
    assert any(search.__class__.__name__ == "GridSearchCV" for _, search in searches)
    assert any(search.__class__.__name__ == "RandomizedSearchCV" for _, search in searches)


def test_preprocessing_is_inside_pipeline():
    searches = build_searches(StratifiedKFold(n_splits=3))
    svm = searches[0][1].estimator
    knn = searches[1][1].estimator
    assert isinstance(svm, Pipeline) and "scaler" in svm.named_steps
    assert isinstance(knn, Pipeline) and "scaler" in knn.named_steps


def test_evaluation_returns_expected_metrics():
    data = load_breast_cancer()
    x, y = data.data[:100], data.target[:100]
    model = Pipeline([("scaler", StandardScaler()), ("model", SVC(probability=True, random_state=42))])
    model.fit(x, y)
    metrics = evaluate(model, x, y)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0 <= value <= 1 for value in metrics.values())


def test_dataset_has_two_classes():
    data = load_breast_cancer()
    assert len(np.unique(data.target)) == 2
