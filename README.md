# W3D5 — Hyperparameter Tuning: GridSearchCV & RandomizedSearchCV

A reproducible Scikit-learn practical comparing **SVM**, **K-Nearest Neighbours (KNN)** and **Random Forest** using systematic hyperparameter tuning.

## Learning outcomes
- Understand parameters vs. hyperparameters.
- Build leakage-safe preprocessing/model pipelines.
- Tune with `GridSearchCV` and `RandomizedSearchCV`.
- Compare algorithms using stratified cross-validation and a held-out test set.
- Select a model using a metric appropriate to the problem.
- Save results, the best estimator, plots and an optional MLflow experiment.

## Dataset and task
The project uses Scikit-learn's Breast Cancer Wisconsin Diagnostic dataset (binary classification). It is loaded from Scikit-learn, so no external download is needed. The target labels are malignant and benign.

## Project structure
```text
W3D5_Hyperparameter_Tuning/
├── data/                 # generated dataset CSV
├── models/               # saved best model
├── outputs/              # metrics, tuning tables and chart
├── src/
│   ├── __init__.py
│   └── tune_models.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```powershell
python -m src.tune_models
```
Optional MLflow tracking:
```powershell
$env:ENABLE_MLFLOW="1"
python -m src.tune_models
mlflow ui
```
Open the MLflow UI URL printed by the command (normally `http://127.0.0.1:5000`).

## Test
```powershell
python -m pytest -q
```

## Methodology
1. Create a stratified train/test split. The test set is not used for tuning.
2. Put `StandardScaler` and the estimator in a single `Pipeline`, preventing preprocessing leakage during CV.
3. Tune SVM and KNN with exhaustive `GridSearchCV`.
4. Tune Random Forest with `RandomizedSearchCV` and a fixed random seed.
5. Use 5-fold `StratifiedKFold` and optimize **F1**. F1 balances precision and recall; also report accuracy, precision, recall, F1 and ROC-AUC on the untouched test set.
6. Select the final model by cross-validation F1, then report its held-out performance.

The parameter ranges are intentionally small enough to run on a laptop. Increase them for a more extensive experiment.

## Expected outputs
The run creates:
- `data/breast_cancer.csv`
- `outputs/tuning_results.csv`
- `outputs/test_metrics.csv`
- `outputs/model_comparison.png`
- `models/best_model.joblib`

Exact scores can vary slightly with library versions. The script prints the best parameters and test metrics.

## Git tasks
Use your assigned branch name. Example:
```bash
git checkout -b feat/aiml-W3-sinchana
git add .
git commit -m "feat: add grid and randomized hyperparameter tuning"
git add README.md outputs
git commit -m "docs: document tuning workflow and experiment results"
git push -u origin feat/aiml-W3-sinchana
```
If the branch already exists locally, use `git switch feat/aiml-W3-sinchana` instead of creating it again. Replace `sinchana` if your assigned branch suffix is different.

## Approved stack note
This is a classical supervised-learning practical. Scikit-learn performs model training and tuning; **MLflow** is included as optional experiment tracking to support the approved MLOps workflow. CrewAI, LangGraph and Ragas are agent/RAG evaluation tools and are not necessary for this tabular classification experiment.
