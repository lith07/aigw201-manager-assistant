"""Churn classification: will a customer buy nothing in the next 90 days?

Three model families are compared, each tuned with GridSearchCV:
  * Logistic Regression - simple, linear, easy to explain (baseline)
  * Random Forest       - many decision trees, captures non-linear patterns
  * XGBoost             - gradient-boosted trees, usually strongest on tabular data

Cross-validation uses GroupKFold on customer_id: the same customer appears in several monthly
snapshots, so all of a customer's rows stay in the same fold (no leakage between folds).
The final comparison uses a later, unseen cutoff (see transform.temporal_split).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.pipeline.features import CHURN_FEATURES
from src.pipeline.transform import make_churn_preprocessor

RANDOM_STATE = 42
TARGET = "churned"

PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "Random Forest": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [6, 10, 16],
        "model__min_samples_leaf": [5, 20],
    },
    "XGBoost": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [3, 5],
        "model__learning_rate": [0.05, 0.1],
        "model__subsample": [0.8, 1.0],
    },
}


def make_classifier(name: str):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight="balanced")
    if name == "Random Forest":
        return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1)
    if name == "XGBoost":
        return XGBClassifier(
            eval_metric="logloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=1
        )
    raise KeyError(name)


def make_pipeline(name: str) -> Pipeline:
    """Preprocessing (log + scale) and classifier in one object, saved together."""
    return Pipeline([("prep", make_churn_preprocessor()), ("model", make_classifier(name))])


def split_xy(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return data[CHURN_FEATURES], data[TARGET].astype(int)


def tune_models(
    train: pd.DataFrame,
    param_grids: dict[str, dict] | None = None,
    cv_folds: int = 5,
    n_jobs: int = -1,
) -> dict[str, GridSearchCV]:
    """Grid-search every model family; the best settings are chosen by cross-validated ROC-AUC."""
    X, y = split_xy(train)
    groups = train["customer_id"].astype("int64").to_numpy()
    searches = {}
    for name, grid in (param_grids or PARAM_GRIDS).items():
        search = GridSearchCV(
            make_pipeline(name),
            grid,
            scoring={"roc_auc": "roc_auc", "f1": "f1"},
            refit="roc_auc",
            cv=GroupKFold(n_splits=cv_folds),
            n_jobs=n_jobs,
        )
        searches[name] = search.fit(X, y, groups=groups)
    return searches


def evaluate(model: Pipeline, test: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Test-set metrics at the given probability threshold."""
    X, y = split_xy(test)
    probability = model.predict_proba(X)[:, 1]
    predicted = (probability >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, probability),
        "confusion_matrix": confusion_matrix(y, predicted).tolist(),
    }


def compare_models(searches: dict[str, GridSearchCV], test: pd.DataFrame) -> pd.DataFrame:
    """One row per model: best parameters, cross-validation score and test metrics."""
    rows = []
    for name, search in searches.items():
        best = search.best_index_
        metrics = evaluate(search.best_estimator_, test)
        rows.append(
            {
                "model": name,
                "cv_roc_auc": search.cv_results_["mean_test_roc_auc"][best],
                "cv_f1": search.cv_results_["mean_test_f1"][best],
                **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
                "best_params": {
                    k.removeprefix("model__"): v for k, v in search.best_params_.items()
                },
            }
        )
    return pd.DataFrame(rows).set_index("model")


def pick_best(comparison: pd.DataFrame) -> str:
    """Choose by cross-validated ROC-AUC (not the test set, which stays an honest check)."""
    return str(comparison["cv_roc_auc"].idxmax())


def refit_on_all(search: GridSearchCV, data: pd.DataFrame) -> Pipeline:
    """Retrain the chosen settings on every labelled snapshot before deployment."""
    X, y = split_xy(data)
    return clone(search.best_estimator_).fit(X, y)


def feature_names(model: Pipeline) -> list[str]:
    names = model.named_steps["prep"].get_feature_names_out()
    return [name.split("__", 1)[-1] for name in names]


def shap_explanation(model: Pipeline, X: pd.DataFrame, max_rows: int = 1000):
    """SHAP values (for the "churned" class) explaining the model's predictions on X."""
    import shap  # imported here: slow to import and only needed for explanations

    sample = X.sample(min(len(X), max_rows), random_state=RANDOM_STATE)
    transformed = model.named_steps["prep"].transform(sample)
    background = transformed[:200]  # reference rows; a small set keeps tree explainers fast
    explainer = shap.Explainer(
        model.named_steps["model"], background, feature_names=feature_names(model)
    )
    explanation = explainer(transformed)
    if explanation.values.ndim == 3:  # one set of values per class -> keep "churned"
        explanation = explanation[:, :, 1]
    # Show original (unscaled) feature values on SHAP plots.
    explanation.data = sample[CHURN_FEATURES].to_numpy(dtype=float)
    return explanation


def make_explainer(model: Pipeline, background: pd.DataFrame, max_background: int = 200):
    """A SHAP explainer for single predictions, compared against `background` customers."""
    import shap

    sample = background.sample(min(len(background), max_background), random_state=RANDOM_STATE)
    reference = model.named_steps["prep"].transform(sample[CHURN_FEATURES])
    return shap.Explainer(model.named_steps["model"], reference, feature_names=feature_names(model))


def churn_drivers(explainer, model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP value of every feature for every row of X: > 0 pushes towards churn, < 0 away."""
    explanation = explainer(model.named_steps["prep"].transform(X[CHURN_FEATURES]))
    values = explanation.values
    if values.ndim == 3:  # one set of values per class -> keep "churned"
        values = values[:, :, 1]
    return pd.DataFrame(values, index=X.index, columns=explanation.feature_names)


def mean_abs_shap(explanation) -> pd.Series:
    """Average impact of each feature on the prediction (global importance)."""
    values = np.abs(explanation.values).mean(axis=0)
    return pd.Series(values, index=explanation.feature_names).sort_values(ascending=False)
