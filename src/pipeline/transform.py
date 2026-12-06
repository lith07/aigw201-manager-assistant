"""Pipeline step 4 - transformation: prepare features for the models.

The EDA showed RFM-style features are heavily right-skewed (Monetary skew about 27), and
KMeans and logistic regression are sensitive to scale. So numeric features go through
log1p and then StandardScaler (mean 0, standard deviation 1).

The transformers are scikit-learn objects. Step 4 puts them inside the model Pipeline, so the
saved .joblib file contains the preprocessing too, and the chatbot's tools can pass raw
features straight to the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.pipeline.features import CHURN_BINARY_FEATURES, CHURN_NUMERIC_FEATURES, RFM_COLUMNS


def log_then_scale() -> Pipeline:
    """log1p (shrinks the long right tail) followed by standardisation."""
    return Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )


def make_rfm_preprocessor() -> ColumnTransformer:
    """Transforms the recency/frequency/monetary columns before KMeans."""
    return ColumnTransformer([("rfm", log_then_scale(), RFM_COLUMNS)])


def make_churn_preprocessor() -> ColumnTransformer:
    """Log + scale the numeric churn features; pass the 0/1 flags through unchanged."""
    return ColumnTransformer(
        [
            ("numeric", log_then_scale(), CHURN_NUMERIC_FEATURES),
            ("binary", "passthrough", CHURN_BINARY_FEATURES),
        ]
    )


def temporal_split(
    dataset: pd.DataFrame, test_cutoff: str | pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on snapshots before `test_cutoff` and test on the `test_cutoff` snapshot.

    This copies real use: the model learns from the past and is judged on a later period.
    """
    test_cutoff = pd.Timestamp(test_cutoff)
    train = dataset[dataset["cutoff"] < test_cutoff]
    test = dataset[dataset["cutoff"] == test_cutoff]
    if train.empty or test.empty:
        raise ValueError(
            f"Need snapshots before and at {test_cutoff:%Y-%m-%d} for a temporal split."
        )
    return train.reset_index(drop=True), test.reset_index(drop=True)
