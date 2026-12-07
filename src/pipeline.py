"""Preprocessing pipeline (Step 3).

Everything that turns a raw customer row into model input lives in one sklearn Pipeline:

    LabelNormalizer -> [FeatureEngineer, Phase 4] -> ColumnTransformer -> model

The whole Pipeline is saved as one joblib file, so the API runs exactly the same steps
as training. Every step is fitted on the training set only (no leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data import clean_labels


class LabelNormalizer(BaseEstimator, TransformerMixin):
    """Fix label spellings (e.g. 'COD' -> 'Cash on Delivery') and coerce numeric columns to numbers.

    Stateless (learns nothing), so it can't leak. Numeric coercion means a JSON `null`
    from the API becomes NaN, which the imputer then fills.
    """

    def __init__(self, numeric_cols: list[str] | None = None):
        self.numeric_cols = numeric_cols

    def fit(self, X: pd.DataFrame, y=None) -> "LabelNormalizer":
        self.feature_names_in_ = np.asarray(pd.DataFrame(X).columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = clean_labels(pd.DataFrame(X))
        for col in self.numeric_cols or config.NUMERIC_COLS:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_ if input_features is None else input_features, dtype=object)


def build_preprocessor(
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    add_missing_indicator: bool = False,
) -> ColumnTransformer:
    """Impute + scale numeric columns; impute + one-hot encode categorical columns.

    - Median imputation: robust to the outliers in e.g. WarehouseToHome and Tenure.
    - StandardScaler: needed by Logistic Regression and KNN (distance/coefficient based); harmless for trees.
    - Most-frequent imputation + OneHotEncoder(handle_unknown="ignore"): an unseen category in the API
      becomes all-zeros instead of crashing.
    - add_missing_indicator: optional extra 0/1 columns flagging which values were missing
      (missingness itself might predict churn; tested in Phase 4).
    """
    numeric_cols = list(numeric_cols or config.NUMERIC_COLS)
    categorical_cols = list(categorical_cols or config.CATEGORICAL_COLS)

    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=add_missing_indicator)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, numeric_cols), ("cat", categorical, categorical_cols)],
        remainder="drop",  # anything else (e.g. CustomerID if passed by mistake) never reaches the model
        verbose_feature_names_out=False,
    )


def build_pipeline(
    model: BaseEstimator,
    feature_engineer: BaseEstimator | None = None,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    add_missing_indicator: bool = False,
) -> Pipeline:
    """Full pipeline: label normalisation -> optional feature engineering -> preprocessing -> model.

    When a feature_engineer adds columns, pass the extended numeric_cols so they get imputed and scaled.
    """
    steps: list[tuple[str, BaseEstimator]] = [("normalize", LabelNormalizer())]
    if feature_engineer is not None:
        steps.append(("features", feature_engineer))
    steps.append(
        ("preprocess", build_preprocessor(numeric_cols, categorical_cols, add_missing_indicator))
    )
    steps.append(("model", model))
    return Pipeline(steps)
