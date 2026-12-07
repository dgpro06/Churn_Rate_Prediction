"""Tests for loading, cleaning, the split and the preprocessing pipeline.

They need the real dataset in data/raw/; without it they are skipped (not failed).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import config
from src.data import clean_labels, get_xy, load_clean, load_raw, load_split, make_split
from src.pipeline import build_pipeline

try:
    load_raw()
    HAVE_DATA = True
except FileNotFoundError:
    HAVE_DATA = False

needs_data = pytest.mark.skipif(not HAVE_DATA, reason="dataset not in data/raw/")


@pytest.fixture(scope="module")
def clean_df() -> pd.DataFrame:
    return load_clean()


@pytest.fixture(scope="module")
def split(clean_df):
    return load_split(clean_df)


@pytest.fixture(scope="module")
def fitted(split):
    train_df, _ = split
    X, y = get_xy(train_df)
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    return pipe.fit(X, y)


def test_clean_labels_merges_synonyms():
    df = pd.DataFrame(
        {
            "PreferredLoginDevice": ["Phone", "Computer"],
            "PreferredPaymentMode": ["CC", "COD"],
            "PreferedOrderCat": ["Mobile", "Fashion"],
        }
    )
    out = clean_labels(df)
    assert out["PreferredLoginDevice"].tolist() == ["Mobile Phone", "Computer"]
    assert out["PreferredPaymentMode"].tolist() == ["Credit Card", "Cash on Delivery"]
    assert out["PreferedOrderCat"].tolist() == ["Mobile Phone", "Fashion"]


@needs_data
def test_clean_data_has_no_synonyms_or_duplicates(clean_df):
    for col, mapping in config.LABEL_MAPS.items():
        assert not set(mapping) & set(clean_df[col].unique())
    assert not clean_df.drop(columns=[config.ID_COL]).duplicated().any()
    # 556 raw duplicates + 1 more pair that only matches after label normalisation
    assert len(clean_df) == 5073


@needs_data
def test_split_is_80_20_stratified_and_disjoint(split, clean_df):
    train_df, test_df = split
    assert len(train_df) + len(test_df) == len(clean_df)
    assert abs(len(test_df) / len(clean_df) - config.TEST_SIZE) < 0.01
    assert set(train_df[config.ID_COL]).isdisjoint(test_df[config.ID_COL])
    assert abs(train_df[config.TARGET].mean() - test_df[config.TARGET].mean()) < 0.01


@needs_data
def test_split_is_reproducible(clean_df, tmp_path):
    a = make_split(clean_df, tmp_path / "a.json")
    b = make_split(clean_df, tmp_path / "b.json")
    assert a == b


@needs_data
def test_features_exclude_id_and_target(split):
    X, _ = get_xy(split[0])
    assert config.ID_COL not in X.columns and config.TARGET not in X.columns


@needs_data
def test_no_leakage_transformers_fit_on_train_only(fitted, split):
    """Imputer medians and scaler means must equal the TRAIN statistics, not the full data's."""
    train_df, _ = split
    num = fitted.named_steps["preprocess"].named_transformers_["num"]
    train_num = train_df[config.NUMERIC_COLS].astype(float)
    np.testing.assert_allclose(num.named_steps["impute"].statistics_, train_num.median().values)
    np.testing.assert_allclose(
        num.named_steps["scale"].mean_, train_num.fillna(train_num.median()).mean().values
    )


@needs_data
def test_predicts_on_one_raw_row_with_missing_values_and_raw_labels(fitted):
    row = {col: None for col in config.FEATURE_COLS}  # mirrors an API request with nulls
    row.update(
        {
            "PreferredLoginDevice": "Phone",
            "PreferredPaymentMode": "COD",
            "Gender": "Male",
            "PreferedOrderCat": "Mobile",
            "MaritalStatus": "Single",
            "CityTier": 1,
            "SatisfactionScore": 3,
            "Complain": 1,
            "Tenure": 2,
        }
    )
    proba = fitted.predict_proba(pd.DataFrame([row]))
    assert proba.shape == (1, 2)
    assert 0.0 <= proba[0, 1] <= 1.0


@needs_data
def test_unknown_category_does_not_crash(fitted, split):
    X, _ = get_xy(split[1].head(1))
    X["PreferredPaymentMode"] = "Bitcoin"
    assert fitted.predict_proba(X).shape == (1, 2)
