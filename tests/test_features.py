"""Tests for the FeatureEngineer transformer (no dataset needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import ALL_ENGINEERED, FeatureEngineer


def _rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Tenure": [0, 5, np.nan],
            "DaySinceLastOrder": [1, 8, np.nan],
            "OrderCount": [1, 3, np.nan],
            "CashbackAmount": [120.0, 200.0, 150.0],
            "CouponUsed": [2, 0, 1],
            "Complain": [1, 0, 1],
        }
    )


def test_formulas():
    out = FeatureEngineer().fit_transform(_rows())
    assert out.loc[0, "CashbackPerOrder"] == pytest.approx(60.0)
    assert out.loc[1, "CouponsPerOrder"] == pytest.approx(0.0)
    assert out["IsNewCustomer"].tolist()[:2] == [1.0, 0.0]
    assert out["OrderedInLastDay"].tolist()[:2] == [1.0, 0.0]
    assert out["ComplainAndNew"].tolist()[:2] == [1.0, 0.0]


def test_missing_inputs_give_missing_flags_not_false():
    out = FeatureEngineer().fit_transform(_rows())
    for col in ["IsNewCustomer", "OrderedInLastDay", "ComplainAndNew", "CashbackPerOrder"]:
        assert np.isnan(out.loc[2, col]), col


def test_only_selected_features_added_and_input_untouched():
    rows = _rows()
    out = FeatureEngineer(["IsNewCustomer"]).fit_transform(rows)
    assert set(out.columns) - set(rows.columns) == {"IsNewCustomer"}
    assert set(ALL_ENGINEERED) & set(rows.columns) == set()


def test_unknown_feature_rejected():
    with pytest.raises(ValueError):
        FeatureEngineer(["NotAFeature"]).fit(_rows())
