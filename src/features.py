"""Feature engineering (Step 4) as an sklearn transformer, so the API gets the same features automatically.

Each candidate feature has a formula and a reason (from EDA on the training split). Which ones are
actually kept is decided by cross-validation on the training set in src/train.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# name -> (formula, reason). Shown in the README and report.
FEATURE_DOCS: dict[str, tuple[str, str]] = {
    "CashbackPerOrder": (
        "CashbackAmount / (OrderCount + 1)",
        "Reward per order; low cashback went with churn (lowest quartile 23.9% vs 11.4% highest).",
    ),
    "CouponsPerOrder": (
        "CouponUsed / (OrderCount + 1)",
        "How deal-driven a customer is, independent of how often they order.",
    ),
    "IsNewCustomer": (
        "1 if Tenure <= 1 else 0",
        "First-month customers churn at 52% vs <= 7% for every later tenure bucket.",
    ),
    "OrderedInLastDay": (
        "1 if DaySinceLastOrder <= 1 else 0",
        "EDA showed the opposite of the usual 'inactive' idea: last order 0-1 days ago -> ~30% churn vs 7% at 11+ days.",
    ),
    "ComplainAndNew": (
        "1 if Complain == 1 and Tenure <= 1 else 0",
        "Combines the two strongest signals (complaint 31.8% churn; tenure 0-1 52% churn).",
    ),
}
ALL_ENGINEERED: list[str] = list(FEATURE_DOCS)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add engineered columns to the customer DataFrame.

    Stateless: formulas only, nothing learned from data, so it cannot leak.
    Missing inputs give a missing output (NaN), which the pipeline's imputer then fills.
    """

    def __init__(self, features: list[str] | None = None):
        self.features = features

    def fit(self, X: pd.DataFrame, y=None) -> "FeatureEngineer":
        unknown = set(self._selected()) - set(ALL_ENGINEERED)
        if unknown:
            raise ValueError(f"Unknown engineered features: {sorted(unknown)}")
        self.feature_names_in_ = np.asarray(pd.DataFrame(X).columns, dtype=object)
        return self

    def _selected(self) -> list[str]:
        return list(ALL_ENGINEERED if self.features is None else self.features)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()
        num = lambda c: pd.to_numeric(X[c], errors="coerce").astype(float)  # noqa: E731
        tenure, days, orders = num("Tenure"), num("DaySinceLastOrder"), num("OrderCount")

        def flag(condition: pd.Series, *inputs: pd.Series) -> pd.Series:
            out = condition.astype(float)
            missing = np.logical_or.reduce([s.isna() for s in inputs])
            return out.mask(missing)

        builders = {
            "CashbackPerOrder": lambda: num("CashbackAmount") / (orders + 1),
            "CouponsPerOrder": lambda: num("CouponUsed") / (orders + 1),
            "IsNewCustomer": lambda: flag(tenure <= 1, tenure),
            "OrderedInLastDay": lambda: flag(days <= 1, days),
            "ComplainAndNew": lambda: flag((num("Complain") == 1) & (tenure <= 1), tenure, num("Complain")),
        }
        for name in self._selected():
            X[name] = builders[name]()
        return X

    def get_feature_names_out(self, input_features=None):
        base = self.feature_names_in_ if input_features is None else input_features
        return np.asarray(list(base) + self._selected(), dtype=object)
