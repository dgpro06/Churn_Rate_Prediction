"""Per-customer explanations ("top factors"), risk level and suggested action (Steps 6-7).

Used by the API: given the saved pipeline and one customer, return the 3 factors that pushed the
churn probability up (or, for LOW-risk customers, the 3 strongest reasons to stay), in plain English.

How it works
- SHAP values (TreeExplainer) for the model's input row, in log-odds units.
  Fallbacks: XGBoost's built-in pred_contribs; for Logistic Regression coef x scaled value.
- Transformed columns are summed back to the ORIGINAL feature the user typed:
  one-hot (PreferredPaymentMode_UPI -> PreferredPaymentMode), missing indicators
  (missingindicator_Tenure -> Tenure) and engineered flags (IsNewCustomer -> Tenure).
- "Short/long", "low/high" wording compares the value with the training median.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src import config

# Engineered feature -> the original feature it is derived from (for grouping explanations)
ENGINEERED_PARENT: dict[str, str] = {
    "IsNewCustomer": "Tenure",
    "OrderedInLastDay": "DaySinceLastOrder",
    "ComplainAndNew": "Complain",
    "CashbackPerOrder": "CashbackAmount",
    "CouponsPerOrder": "CouponUsed",
}

DEFAULT_RISK_BANDS: dict[str, list[float]] = {"low": [0.0, 0.30], "medium": [0.30, 0.60], "high": [0.60, 1.0]}


def original_feature(name: str) -> str:
    """Map a transformed column name back to the customer field it came from."""
    if name.startswith("missingindicator_"):
        name = name[len("missingindicator_"):]
    for col in config.CATEGORICAL_COLS:
        if name.startswith(col + "_"):
            return col
    return ENGINEERED_PARENT.get(name, name)


def group_contributions(values: np.ndarray, names: list[str]) -> pd.Series:
    """Sum per-column contributions into per-original-feature contributions."""
    s = pd.Series(np.asarray(values, dtype=float), index=[original_feature(n) for n in names])
    return s.groupby(level=0).sum()


# ------------------------------------------------------------------ contributions
class ContributionExplainer:
    """Computes per-feature contributions (log-odds) for rows passed through a fitted pipeline."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.pre = pipeline[:-1]
        self.model = pipeline[-1]
        self.names = list(self.pre.get_feature_names_out())
        self.method = "none"
        self._shap = None
        kind = type(self.model).__name__
        if kind in {"XGBClassifier", "RandomForestClassifier", "DecisionTreeClassifier"}:
            try:
                import shap

                self._shap = shap.TreeExplainer(self.model)
                self.method = "shap"
            except Exception:  # shap missing or incompatible -> fallback below
                self.method = "xgb_contribs" if kind == "XGBClassifier" else "global"
        elif kind == "LogisticRegression":
            self.method = "linear"
        else:
            self.method = "global"

    def transformed(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.pre.transform(X), dtype=float)

    def raw_contributions(self, X: pd.DataFrame) -> np.ndarray:
        """(n_rows, n_transformed_columns) contributions towards churn, in log-odds."""
        Z = self.transformed(X)
        if self.method == "shap":
            vals = np.asarray(self._shap.shap_values(Z))
            if vals.ndim == 3:  # sklearn trees: (rows, cols, classes) -> churn class
                vals = vals[..., 1]
            elif isinstance(vals, list):
                vals = np.asarray(vals[1])
            return vals
        if self.method == "xgb_contribs":
            import xgboost as xgb

            return self.model.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[:, :-1]
        if self.method == "linear":
            return Z * self.model.coef_[0]
        # last resort: global importance, signed by whether the value is above the column mean
        imp = getattr(self.model, "feature_importances_", np.ones(Z.shape[1]))
        return np.sign(Z - Z.mean(axis=0)) * imp

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-row contributions grouped back to the original features."""
        raw = self.raw_contributions(X)
        return pd.DataFrame([group_contributions(r, self.names) for r in raw])


# ------------------------------------------------------------------ plain-English text
def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _fmt(v: float) -> str:
    return f"{v:g}" if v != int(v) else f"{int(v)}"


def _plural(v: float, word: str) -> str:
    return f"{_fmt(v)} {word}{'' if v == 1 else 's'}"


def describe(feature: str, value: Any, medians: dict[str, float]) -> str:
    """Turn one feature value into a short business-friendly phrase."""
    if feature in config.CATEGORICAL_COLS:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return f"{feature} not recorded"
        return {
            "PreferredPaymentMode": f"Pays by {value}",
            "PreferredLoginDevice": f"Logs in on {value}",
            "PreferedOrderCat": f"Mostly orders {value}",
            "MaritalStatus": f"Marital status: {value}",
            "Gender": f"Gender: {value}",
        }.get(feature, f"{feature}: {value}")

    v = _num(value)
    labels = {
        "Tenure": "Tenure", "DaySinceLastOrder": "Days since last order", "WarehouseToHome": "Warehouse distance",
        "HourSpendOnApp": "Hours on app", "OrderCount": "Order count", "CouponUsed": "Coupons used",
        "CashbackAmount": "Cashback", "OrderAmountHikeFromlastYear": "Order growth",
    }
    if v is None:
        return f"{labels.get(feature, feature)} not recorded"
    med = medians.get(feature)
    low = med is not None and v <= med

    if feature == "Tenure":
        return f"{'Short' if low else 'Long'} tenure ({_plural(v, 'month')})"
    if feature == "Complain":
        return "Complaint filed recently" if v == 1 else "No complaint last month"
    if feature == "DaySinceLastOrder":
        if v == 0:
            return "Ordered today"
        return f"Last order {_plural(v, 'day')} ago" if v > 1 else "Ordered yesterday"
    if feature == "CashbackAmount":
        return f"{'Low' if low else 'High'} cashback ({_fmt(v)})"
    if feature == "SatisfactionScore":
        return f"Satisfaction score {_fmt(v)}/5"
    if feature == "CityTier":
        return f"Lives in a tier-{_fmt(v)} city"
    if feature == "NumberOfDeviceRegistered":
        return f"{_plural(v, 'device')} registered"
    if feature == "NumberOfAddress":
        return f"{_plural(v, 'saved address')}".replace("addresss", "addresses")
    if feature == "WarehouseToHome":
        return f"Lives {_fmt(v)} km from the warehouse"
    if feature == "HourSpendOnApp":
        return f"{_plural(v, 'hour')} on the app"
    if feature == "OrderCount":
        return f"{_plural(v, 'order')} last month"
    if feature == "CouponUsed":
        return f"{_plural(v, 'coupon')} used"
    if feature == "OrderAmountHikeFromlastYear":
        return f"Order amount up {_fmt(v)}% on last year"
    return f"{feature} = {_fmt(v)}"


# ------------------------------------------------------------------ risk + action
def risk_level(probability: float, bands: dict[str, list[float]] | None = None) -> str:
    bands = bands or DEFAULT_RISK_BANDS
    if probability >= bands["high"][0]:
        return "HIGH"
    if probability >= bands["medium"][0]:
        return "MEDIUM"
    return "LOW"


def suggest_discount(probability: float, row: dict, policy: dict | None = None) -> dict:
    """Size of the retention discount, from the business rule in config.DISCOUNT_POLICY.

    Not learned from data (the dataset has no information on how customers react to offers):
    the highest probability tier reached sets the base %, new customers get a bonus, capped at max_pct.
    """
    policy = policy or config.DISCOUNT_POLICY
    base = 0
    for start, pct in policy["tiers"]:
        if probability >= start:
            base = pct
    tenure = _num(row.get("Tenure"))
    is_new = base > 0 and tenure is not None and tenure <= policy["new_customer_months"]
    pct = min(base + (policy["new_customer_bonus_pct"] if is_new else 0), policy["max_pct"])
    if pct == 0:
        reason = "No discount needed: the customer is likely to stay."
    else:
        reason = f"{base}% for a churn probability of {probability:.2f}"
        if is_new:
            reason += f", +{policy['new_customer_bonus_pct']}% because the customer is new ({_plural(tenure, 'month')})"
        reason += "."
    return {"percent": int(pct), "reason": reason}


def suggested_action(risk: str, factors: list[dict], discount_pct: int | None = None) -> str:
    """Business action for the risk level, refined by the top factor where the fix is obvious."""
    offer = f"a {discount_pct}% discount" if discount_pct else "a discount or cashback"
    base = {
        "LOW": "No action needed — keep normal engagement",
        "MEDIUM": f"Send a reminder with {offer} on the next order",
        "HIGH": f"Send a retention offer ({offer}) and schedule a support call",
    }[risk]
    if risk == "LOW" or not factors:
        return base
    top = [f["feature"] for f in factors if f["direction"] == "increases_risk"]
    if top and top[0] == "Complain":
        return base + "; contact customer support to resolve the open complaint first"
    if top and top[0] == "Tenure":
        return base + "; add the customer to the new-customer onboarding programme"
    if top and top[0] == "CashbackAmount":
        return base + "; a cashback boost is the most relevant offer"
    return base


def top_factors(contrib: pd.Series, row: dict, medians: dict[str, float], risk: str, k: int = 3) -> list[dict]:
    """Pick k factors: those pushing churn up, or for LOW risk the strongest reasons to stay."""
    contrib = contrib.sort_values()
    if risk == "LOW":
        chosen = contrib[contrib < 0].head(k)
    else:
        chosen = contrib[contrib > 0].sort_values(ascending=False).head(k)
    if len(chosen) < k:  # fill with the next-largest absolute impacts
        rest = contrib.drop(chosen.index).abs().sort_values(ascending=False).index[: k - len(chosen)]
        chosen = pd.concat([chosen, contrib[rest]])
    out = []
    for feat, impact in chosen.items():
        value = row.get(feat)
        v = _num(value)
        out.append(
            {
                "feature": feat,
                "value": value if feat in config.CATEGORICAL_COLS else v,
                "impact": round(float(impact), 3),
                "direction": "increases_risk" if impact > 0 else "decreases_risk",
                "text": describe(feat, value, medians),
            }
        )
    return out
