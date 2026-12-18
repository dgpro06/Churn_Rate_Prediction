"""Loads the saved pipeline once and turns customers into predictions with explanations.

No preprocessing is re-implemented here: the saved Pipeline (label fixes, feature engineering,
imputation, scaling, encoding, model) does all of it, exactly as in training.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.explain import ContributionExplainer, risk_level, suggest_discount, suggested_action, top_factors

# Fields the full model cannot sensibly impute (they had no missing values in the data). If all are
# given the full model is used; numeric fields that were missing in real data may still be null.
FULL_REQUIRED = [
    "SatisfactionScore", "Complain", "CashbackAmount", "PreferredPaymentMode", "PreferredLoginDevice",
    "CityTier", "Gender", "MaritalStatus", "PreferedOrderCat", "NumberOfDeviceRegistered", "NumberOfAddress",
]


class ModelNotFoundError(RuntimeError):
    pass


class MissingFieldsError(ValueError):
    """Neither model can be used: lists the key fields that are missing (per customer index for batches)."""

    def __init__(self, missing: dict[int, list[str]]):
        self.missing = missing
        super().__init__(f"missing key fields: {missing}")


class Predictor:
    def __init__(self, model_path: Path = config.MODEL_FILE, metadata_path: Path = config.METADATA_FILE):
        if not Path(model_path).exists() or not Path(metadata_path).exists():
            raise ModelNotFoundError(
                f"Trained model not found ({Path(model_path).name} / {Path(metadata_path).name} in "
                f"{Path(model_path).parent}). Run `python -m src.train` first."
            )
        self.pipeline = joblib.load(model_path)
        self.metadata: dict = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        self.threshold: float = float(self.metadata["threshold"])
        self.bands: dict = self.metadata["risk_bands"]
        self.model_name: str = self.metadata["model_name"]
        self.medians = {k: v["median"] for k, v in self.metadata["numeric_ranges"].items()}
        self.explainer = ContributionExplainer(self.pipeline)
        # optional quick model (key fields only); without it every request needs the full set of fields
        self.quick = None
        if config.QUICK_MODEL_FILE.exists() and config.QUICK_METADATA_FILE.exists():
            qmeta = json.loads(config.QUICK_METADATA_FILE.read_text(encoding="utf-8"))
            qpipe = joblib.load(config.QUICK_MODEL_FILE)
            self.quick = {"pipeline": qpipe, "metadata": qmeta, "fields": qmeta["fields"],
                          "threshold": float(qmeta["threshold"]), "explainer": ContributionExplainer(qpipe)}

    def mode_for(self, customer: dict) -> str:
        """'full' if every FULL_REQUIRED field is given, else 'quick' if every key field is given, else ''."""
        if all(customer.get(f) is not None for f in FULL_REQUIRED):
            return "full"
        if self.quick and all(customer.get(f) is not None for f in self.quick["fields"]):
            return "quick"
        return ""

    def missing_fields(self, customer: dict) -> list[str]:
        needed = self.quick["fields"] if self.quick else FULL_REQUIRED
        return [f for f in needed if customer.get(f) is None]

    def predict_many(self, customers: list[dict]) -> list[dict]:
        """Predict + explain a list of customer dicts (keys = dataset column names), each with the best usable model."""
        modes = [self.mode_for(c) for c in customers]
        missing = {i: self.missing_fields(c) for i, (c, m) in enumerate(zip(customers, modes)) if not m}
        if missing:
            raise MissingFieldsError(missing)
        results: list[dict | None] = [None] * len(customers)
        for mode in ("full", "quick"):
            idx = [i for i, m in enumerate(modes) if m == mode]
            if not idx:
                continue
            if mode == "full":
                pipe, explainer, thr, name, cols = self.pipeline, self.explainer, self.threshold, self.model_name, config.FEATURE_COLS
            else:
                q = self.quick
                pipe, explainer, thr, name, cols = q["pipeline"], q["explainer"], q["threshold"], q["metadata"]["model_name"], q["fields"]
            rows = [{c: customers[i].get(c) for c in config.FEATURE_COLS} for i in idx]
            X = pd.DataFrame(rows, columns=config.FEATURE_COLS)
            proba = pipe.predict_proba(X)[:, 1]
            contrib = explainer.contributions(X)
            for j, i in enumerate(idx):
                p = float(proba[j])
                pred = int(p >= thr)
                risk = risk_level(p, self.bands)
                factors = top_factors(contrib.iloc[j], rows[j], self.medians, risk)
                discount = suggest_discount(p, rows[j])
                results[i] = {
                    "customer_id": customers[i].get("CustomerID"),
                    "churn_probability": round(p, 4),
                    "prediction": pred,
                    "label": "Churn" if pred else "Not churn",
                    "risk_level": risk,
                    "threshold": thr,
                    "top_factors": factors,
                    "suggested_action": suggested_action(risk, factors, discount["percent"]),
                    "suggested_discount": discount,
                    "model_name": name,
                    "model_used": mode,
                    "fields_used": len(cols),
                }
        return results  # type: ignore[return-value]

    def predict_one(self, customer: dict) -> dict:
        return self.predict_many([customer])[0]
