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
from src.explain import ContributionExplainer, risk_level, suggested_action, top_factors


class ModelNotFoundError(RuntimeError):
    pass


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

    def predict_many(self, customers: list[dict]) -> list[dict]:
        """Predict + explain a list of customer dicts (keys = dataset column names)."""
        rows = [{c: cust.get(c) for c in config.FEATURE_COLS} for cust in customers]
        X = pd.DataFrame(rows, columns=config.FEATURE_COLS)
        proba = self.pipeline.predict_proba(X)[:, 1]
        contrib = self.explainer.contributions(X)
        results = []
        for i, cust in enumerate(customers):
            p = float(proba[i])
            pred = int(p >= self.threshold)
            risk = risk_level(p, self.bands)
            factors = top_factors(contrib.iloc[i], rows[i], self.medians, risk)
            results.append(
                {
                    "customer_id": cust.get("CustomerID"),
                    "churn_probability": round(p, 4),
                    "prediction": pred,
                    "label": "Churn" if pred else "Not churn",
                    "risk_level": risk,
                    "threshold": self.threshold,
                    "top_factors": factors,
                    "suggested_action": suggested_action(risk, factors),
                    "model_name": self.model_name,
                }
            )
        return results

    def predict_one(self, customer: dict) -> dict:
        return self.predict_many([customer])[0]
