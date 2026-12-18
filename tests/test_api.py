"""API tests: /health, /model-info, /predict (valid + invalid), /predict/batch, the web page.

Need the trained model (models/churn_model.joblib); skipped if `python -m src.train` hasn't been run.
"""
from __future__ import annotations

import json

import pytest

from src import config

pytestmark = pytest.mark.skipif(not config.MODEL_FILE.exists(), reason="run `python -m src.train` first")

EXAMPLES_FILE = config.ROOT_DIR / "app" / "static" / "examples.json"


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def examples() -> dict:
    return json.loads(EXAMPLES_FILE.read_text(encoding="utf-8"))


def _valid(examples) -> dict:
    return dict(examples["high_risk"]["customer"])


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["model_name"]
    assert 0 < info["threshold"] < 1
    assert set(info["test_metrics"]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert "Cash on Delivery" in info["categorical_values"]["PreferredPaymentMode"]
    assert info["figures"]


def test_web_form_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Customer Churn Prediction" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_predict_high_risk_example(client, examples):
    r = client.post("/predict", json=examples["high_risk"]["customer"])
    assert r.status_code == 200
    body = r.json()
    assert body["risk_level"] == "HIGH" and body["prediction"] == 1 and body["label"] == "Churn"
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert len(body["top_factors"]) == 3
    assert all(f["direction"] == "increases_risk" for f in body["top_factors"])
    assert body["customer_id"] == examples["high_risk"]["customer"]["CustomerID"]


def test_predict_loyal_example(client, examples):
    body = client.post("/predict", json=examples["loyal"]["customer"]).json()
    assert body["risk_level"] == "LOW" and body["prediction"] == 0
    assert body["suggested_action"].startswith("No action")


def test_prediction_matches_saved_metadata_probability(client, examples):
    """The API must reproduce the probability computed at training time (same pipeline, no re-implementation)."""
    ex = examples["high_risk"]
    body = client.post("/predict", json=ex["customer"]).json()
    assert body["churn_probability"] == pytest.approx(ex["model_probability"], abs=1e-3)


def test_nulls_and_label_aliases_accepted(client, examples):
    customer = _valid(examples)
    customer.update({"Tenure": None, "DaySinceLastOrder": None, "PreferredPaymentMode": "COD",
                     "PreferredLoginDevice": "phone", "PreferedOrderCat": "Mobile"})
    customer.pop("CustomerID")
    r = client.post("/predict", json=customer)
    assert r.status_code == 200
    assert r.json()["customer_id"] is None


@pytest.mark.parametrize(
    "field, value",
    [
        ("CityTier", 4),
        ("SatisfactionScore", 0),
        ("Complain", 2),
        ("Tenure", -1),
        ("Tenure", 500),
        ("PreferredPaymentMode", "Bitcoin"),
        ("Gender", ""),
        ("CashbackAmount", "lots"),
    ],
)
def test_invalid_values_return_422_with_field_name(client, examples, field, value):
    customer = _valid(examples)
    customer[field] = value
    r = client.post("/predict", json=customer)
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "Invalid input"
    assert any(d["field"] == field for d in body["details"])


def test_unknown_field_rejected(client, examples):
    customer = _valid(examples)
    customer["Churn"] = 1  # the target must never be accepted as input
    r = client.post("/predict", json=customer)
    assert r.status_code == 422
    assert "Churn" in {d["field"] for d in r.json()["details"]}


def _quick_fields(client) -> list[str]:
    return client.get("/model-info").json()["quick_model"]["fields"]


def test_full_model_used_when_all_fields_given(client, examples):
    body = client.post("/predict", json=examples["high_risk"]["customer"]).json()
    assert body["model_used"] == "full" and body["fields_used"] == 18


def test_quick_model_with_key_fields_only(client, examples):
    fields = _quick_fields(client)
    assert 4 <= len(fields) < 18
    customer = {f: examples["high_risk"]["customer"][f] for f in fields}
    r = client.post("/predict", json=customer)
    assert r.status_code == 200
    body = r.json()
    assert body["model_used"] == "quick" and body["fields_used"] == len(fields)
    assert body["risk_level"] == "HIGH"
    assert {f["feature"] for f in body["top_factors"]} <= set(fields)  # explanations only use given fields


def test_missing_key_field_returns_422_with_field_name(client, examples):
    fields = _quick_fields(client)
    customer = {f: examples["high_risk"]["customer"][f] for f in fields[1:]}  # drop the most important key field
    r = client.post("/predict", json=customer)
    assert r.status_code == 422
    assert fields[0] in {d["field"] for d in r.json()["details"]}


def test_discount_follows_risk(client, examples):
    high = client.post("/predict", json=examples["high_risk"]["customer"]).json()
    loyal = client.post("/predict", json=examples["loyal"]["customer"]).json()
    assert high["suggested_discount"]["percent"] >= 10
    assert f"{high['suggested_discount']['percent']}% discount" in high["suggested_action"]
    assert loyal["suggested_discount"]["percent"] == 0


def test_batch(client, examples):
    batch = {"customers": [examples["high_risk"]["customer"], examples["loyal"]["customer"]]}
    r = client.post("/predict/batch", json=batch)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert [p["risk_level"] for p in body["predictions"]] == ["HIGH", "LOW"]


def test_batch_missing_fields_reports_customer_index(client, examples):
    batch = {"customers": [examples["loyal"]["customer"], {"Tenure": 3}]}
    r = client.post("/predict/batch", json=batch)
    assert r.status_code == 422
    assert any(d["field"].startswith("customers.1.") for d in r.json()["details"])


def test_empty_batch_rejected(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
