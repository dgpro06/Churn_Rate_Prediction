"""Tests for the discount business rule (no model needed)."""
from __future__ import annotations

from src.explain import suggest_discount, suggested_action

POLICY = {"tiers": [[0.0, 0], [0.3, 5], [0.6, 10], [0.8, 15]], "new_customer_months": 1,
          "new_customer_bonus_pct": 5, "max_pct": 20}


def test_tiers():
    assert suggest_discount(0.10, {"Tenure": 10}, POLICY)["percent"] == 0
    assert suggest_discount(0.45, {"Tenure": 10}, POLICY)["percent"] == 5
    assert suggest_discount(0.70, {"Tenure": 10}, POLICY)["percent"] == 10
    assert suggest_discount(0.95, {"Tenure": 10}, POLICY)["percent"] == 15


def test_new_customer_bonus_and_cap():
    d = suggest_discount(0.95, {"Tenure": 0}, POLICY)
    assert d["percent"] == 20 and "new" in d["reason"]
    assert suggest_discount(0.95, {"Tenure": 0}, {**POLICY, "max_pct": 18})["percent"] == 18


def test_no_bonus_when_no_discount_or_unknown_tenure():
    assert suggest_discount(0.10, {"Tenure": 0}, POLICY)["percent"] == 0  # low risk: no offer at all
    assert suggest_discount(0.95, {"Tenure": None}, POLICY)["percent"] == 15


def test_action_mentions_discount():
    assert "15% discount" in suggested_action("HIGH", [], 15)
    assert suggested_action("LOW", [], 0).startswith("No action")
