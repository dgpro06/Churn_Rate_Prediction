"""Tests for the helper functions in src/experiments.py (no dataset or trained model needed)."""
from __future__ import annotations

import numpy as np
import pytest

from src.experiments import ENGINEERED_INPUTS, bootstrap_indices, expected_cost
from src.features import ALL_ENGINEERED


def test_bootstrap_keeps_class_counts():
    y = np.array([1] * 10 + [0] * 40)
    idx = bootstrap_indices(y, n_boot=50, seed=0)
    assert idx.shape == (50, 50)
    assert (y[idx].sum(axis=1) == 10).all()  # stratified: every resample keeps all 10 churners


def test_bootstrap_is_reproducible():
    y = np.array([1, 0, 0, 1, 0, 0])
    assert (bootstrap_indices(y, 5, seed=42) == bootstrap_indices(y, 5, seed=42)).all()


def test_expected_cost():
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.2, 0.8, 0.1])
    # threshold 0.5: contacts 2 customers (cost 2), misses 1 churner (cost 10) -> 12 / 4
    assert expected_cost(y, proba, 0.5, 10) == pytest.approx(3.0)
    assert expected_cost(y, proba, 0.0, 10) == pytest.approx(1.0)  # contact everyone
    assert expected_cost(y, proba, 1.01, 10) == pytest.approx(5.0)  # contact nobody: 2 missed x 10 / 4


def test_every_engineered_feature_lists_its_inputs():
    assert set(ENGINEERED_INPUTS) == set(ALL_ENGINEERED)
