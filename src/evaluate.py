"""Metrics, threshold choice and the comparison table (Step 6).

Every model is scored on the same held-out test set with the same functions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

MIN_RECALL = 0.80  # success criterion from the proposal: catch at least 80% of real churners


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    """Accuracy, precision, recall, F1 (churn class = 1), ROC-AUC and the confusion-matrix counts."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, proba) if len(np.unique(proba)) > 1 else 0.5
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": auc,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def choose_threshold(y_true, proba, min_recall: float = MIN_RECALL) -> tuple[float, dict[str, float]]:
    """Pick the probability threshold that maximises F1 while keeping recall >= min_recall.

    Must be called on OUT-OF-FOLD training predictions, never on the test set.
    If no threshold reaches min_recall, falls back to the F1-maximising threshold.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    rows = []
    for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
        pred = proba >= t
        rows.append((t, recall_score(y_true, pred, zero_division=0), f1_score(y_true, pred, zero_division=0)))
    grid = pd.DataFrame(rows, columns=["threshold", "recall", "f1"])
    ok = grid[grid["recall"] >= min_recall]
    pool = ok if len(ok) else grid
    best = pool.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
    return float(best["threshold"]), {"oof_recall": float(best["recall"]), "oof_f1": float(best["f1"]),
                                      "met_min_recall": bool(len(ok))}


def comparison_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Models as rows, sorted by Recall, then F1, then ROC-AUC (the proposal's priority order)."""
    df = pd.DataFrame(results).T
    df.index.name = "model"
    return df.sort_values(["recall", "f1", "roc_auc"], ascending=False)


def select_best(table: pd.DataFrame, min_recall: float = MIN_RECALL) -> tuple[str, str]:
    """Selection rule from the proposal: best F1 among models with recall >= 0.80 (ROC-AUC breaks ties).

    Returns (model name, one-line reason). The Dummy baseline is never eligible.
    """
    candidates = table.drop(index=[i for i in table.index if i.startswith("Dummy")], errors="ignore")
    eligible = candidates[candidates["recall"] >= min_recall]
    if len(eligible):
        best = eligible.sort_values(["f1", "roc_auc"], ascending=False).index[0]
        return best, f"highest F1 among models with test recall >= {min_recall:.2f}"
    best = candidates.sort_values(["f1", "roc_auc"], ascending=False).index[0]
    return best, f"no model reached recall {min_recall:.2f}; chose the highest F1"


def compare_cv_table(trained: dict) -> pd.DataFrame:
    """5-fold CV mean ± std (training set, threshold 0.5) of each tuned model — shows stability."""
    rows = {}
    for name, tm in trained.items():
        rows[name] = {f"cv_{m}": f"{mean:.3f} ± {std:.3f}" for m, (mean, std) in tm.cv.items()}
    df = pd.DataFrame(rows).T
    df.index.name = "model"
    return df
