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
    df = df.astype({c: int for c in ["tp", "tn", "fp", "fn"] if c in df.columns})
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


# ====================================================================== plots
import re  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve  # noqa: E402

from src.plot_style import CHURN, MODEL_COLORS, NEUTRAL, SEQUENTIAL, STAY, TEXT, TEXT_2, apply_style, save  # noqa: E402

apply_style()
PLOT_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest", "KNN", "XGBoost"]  # fixed colour per model


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def model_color(name: str) -> str:
    return MODEL_COLORS[PLOT_ORDER.index(name)] if name in PLOT_ORDER else NEUTRAL


def _draw_cm(ax, m: dict, title: str) -> None:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]).astype(int)
    ax.imshow(cm, cmap=SEQUENTIAL, vmin=0, vmax=cm.sum())
    ax.grid(False)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            frac = cm[i, j] / cm[i].sum() if cm[i].sum() else 0
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]:,}\n({frac:.0%} of row)", ha="center", va="center",
                    fontsize=9, color="white" if cm[i, j] > cm.sum() * 0.45 else TEXT)
    ax.set_xticks([0, 1], ["Not churn", "Churn"])
    ax.set_yticks([0, 1], ["Not churn", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)


def plot_confusion_matrices(table: pd.DataFrame) -> plt.Figure:
    """One PNG per model (confusion_matrix_<model>.png) plus a combined grid."""
    names = [n for n in PLOT_ORDER if n in table.index] + [n for n in table.index if n not in PLOT_ORDER]
    for name in names:
        m = table.loc[name]
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        _draw_cm(ax, m, f"{name} — threshold {m['threshold']:.2f}")
        save(fig, f"confusion_matrix_{slug(name)}")
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    for ax, name in zip(axes.flat, names):
        m = table.loc[name]
        _draw_cm(ax, m, f"{name}\nrecall {m['recall']:.3f} · F1 {m['f1']:.3f}")
    fig.suptitle("Confusion matrices on the same test set (1,015 customers, 168 churners)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    save(fig, "confusion_matrices_all")
    return fig


def plot_roc_curves(trained: dict, y_test) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for name in PLOT_ORDER:
        if name not in trained:
            continue
        fpr, tpr, _ = roc_curve(y_test, trained[name].test_proba)
        auc = roc_auc_score(y_test, trained[name].test_proba)
        ax.plot(fpr, tpr, color=model_color(name), label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle="--", linewidth=1, label="Random guess (AUC 0.500)")
    ax.set_xlabel("False positive rate (loyal customers wrongly flagged)")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves — all models, same test set")
    ax.grid(axis="x", visible=True)
    ax.legend(loc="lower right")
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(0, 1.01)
    save(fig, "roc_curves_all")
    return fig


def plot_pr_curve(name: str, proba, y_test, threshold: float) -> plt.Figure:
    precision, recall, thr = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot(recall, precision, color=model_color(name), label=f"{name} (average precision {ap:.3f})")
    pred = np.asarray(proba) >= threshold
    r, p = recall_score(y_test, pred), precision_score(y_test, pred)
    ax.scatter([r], [p], s=70, color=CHURN, edgecolor="white", linewidth=2, zorder=3,
               label=f"chosen threshold {threshold:.2f}: recall {r:.3f}, precision {p:.3f}")
    base = np.mean(y_test)
    ax.axhline(base, color=NEUTRAL, linestyle="--", linewidth=1, label=f"No-skill baseline ({base:.3f})")
    ax.axvline(MIN_RECALL, color=TEXT_2, linestyle=":", linewidth=1, label="Recall target 0.80")
    ax.set_xlabel("Recall (share of churners caught)")
    ax.set_ylabel("Precision (share of flags that are real churners)")
    ax.set_title(f"Precision–Recall curve — {name}")
    ax.grid(axis="x", visible=True)
    ax.legend(loc="lower left")
    ax.set_ylim(0, 1.02)
    save(fig, "pr_curve_best")
    return fig


def plot_metric_comparison(table: pd.DataFrame) -> plt.Figure:
    """Grouped bars of Recall, F1 and ROC-AUC per model (the three selection metrics)."""
    names = [n for n in PLOT_ORDER if n in table.index] + [n for n in table.index if n.startswith("Dummy")]
    metrics = [("recall", "Recall", CHURN), ("f1", "F1", STAY), ("roc_auc", "ROC-AUC", "#00b894")]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for k, (col, label, color) in enumerate(metrics):
        vals = table.loc[names, col].astype(float).values
        bars = ax.bar(x + (k - 1) * w, vals, width=w - 0.02, color=color, label=label)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=7.5, color=TEXT)
    ax.axhline(MIN_RECALL, color=TEXT_2, linestyle=":", linewidth=1)
    ax.annotate("recall target 0.80", (len(names) - 0.5, MIN_RECALL), xytext=(0, 3), textcoords="offset points",
                ha="right", fontsize=8, color=TEXT_2)
    ax.set_xticks(x, [n.replace(" (majority)", "\n(majority)") for n in names])
    ax.set_ylim(0, 1.1)
    ax.set_title("Model comparison on the test set — Recall, F1 and ROC-AUC")
    ax.legend(loc="upper left", ncols=3)
    save(fig, "model_comparison")
    return fig


# ====================================================================== feature ranking
def aggregate_to_original(values, names) -> pd.Series:
    """Sum per-column scores (importances, |SHAP|) back to the original customer fields."""
    from src.explain import group_contributions

    return group_contributions(np.asarray(values, dtype=float), list(names)).sort_values(ascending=False)


def _barh(series: pd.Series, title: str, filename: str, xlabel: str, color=CHURN, signed=False) -> plt.Figure:
    s = series.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(s) + 1.2))
    colors = [CHURN if v > 0 else STAY for v in s.values] if signed else color
    ax.barh(s.index, s.values, color=colors, height=0.62)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    if signed:
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
    span = s.abs().max()
    for i, v in enumerate(s.values):
        ax.annotate(f"{v:+.3f}" if signed else f"{v:.3f}", (v, i), xytext=(3 if v >= 0 else -3, 0),
                    textcoords="offset points", ha="left" if v >= 0 else "right", va="center", fontsize=8, color=TEXT_2)
    lo = min(0, s.min()) - (span * 0.18 if signed else 0)
    ax.set_xlim(lo, max(0, s.max()) + span * 0.18)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    save(fig, filename)
    return fig


def model_importances(pipeline, top: int = 15) -> pd.Series:
    names = pipeline[:-1].get_feature_names_out()
    return aggregate_to_original(pipeline[-1].feature_importances_, names).head(top)


def plot_model_importances(trained: dict) -> dict[str, pd.Series]:
    out = {}
    for name in ["Random Forest", "XGBoost"]:
        imp = model_importances(trained[name].pipeline)
        out[name] = imp
        _barh(imp, f"{name} — built-in feature importance (top 15, one-hot summed)",
              f"feature_importance_{slug(name)}", "Importance (share of total)")
    return out


def permutation_ranking(pipeline, X_test, y_test, repeats: int = 10) -> pd.DataFrame:
    """Drop in test ROC-AUC when one original feature is shuffled — model-agnostic and honest."""
    r = permutation_importance(pipeline, X_test, y_test, scoring="roc_auc", n_repeats=repeats,
                               random_state=42, n_jobs=-1)
    df = pd.DataFrame({"feature": X_test.columns, "mean_auc_drop": r.importances_mean, "std": r.importances_std})
    return df.sort_values("mean_auc_drop", ascending=False).reset_index(drop=True)


def plot_permutation(perm: pd.DataFrame, model_name: str) -> plt.Figure:
    s = perm.set_index("feature")["mean_auc_drop"].head(15)
    return _barh(s, f"{model_name} — permutation importance on the test set (top 15)",
                 "permutation_importance_best", "Drop in ROC-AUC when the feature is shuffled")


def lr_coefficients(pipeline, top: int = 15) -> pd.Series:
    names = pipeline[:-1].get_feature_names_out()
    coef = pd.Series(pipeline[-1].coef_[0], index=names)
    return coef.reindex(coef.abs().sort_values(ascending=False).index).head(top)


def plot_lr_coefficients(pipeline) -> plt.Figure:
    coef = lr_coefficients(pipeline)
    return _barh(coef, "Logistic Regression — coefficients (orange pushes churn up, blue down)",
                 "lr_coefficients", "Coefficient (log-odds per standard deviation / category)", signed=True)


def shap_summary(pipeline, X_test, model_name: str):
    """SHAP beeswarm for the best model + mean |SHAP| bar chart grouped to original features."""
    import shap

    from src.explain import ContributionExplainer

    ex = ContributionExplainer(pipeline)
    Z = ex.transformed(X_test)
    values = ex.raw_contributions(X_test)
    names = [n.replace("missingindicator_", "missing: ") for n in ex.names]

    plt.figure()
    cmap = LinearSegmentedColormap.from_list("stay_churn", [STAY, "#c9c9c9", CHURN])
    shap.summary_plot(values, Z, feature_names=names, max_display=15, show=False, plot_size=(8.5, 6.5), cmap=cmap)
    fig = plt.gcf()
    fig.axes[0].set_title(f"{model_name} — SHAP summary on the test set (each dot = one customer)",
                          loc="left", fontsize=11, fontweight="semibold")
    save(fig, "shap_summary_best")

    mean_abs = aggregate_to_original(np.abs(values).mean(axis=0), ex.names).head(15)
    fig2 = _barh(mean_abs, f"{model_name} — mean |SHAP| per customer field (top 15)",
                 "shap_importance_best", "Mean |SHAP value| (log-odds)")
    return fig, fig2, mean_abs
