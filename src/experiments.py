"""Extra ML analyses on top of the main experiment (run after `python -m src.train`).

    python -m src.experiments

Nothing here changes the chosen model, its threshold, the app or the train/test split.
Every analysis rebuilds the tuned models from reports/best_params.json and:

1. Uncertainty     - bootstrap 95% confidence intervals on the test metrics, paired bootstrap
                     difference XGBoost vs Random Forest, and McNemar tests (is "best" really better?).
2. Calibration     - can the shown probabilities be trusted? Brier score, reliability curves, observed
                     churn rate per risk band, and an isotonic-calibrated XGBoost for comparison.
3. Business view   - cumulative gains / lift (how many churners are in the top x% of scores) and an
                     expected-cost threshold under stated, assumed costs.
4. Learning curve  - would more data help? (5-fold CV on the training set)
5. Group ablation  - drop one proposal feature group at a time (5-fold CV on the training set).
6. SMOTE           - class weights vs SMOTE oversampling inside the CV pipeline (training set only).
7. Ensemble        - soft-voting RF + XGBoost + KNN, threshold from out-of-fold predictions.
8. Neural network  - a small multilayer perceptron (MLPClassifier), tuned with 5-fold CV on the training
                     set, threshold from out-of-fold predictions, compared with XGBoost (CI + McNemar).

Decisions (thresholds, calibration, which variant is better) are always made on the TRAINING set with
cross-validation. Test-set numbers for new variants are reported for information only and were not
used to choose anything.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate, learning_curve
from sklearn.neural_network import MLPClassifier

from src import config
from src.data import get_xy, load_split
from src.evaluate import PLOT_ORDER, choose_threshold, compute_metrics, model_color
from src.explain import DEFAULT_RISK_BANDS
from src.features import FeatureEngineer
from src.pipeline import LabelNormalizer, build_pipeline, build_preprocessor
from src.plot_style import CHURN, MODEL_COLORS, NEUTRAL, STAY, TEXT, TEXT_2, save
from src.train import CV, FeatureSetup, model_specs

OUT_DIR = config.REPORTS_DIR / "experiments"
N_BOOT = 2000
COST_RATIOS = [3, 5, 10, 20]  # ASSUMED: cost of losing a churner / cost of one retention offer
MAIN_RATIO = 10
EXTRA_COLORS = {"Soft-voting ensemble": MODEL_COLORS[6], "XGBoost (isotonic-calibrated)": MODEL_COLORS[7]}


def _color(name: str) -> str:
    return EXTRA_COLORS.get(name, model_color(name))


# ------------------------------------------------------------------ rebuild the tuned models
def load_context() -> dict:
    """Train/test data, the feature setup and every tuned model refitted with its saved parameters."""
    train_df, test_df = load_split()
    X_tr, y_tr = get_xy(train_df)
    X_te, y_te = get_xy(test_df)
    meta = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
    best = json.loads((config.REPORTS_DIR / "best_params.json").read_text(encoding="utf-8"))
    setup = FeatureSetup(meta["engineered_features"], meta["missing_indicators"])
    specs = model_specs(int((y_tr == 0).sum()), int(y_tr.sum()))

    models, proba, thresholds = {}, {}, {}
    for name in PLOT_ORDER:
        est, _ = specs[name]
        pipe = setup.pipeline(clone(est)).set_params(**{f"model__{k}": v for k, v in best[name]["params"].items()})
        pipe.fit(X_tr, y_tr)
        models[name], thresholds[name] = pipe, best[name]["threshold"]
        proba[name] = pipe.predict_proba(X_te)[:, 1]

    # sanity check: the refitted models must reproduce the saved comparison table exactly
    saved = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv", index_col=0)
    for name in PLOT_ORDER:
        f1 = compute_metrics(y_te, proba[name], thresholds[name])["f1"]
        assert abs(f1 - saved.loc[name, "f1"]) < 1e-3, f"{name}: refit F1 {f1:.4f} != saved {saved.loc[name, 'f1']}"
    return {"X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": np.asarray(y_te), "setup": setup, "specs": specs,
            "best_params": best, "models": models, "proba": proba, "thresholds": thresholds,
            "best_name": meta["model_name"]}


# ------------------------------------------------------------------ 1. uncertainty
def _metric_fns():
    return {
        "precision": lambda y, p, t: precision_score(y, p >= t, zero_division=0),
        "recall": lambda y, p, t: recall_score(y, p >= t, zero_division=0),
        "f1": lambda y, p, t: f1_score(y, p >= t, zero_division=0),
        "roc_auc": lambda y, p, t: roc_auc_score(y, p),
    }


def bootstrap_indices(y: np.ndarray, n_boot: int = N_BOOT, seed: int = config.RANDOM_STATE) -> np.ndarray:
    """Resample the test set with replacement, stratified so every sample keeps 168 churners."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.array([np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)])


def bootstrap_ci(ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """95% percentile intervals per model, and paired differences best model minus each other model."""
    y, idx, fns = ctx["y_te"], bootstrap_indices(ctx["y_te"]), _metric_fns()
    samples = {n: {m: np.array([f(y[i], ctx["proba"][n][i], ctx["thresholds"][n]) for i in idx]) for m, f in fns.items()}
               for n in PLOT_ORDER}
    rows = []
    for n in PLOT_ORDER:
        for m, f in fns.items():
            s = samples[n][m]
            rows.append({"model": n, "metric": m, "estimate": f(y, ctx["proba"][n], ctx["thresholds"][n]),
                         "ci_low": np.percentile(s, 2.5), "ci_high": np.percentile(s, 97.5)})
    ci = pd.DataFrame(rows)

    best, diffs = ctx["best_name"], []
    for n in PLOT_ORDER:
        if n == best:
            continue
        for m in ("f1", "roc_auc"):
            d = samples[best][m] - samples[n][m]
            diffs.append({"comparison": f"{best} - {n}", "metric": m, "mean_diff": d.mean(),
                          "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                          "share_best_wins": (d > 0).mean()})
    return ci, pd.DataFrame(diffs)


def mcnemar_tests(ctx: dict) -> pd.DataFrame:
    """Exact McNemar test: do two models make different numbers of mistakes on the same customers?"""
    y, best = ctx["y_te"], ctx["best_name"]
    right_best = (ctx["proba"][best] >= ctx["thresholds"][best]).astype(int) == y
    rows = []
    for n in PLOT_ORDER:
        if n == best:
            continue
        right_other = (ctx["proba"][n] >= ctx["thresholds"][n]).astype(int) == y
        b = int((right_best & ~right_other).sum())  # only the best model is right
        c = int((~right_best & right_other).sum())  # only the other model is right
        p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        rows.append({"comparison": f"{best} vs {n}", "only_best_right": b, "only_other_right": c,
                     "p_value": p, "significant_at_0.05": p < 0.05})
    return pd.DataFrame(rows)


def plot_ci(ci: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, m in zip(axes, ["recall", "precision", "f1", "roc_auc"]):
        sub = ci[ci["metric"] == m].set_index("model").loc[PLOT_ORDER[::-1]]
        for i, (n, r) in enumerate(sub.iterrows()):
            ax.plot([r.ci_low, r.ci_high], [i, i], color=_color(n), linewidth=2.5, solid_capstyle="round")
            ax.plot(r.estimate, i, "o", color=_color(n), markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.set_yticks(range(len(sub)), sub.index)
        ax.set_title({"roc_auc": "ROC-AUC", "f1": "F1"}.get(m, m.capitalize()), fontsize=10)
        ax.grid(axis="x", visible=True)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Test-set metrics with 95% bootstrap confidence intervals (2,000 resamples)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    save(fig, "exp_bootstrap_ci")
    return fig


# ------------------------------------------------------------------ 2. calibration
def calibration_analysis(ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Brier scores, an isotonic-calibrated version of the best model, and churn rate per risk band."""
    best, X_tr, y_tr, y = ctx["best_name"], ctx["X_tr"], ctx["y_tr"], ctx["y_te"]
    cal = CalibratedClassifierCV(clone(ctx["models"][best]), method="isotonic", cv=CV)
    oof = cross_val_predict(clone(cal), X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    cal_threshold, _ = choose_threshold(y_tr, oof)  # threshold for the calibrated model, from training folds only
    cal.fit(X_tr, y_tr)
    cal_name = f"{best} (isotonic-calibrated)"
    proba = {**ctx["proba"], cal_name: cal.predict_proba(ctx["X_te"])[:, 1]}
    thresholds = {**ctx["thresholds"], cal_name: cal_threshold}

    rows = []
    for n, p in proba.items():
        rows.append({"model": n, "brier": brier_score_loss(y, p), "mean_predicted": p.mean(), "actual_rate": y.mean(),
                     "threshold": thresholds[n], **compute_metrics(y, p, thresholds[n])})
    brier = pd.DataFrame(rows)

    band_rows = []
    for n in (best, cal_name):
        p = proba[n]
        for band, (lo, hi) in DEFAULT_RISK_BANDS.items():
            m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
            band_rows.append({"model": n, "risk_band": band.upper(), "range": f"{lo:.2f}-{hi:.2f}", "customers": int(m.sum()),
                              "churners": int(y[m].sum()), "observed_churn_rate": y[m].mean() if m.any() else np.nan,
                              "mean_predicted": p[m].mean() if m.any() else np.nan})
    return brier, pd.DataFrame(band_rows), {"name": cal_name, "proba": proba[cal_name], "threshold": cal_threshold}


def plot_calibration(ctx: dict, cal: dict, brier: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle="--", linewidth=1, label="Perfectly calibrated")
    curves = {n: ctx["proba"][n] for n in ("Logistic Regression", "Random Forest", "XGBoost")}
    curves[cal["name"]] = cal["proba"]
    b = brier.set_index("model")["brier"]
    for n, p in curves.items():
        frac, mean = calibration_curve(ctx["y_te"], p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", markersize=5, color=_color(n), label=f"{n} (Brier {b[n]:.3f})")
    ax.set_xlabel("Mean predicted churn probability (10 equal-size bins)")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration: do predicted probabilities match reality?")
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "exp_calibration")
    return fig


# ------------------------------------------------------------------ 3. business view
def gains_table(ctx: dict) -> pd.DataFrame:
    """Share of all test churners found when contacting the top x% highest-scored customers."""
    y, rows = ctx["y_te"], []
    for n in PLOT_ORDER:
        order = np.argsort(-ctx["proba"][n], kind="stable")
        captured = np.cumsum(y[order]) / y.sum()
        for pct in (5, 10, 16.55, 20, 30, 50):
            k = int(round(len(y) * pct / 100))
            rows.append({"model": n, "top_pct_contacted": pct, "customers_contacted": k,
                         "churners_captured_pct": captured[k - 1] * 100, "lift": captured[k - 1] / (pct / 100)})
    return pd.DataFrame(rows)


def plot_gains(ctx: dict) -> plt.Figure:
    y = ctx["y_te"]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    x = np.arange(1, len(y) + 1) / len(y) * 100
    for n in PLOT_ORDER:
        order = np.argsort(-ctx["proba"][n], kind="stable")
        ax.plot(x, np.cumsum(y[order]) / y.sum() * 100, color=_color(n), linewidth=1.6, label=n)
    ax.plot([0, 100], [0, 100], color=NEUTRAL, linestyle="--", linewidth=1, label="Random contact")
    rate = y.mean() * 100
    ax.plot([0, rate, 100], [0, 100, 100], color=TEXT_2, linestyle=":", linewidth=1, label="Perfect model")
    ax.set_xlabel("% of customers contacted (highest risk first)")
    ax.set_ylabel("% of all churners reached")
    ax.set_title("Cumulative gains on the test set")
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "exp_cumulative_gains")
    return fig


def expected_cost(y, proba, t, ratio) -> float:
    """Cost per customer in units of one retention offer: every contacted customer costs 1,
    every missed churner costs `ratio`. (Simplification: assumes a contacted churner is kept.)"""
    pred = proba >= t
    return (pred.sum() + ratio * ((y == 1) & ~pred).sum()) / len(y)


def cost_analysis(ctx: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Cost-minimising threshold per assumed cost ratio, chosen on out-of-fold TRAINING predictions."""
    best = ctx["best_name"]
    oof = cross_val_predict(clone(ctx["models"][best]), ctx["X_tr"], ctx["y_tr"], cv=CV,
                            method="predict_proba", n_jobs=-1)[:, 1]
    y_tr, y, p = np.asarray(ctx["y_tr"]), ctx["y_te"], ctx["proba"][best]
    grid = np.round(np.arange(0.01, 0.991, 0.01), 2)
    rows = []
    for r in COST_RATIOS:
        t = grid[np.argmin([expected_cost(y_tr, oof, g, r) for g in grid])]
        m = compute_metrics(y, p, t)
        rows.append({"cost_ratio": r, "threshold_from_train": t, "test_cost_per_customer": expected_cost(y, p, t, r),
                     "test_cost_at_deployed_threshold": expected_cost(y, p, ctx["thresholds"][best], r),
                     "test_cost_contact_nobody": r * y.mean(), "test_cost_contact_everyone": 1.0,
                     "test_recall": m["recall"], "test_precision": m["precision"],
                     "customers_contacted": m["tp"] + m["fp"]})
    return pd.DataFrame(rows), oof


def plot_cost(ctx: dict, cost: pd.DataFrame) -> plt.Figure:
    best, y, p = ctx["best_name"], ctx["y_te"], ctx["proba"][ctx["best_name"]]
    grid = np.round(np.arange(0.01, 0.991, 0.01), 2)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for r, c in zip(COST_RATIOS, [MODEL_COLORS[0], MODEL_COLORS[2], CHURN, MODEL_COLORS[6]]):
        ax.plot(grid, [expected_cost(y, p, g, r) for g in grid], color=c, linewidth=1.8, label=f"missed churner = {r}× offer")
        t = cost.set_index("cost_ratio").loc[r, "threshold_from_train"]
        ax.plot(t, expected_cost(y, p, t, r), "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    ax.axvline(ctx["thresholds"][best], color=TEXT_2, linestyle=":", linewidth=1)
    ax.text(ctx["thresholds"][best] + 0.01, 0.15, "deployed threshold", fontsize=8, color=TEXT_2, va="bottom")
    ax.set_xlabel(f"{best} decision threshold")
    ax.set_ylabel("Cost per customer (in retention offers)")
    ax.set_title("Expected cost vs threshold (assumed cost ratios)", pad=18)
    ax.text(0, 1.015, "Dots = threshold chosen on out-of-fold training predictions", transform=ax.transAxes,
            fontsize=8, color=TEXT_2, va="bottom")
    ax.grid(axis="x", visible=True)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.95))
    save(fig, "exp_cost_threshold")
    return fig


# ------------------------------------------------------------------ 4. learning curve
def learning_curve_analysis(ctx: dict) -> pd.DataFrame:
    best = ctx["best_name"]
    rows = []
    for metric in ("f1", "roc_auc"):
        sizes, tr, va = learning_curve(clone(ctx["models"][best]), ctx["X_tr"], ctx["y_tr"], cv=CV, scoring=metric,
                                       train_sizes=np.linspace(0.1, 1.0, 8), shuffle=True,
                                       random_state=config.RANDOM_STATE, n_jobs=-1)
        for s, a, b in zip(sizes, tr, va):
            rows.append({"metric": metric, "train_size": int(s), "train_mean": a.mean(), "train_std": a.std(),
                         "cv_mean": b.mean(), "cv_std": b.std()})
    return pd.DataFrame(rows)


def plot_learning_curve(lc: pd.DataFrame, best: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m in zip(axes, ["f1", "roc_auc"]):
        d = lc[lc["metric"] == m]
        for col, color, label in (("train", NEUTRAL, "Training score"), ("cv", CHURN, "Cross-validation score")):
            ax.plot(d.train_size, d[f"{col}_mean"], marker="o", markersize=5, color=color, label=label)
            ax.fill_between(d.train_size, d[f"{col}_mean"] - d[f"{col}_std"], d[f"{col}_mean"] + d[f"{col}_std"],
                            color=color, alpha=0.15, linewidth=0)
        ax.set_xlabel("Training customers used")
        ax.set_title(f"{best} learning curve — {'F1' if m == 'f1' else 'ROC-AUC'}", fontsize=10)
        ax.grid(axis="x", visible=True)
        ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "exp_learning_curve")
    return fig


# ------------------------------------------------------------------ 5. feature-group ablation
OTHER_GROUP = [c for c in config.FEATURE_COLS if c not in sum(config.FEATURE_GROUPS.values(), [])]
ENGINEERED_INPUTS = {"IsNewCustomer": ["Tenure"], "OrderedInLastDay": ["DaySinceLastOrder"],
                     "CashbackPerOrder": ["CashbackAmount", "OrderCount"], "CouponsPerOrder": ["CouponUsed", "OrderCount"],
                     "ComplainAndNew": ["Complain", "Tenure"]}


def ablation_pipeline(ctx: dict, dropped: list[str]):
    """The best model's pipeline without the dropped columns (and without features built from them)."""
    setup = ctx["setup"]
    eng = [f for f in setup.engineered if not set(ENGINEERED_INPUTS[f]) & set(dropped)]
    num = [c for c in config.NUMERIC_COLS if c not in dropped] + eng
    cat = [c for c in config.CATEGORICAL_COLS if c not in dropped]
    model = clone(ctx["models"][ctx["best_name"]][-1])
    return build_pipeline(model, FeatureEngineer(eng) if eng else None, num, cat, setup.missing_indicator)


def group_ablation(ctx: dict) -> pd.DataFrame:
    groups = {"full model": [], **{f"without {g}": cols for g, cols in config.FEATURE_GROUPS.items()},
              "without Other (6 columns)": OTHER_GROUP, "without Tenure only": ["Tenure"], "without Complain only": ["Complain"]}
    rows = []
    for label, cols in groups.items():
        res = cross_validate(ablation_pipeline(ctx, cols), ctx["X_tr"], ctx["y_tr"], cv=CV,
                             scoring=["f1", "roc_auc", "recall"], n_jobs=-1)
        rows.append({"setting": label, "dropped_columns": ", ".join(cols) or "-",
                     **{f"cv_{m}": res[f"test_{m}"].mean() for m in ("f1", "roc_auc", "recall")},
                     "cv_f1_std": res["test_f1"].std()})
    df = pd.DataFrame(rows)
    df["f1_drop_vs_full"] = df["cv_f1"].iloc[0] - df["cv_f1"]
    return df


def plot_ablation(abl: pd.DataFrame) -> plt.Figure:
    d = abl.iloc[1:].sort_values("f1_drop_vs_full")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.barh(d["setting"], d["f1_drop_vs_full"], color=[CHURN if v > 0 else STAY for v in d["f1_drop_vs_full"]], height=0.6)
    for i, v in enumerate(d["f1_drop_vs_full"]):
        ax.text(v + (0.002 if v >= 0 else -0.002), i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xlabel("Drop in 5-fold CV F1 vs the full model (higher = group matters more)")
    ax.set_title("Feature-group ablation (training set, XGBoost)")
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    save(fig, "exp_group_ablation")
    return fig


# ------------------------------------------------------------------ 6. SMOTE vs class weights
def smote_comparison(ctx: dict) -> pd.DataFrame:
    """Class weights vs SMOTE for LR and XGBoost. SMOTE sits inside the pipeline, so it only ever sees
    the training folds (oversampling before splitting would leak synthetic copies into validation)."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    setup, rows = ctx["setup"], []
    for name in ("Logistic Regression", "XGBoost"):
        weighted = ctx["models"][name]
        model = clone(weighted[-1])
        model.set_params(**({"class_weight": None} if name == "Logistic Regression" else {"scale_pos_weight": 1}))
        steps = [("normalize", LabelNormalizer())]
        if setup.engineered:
            steps.append(("features", FeatureEngineer(setup.engineered)))
        steps += [("preprocess", build_preprocessor(config.NUMERIC_COLS + setup.engineered, None, setup.missing_indicator)),
                  ("smote", SMOTE(random_state=config.RANDOM_STATE)), ("model", model)]
        for label, pipe in (("class weights", clone(weighted)), ("SMOTE (no weights)", ImbPipeline(steps))):
            res = cross_validate(pipe, ctx["X_tr"], ctx["y_tr"], cv=CV, scoring=["f1", "roc_auc", "recall", "precision"], n_jobs=-1)
            rows.append({"model": name, "imbalance_handling": label,
                         **{f"cv_{m}": res[f"test_{m}"].mean() for m in ("recall", "precision", "f1", "roc_auc")},
                         "cv_f1_std": res["test_f1"].std()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 7. soft-voting ensemble
def ensemble_analysis(ctx: dict) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Average the probabilities of the tuned RF, XGBoost and KNN (shared preprocessing)."""
    members = [(n.split()[0].lower(), clone(ctx["models"][n][-1])) for n in ("Random Forest", "XGBoost", "KNN")]
    pipe = clone(ctx["models"][ctx["best_name"]])
    pipe.steps[-1] = ("model", VotingClassifier(members, voting="soft", n_jobs=1))
    oof = cross_val_predict(clone(pipe), ctx["X_tr"], ctx["y_tr"], cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    t, info = choose_threshold(ctx["y_tr"], oof)
    pipe.fit(ctx["X_tr"], ctx["y_tr"])
    p = pipe.predict_proba(ctx["X_te"])[:, 1]
    oof_x = cross_val_predict(clone(ctx["models"][ctx["best_name"]]), ctx["X_tr"], ctx["y_tr"], cv=CV,
                              method="predict_proba", n_jobs=-1)[:, 1]
    rows = []
    for name, o, tp, test_p in (("Soft-voting ensemble", oof, t, p),
                                (ctx["best_name"], oof_x, ctx["thresholds"][ctx["best_name"]], ctx["proba"][ctx["best_name"]])):
        cvm = compute_metrics(ctx["y_tr"], o, tp)
        tm = compute_metrics(ctx["y_te"], test_p, tp)
        rows.append({"model": name, "threshold": tp, "oof_recall": cvm["recall"], "oof_f1": cvm["f1"], "oof_roc_auc": cvm["roc_auc"],
                     "test_recall (info only)": tm["recall"], "test_precision (info only)": tm["precision"],
                     "test_f1 (info only)": tm["f1"], "test_roc_auc (info only)": tm["roc_auc"]})
    return pd.DataFrame(rows), p, t


# ------------------------------------------------------------------ 8. neural network
# Small grid on purpose: 4,058 rows cannot support a big network. MLPClassifier has no class weights,
# so (like KNN) the class imbalance is handled by the threshold chosen on out-of-fold predictions.
MLP_GRID = {"model__hidden_layer_sizes": [(16,), (32,), (64,), (128,), (32, 16), (64, 32), (128, 64)],
            "model__alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]}


def mlp_model() -> MLPClassifier:
    return MLPClassifier(activation="relu", solver="adam", early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=20, max_iter=1000, random_state=config.RANDOM_STATE)


def neural_network_analysis(ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Tune an MLP on the training set (5-fold CV, F1), pick its threshold on out-of-fold predictions,
    then compare it with the chosen model on the same test set: metrics, 95% bootstrap CI and McNemar."""
    search = GridSearchCV(ctx["setup"].pipeline(mlp_model()), MLP_GRID, scoring="f1", cv=CV, n_jobs=-1)
    search.fit(ctx["X_tr"], ctx["y_tr"])
    pipe = search.best_estimator_
    oof = cross_val_predict(clone(pipe), ctx["X_tr"], ctx["y_tr"], cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    t, _ = choose_threshold(ctx["y_tr"], oof)
    p = pipe.predict_proba(ctx["X_te"])[:, 1]

    best = ctx["best_name"]
    oof_best = cross_val_predict(clone(ctx["models"][best]), ctx["X_tr"], ctx["y_tr"], cv=CV,
                                 method="predict_proba", n_jobs=-1)[:, 1]
    y, idx, fns = ctx["y_te"], bootstrap_indices(ctx["y_te"]), _metric_fns()
    rows = []
    for name, o, tp, test_p in (("Neural network (MLP)", oof, t, p),
                                (best, oof_best, ctx["thresholds"][best], ctx["proba"][best])):
        cvm, tm = compute_metrics(ctx["y_tr"], o, tp), compute_metrics(y, test_p, tp)
        row = {"model": name, "threshold": tp, "oof_recall": cvm["recall"], "oof_f1": cvm["f1"],
               "oof_roc_auc": cvm["roc_auc"], "test_accuracy": tm["accuracy"], "test_precision": tm["precision"],
               "test_recall": tm["recall"], "test_f1": tm["f1"], "test_roc_auc": tm["roc_auc"]}
        for m in ("f1", "roc_auc"):
            s_ = np.array([fns[m](y[i], test_p[i], tp) for i in idx])
            row[f"test_{m}_ci_low"], row[f"test_{m}_ci_high"] = np.percentile(s_, 2.5), np.percentile(s_, 97.5)
        rows.append(row)

    right_best = (ctx["proba"][best] >= ctx["thresholds"][best]).astype(int) == y
    right_mlp = (p >= t).astype(int) == y
    b, c = int((right_best & ~right_mlp).sum()), int((~right_best & right_mlp).sum())
    pval = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    params = {k.replace("model__", ""): (list(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()}
    mc = pd.DataFrame([{"comparison": f"{best} vs Neural network (MLP)", "only_best_right": b,
                        "only_mlp_right": c, "p_value": pval, "significant_at_0.05": pval < 0.05}])
    info = {"best_params": params, "cv_f1_of_best_params": search.best_score_, "threshold": t,
            "n_iter": int(pipe[-1].n_iter_)}
    return pd.DataFrame(rows), mc, info


# ------------------------------------------------------------------ run everything
def main() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Rebuilding tuned models from reports/best_params.json ...")
    ctx = load_context()
    print("  refitted models reproduce reports/model_comparison.csv")
    out = {}

    def save_csv(df: pd.DataFrame, name: str) -> None:
        df.round(4).to_csv(OUT_DIR / f"{name}.csv", index=False)
        out[name] = df

    print("[1/8] Bootstrap confidence intervals + McNemar tests")
    ci, diffs = bootstrap_ci(ctx)
    save_csv(ci, "bootstrap_ci")
    save_csv(diffs, "bootstrap_paired_differences")
    save_csv(mcnemar_tests(ctx), "mcnemar_tests")
    plot_ci(ci)
    print(diffs.round(3).to_string(index=False))
    print(out["mcnemar_tests"].round(4).to_string(index=False))

    print("[2/8] Calibration")
    brier, bands, cal = calibration_analysis(ctx)
    save_csv(brier, "calibration_brier")
    save_csv(bands, "calibration_risk_bands")
    plot_calibration(ctx, cal, brier)
    print(brier[["model", "brier", "mean_predicted", "threshold", "recall", "precision", "f1", "roc_auc"]].round(3).to_string(index=False))
    print(bands.round(3).to_string(index=False))

    print("[3/8] Cumulative gains and expected cost")
    save_csv(gains_table(ctx), "cumulative_gains")
    plot_gains(ctx)
    cost, _ = cost_analysis(ctx)
    save_csv(cost, "cost_thresholds")
    plot_cost(ctx, cost)
    print(out["cumulative_gains"].query("top_pct_contacted in (10, 20)").round(1).to_string(index=False))
    print(cost.round(3).to_string(index=False))

    print("[4/8] Learning curve")
    lc = learning_curve_analysis(ctx)
    save_csv(lc, "learning_curve")
    plot_learning_curve(lc, ctx["best_name"])
    print(lc.round(3).to_string(index=False))

    print("[5/8] Feature-group ablation")
    abl = group_ablation(ctx)
    save_csv(abl, "group_ablation")
    plot_ablation(abl)
    print(abl.drop(columns="dropped_columns").round(4).to_string(index=False))

    print("[6/8] SMOTE vs class weights")
    save_csv(smote_comparison(ctx), "smote_vs_class_weights")
    print(out["smote_vs_class_weights"].round(4).to_string(index=False))

    print("[7/8] Soft-voting ensemble")
    ens, _, _ = ensemble_analysis(ctx)
    save_csv(ens, "ensemble")
    print(ens.round(4).to_string(index=False))

    print("[8/8] Neural network (MLP)")
    nn, nn_mc, nn_info = neural_network_analysis(ctx)
    save_csv(nn, "neural_network")
    save_csv(nn_mc, "neural_network_mcnemar")
    (OUT_DIR / "neural_network_params.json").write_text(json.dumps(nn_info, indent=2, default=float), encoding="utf-8")
    print(nn_info)
    print(nn.round(4).to_string(index=False))
    print(nn_mc.round(4).to_string(index=False))
    plt.close("all")
    print(f"\nSaved tables to {OUT_DIR.relative_to(config.ROOT_DIR)} and figures exp_*.png to reports/figures")
    return out


if __name__ == "__main__":
    main()
