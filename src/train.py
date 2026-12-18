"""Train, tune and compare all models (Step 5), then evaluate on the test set (Step 6).

    python -m src.train

1. Feature experiment (training set, 5-fold CV): do missing-value indicators and each
   engineered feature help? Keep only what helps.
2. Tune 5 models + a Dummy floor with GridSearchCV (5-fold stratified, scoring = F1) on the training set.
3. Pick each model's decision threshold on out-of-fold training predictions (max F1 with recall >= 0.80).
4. Score every model ONCE on the identical held-out test set and save the comparison table.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime

import joblib

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config
from src.data import clean_labels, get_xy, load_split
from src.evaluate import choose_threshold, compare_cv_table, comparison_table, compute_metrics, select_best
from src.explain import DEFAULT_RISK_BANDS
from src.features import ALL_ENGINEERED, FeatureEngineer
from src.pipeline import build_pipeline

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
SCORING = {"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc", "accuracy": "accuracy"}
MIN_GAIN = 0.001  # an engineered feature / indicator must raise mean CV ROC-AUC by at least this to be kept


@dataclass
class FeatureSetup:
    """Which optional preprocessing pieces are switched on."""

    engineered: list[str] = field(default_factory=list)
    missing_indicator: bool = False

    def pipeline(self, model: BaseEstimator, categorical_cols: list[str] | None = None):
        fe = FeatureEngineer(self.engineered) if self.engineered else None
        return build_pipeline(
            model,
            feature_engineer=fe,
            numeric_cols=config.NUMERIC_COLS + self.engineered,
            categorical_cols=categorical_cols,
            add_missing_indicator=self.missing_indicator,
        )


def model_specs(n_neg: int, n_pos: int) -> dict[str, tuple[BaseEstimator, dict]]:
    """The 5 proposal models (+ Dummy) with their imbalance handling and light tuning grids."""
    rs = config.RANDOM_STATE
    return {
        "Dummy (majority)": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=rs),
            {"model__C": [0.01, 0.1, 1, 10]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=rs),
            {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 5, 20]},
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=rs, n_jobs=-1),
            {"model__n_estimators": [200, 400], "model__max_depth": [None, 10, 20]},
        ),
        "KNN": (
            KNeighborsClassifier(),  # no class weights in KNN: imbalance handled by threshold tuning
            {"model__n_neighbors": [3, 5, 11, 21], "model__weights": ["uniform", "distance"]},
        ),
        "XGBoost": (
            XGBClassifier(
                eval_metric="logloss",
                scale_pos_weight=n_neg / n_pos,  # weight churners by the train class ratio
                random_state=rs,
                n_jobs=-1,
                tree_method="hist",
            ),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [3, 5, 7],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
    }


# ------------------------------------------------------------------ step 1: feature experiment
def _cv_auc(setup: FeatureSetup, X, y, probes: dict[str, BaseEstimator]) -> dict[str, float]:
    """Mean 5-fold CV ROC-AUC and F1 of each probe model with this feature setup."""
    out = {}
    for name, model in probes.items():
        res = cross_validate(setup.pipeline(clone(model)), X, y, cv=CV, scoring=["roc_auc", "f1"], n_jobs=-1)
        out[f"{name} roc_auc"] = res["test_roc_auc"].mean()
        out[f"{name} f1"] = res["test_f1"].mean()
    out["mean roc_auc"] = float(np.mean([v for k, v in out.items() if k.endswith("roc_auc")]))
    return out


def feature_experiment(X, y, specs) -> tuple[FeatureSetup, pd.DataFrame]:
    """Decide missing indicators + engineered features with CV on the training set only.

    Probe models: Logistic Regression (linear) and XGBoost (trees), default settings, so the
    decision isn't tuned to one model family.
    """
    probes = {"LR": specs["Logistic Regression"][0], "XGB": specs["XGBoost"][0]}
    rows = []

    def run(label: str, setup: FeatureSetup) -> float:
        r = _cv_auc(setup, X, y, probes)
        rows.append({"experiment": label, **{k: round(v, 4) for k, v in r.items()}})
        print(f"  {label:45s} mean CV ROC-AUC {r['mean roc_auc']:.4f}")
        return r["mean roc_auc"]

    base = run("baseline (no extras)", FeatureSetup())
    with_ind = run("+ missing-value indicators", FeatureSetup(missing_indicator=True))
    use_ind = with_ind - base >= MIN_GAIN
    ref = max(base, with_ind) if use_ind else base

    kept = []
    for feat in ALL_ENGINEERED:
        score = run(f"+ {feat}", FeatureSetup([feat], use_ind))
        if score - ref >= MIN_GAIN:
            kept.append(feat)

    final = FeatureSetup(kept, use_ind)
    if kept:
        combined = run(f"final: {', '.join(kept)}" + (" + indicators" if use_ind else ""), final)
        if combined - ref < MIN_GAIN:  # individually helpful but not together -> keep it simple
            final = FeatureSetup([], use_ind)
    return final, pd.DataFrame(rows)


# ------------------------------------------------------------------ steps 2-4
@dataclass
class TrainedModel:
    name: str
    pipeline: object
    best_params: dict
    threshold: float
    threshold_info: dict
    cv: dict
    test_proba: np.ndarray


def tune_and_threshold(name, model, grid, setup, X, y) -> TrainedModel:
    """GridSearchCV on the training set, then a threshold from out-of-fold training predictions."""
    search = GridSearchCV(setup.pipeline(model), grid or {}, scoring=SCORING, refit="f1", cv=CV, n_jobs=-1)
    search.fit(X, y)
    i = search.best_index_
    cv = {m: (search.cv_results_[f"mean_test_{m}"][i], search.cv_results_[f"std_test_{m}"][i]) for m in SCORING}

    oof = cross_val_predict(clone(search.best_estimator_), X, y, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    if name.startswith("Dummy"):
        threshold, info = 0.5, {"oof_recall": 0.0, "oof_f1": 0.0, "met_min_recall": False}
    else:
        threshold, info = choose_threshold(y, oof)
    params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return TrainedModel(name, search.best_estimator_, params, threshold, info, cv, np.array([]))


def run_training() -> dict:
    """Run the full experiment. Returns everything later steps need (models, tables, setup)."""
    t0 = time.time()
    train_df, test_df = load_split()
    X_train, y_train = get_xy(train_df)
    X_test, y_test = get_xy(test_df)
    n_pos, n_neg = int(y_train.sum()), int((y_train == 0).sum())
    print(f"Train {len(X_train):,} rows ({n_pos} churn) | Test {len(X_test):,} rows ({int(y_test.sum())} churn)")
    specs = model_specs(n_neg, n_pos)

    print("\n[1/4] Feature experiment (5-fold CV on train)")
    setup, feat_table = feature_experiment(X_train, y_train, specs)
    print(f"  -> engineered features kept: {setup.engineered or 'none'}; missing indicators: {setup.missing_indicator}")

    print("\n[2/4] Tuning models (GridSearchCV, 5-fold, scoring=F1) + [3/4] threshold on out-of-fold predictions")
    trained: dict[str, TrainedModel] = {}
    for name, (model, grid) in specs.items():
        tm = tune_and_threshold(name, model, grid, setup, X_train, y_train)
        trained[name] = tm
        print(f"  {name:20s} CV F1 {tm.cv['f1'][0]:.3f}±{tm.cv['f1'][1]:.3f}  CV AUC {tm.cv['roc_auc'][0]:.3f}  "
              f"threshold {tm.threshold:.2f}  params {tm.best_params}")

    print("\n[4/4] Scoring every model once on the held-out test set")
    tuned, default = {}, {}
    for name, tm in trained.items():
        tm.test_proba = tm.pipeline.predict_proba(X_test)[:, 1]
        tuned[name] = {"threshold": tm.threshold, **compute_metrics(y_test, tm.test_proba, tm.threshold)}
        default[name] = {"threshold": 0.5, **compute_metrics(y_test, tm.test_proba, 0.5)}
    table = comparison_table(tuned)
    table_default = comparison_table(default)
    best_name, reason = select_best(table)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(config.REPORTS_DIR / "model_comparison.csv")
    table_default.round(4).to_csv(config.REPORTS_DIR / "model_comparison_threshold_0.5.csv")
    compare_cv_table(trained).to_csv(config.REPORTS_DIR / "cv_results.csv")
    feat_table.to_csv(config.REPORTS_DIR / "feature_experiments.csv", index=False)
    with open(config.REPORTS_DIR / "best_params.json", "w") as f:
        json.dump({n: {"params": tm.best_params, "threshold": tm.threshold, **tm.threshold_info}
                   for n, tm in trained.items()}, f, indent=2, default=str)

    show = table[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "tp", "fn", "fp", "tn"]]
    print("\nTest-set comparison (tuned thresholds), sorted by Recall -> F1 -> ROC-AUC:")
    print(show.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nBest model: {best_name} ({reason})")
    print(f"Finished in {time.time() - t0:.0f}s")

    return {
        "trained": trained,
        "table": table,
        "table_default": table_default,
        "best_name": best_name,
        "reason": reason,
        "setup": setup,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "test_df": test_df,
    }


# ------------------------------------------------------------------ step 6-7: evaluate, explain, save
def fairness_check(res: dict) -> pd.DataFrame:
    """Does dropping Gender and MaritalStatus change performance? And is recall similar across groups?"""
    best = res["trained"][res["best_name"]]
    model = clone(best.pipeline[-1])
    pipe = res["setup"].pipeline(model, categorical_cols=[c for c in config.CATEGORICAL_COLS
                                                          if c not in ("Gender", "MaritalStatus")])
    pipe.fit(res["X_train"], res["y_train"])
    proba = pipe.predict_proba(res["X_test"])[:, 1]
    rows = [
        {"check": "with Gender + MaritalStatus (chosen model)", "group": "all",
         **compute_metrics(res["y_test"], best.test_proba, best.threshold)},
        {"check": "without Gender + MaritalStatus", "group": "all",
         **compute_metrics(res["y_test"], proba, best.threshold)},
    ]
    for col in ("Gender", "MaritalStatus"):
        groups = clean_labels(res["X_test"])[col]
        for g in sorted(groups.unique()):
            m = (groups == g).values
            rows.append({"check": f"chosen model, by {col}", "group": f"{g} (n={m.sum()}, churners={int(res['y_test'][m].sum())})",
                         **compute_metrics(res["y_test"][m], best.test_proba[m], best.threshold)})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(config.REPORTS_DIR / "fairness_check.csv", index=False)
    return df


def build_metadata(res: dict, ranking: pd.DataFrame) -> dict:
    """Everything the API and web form need, computed from the TRAINING data."""
    import sklearn
    import xgboost

    best = res["trained"][res["best_name"]]
    Xc = clean_labels(res["X_train"])
    numeric_ranges = {
        c: {"min": float(Xc[c].min()), "max": float(Xc[c].max()), "median": float(Xc[c].median()),
            "integer": bool((Xc[c].dropna() % 1 == 0).all())}
        for c in config.NUMERIC_COLS
    }
    cat_values = {c: sorted(Xc[c].dropna().unique().tolist()) for c in config.CATEGORICAL_COLS}
    metrics = res["table"].loc[res["best_name"]]
    return {
        "project": "CSE440 · Customer Churn Prediction",
        "model_name": res["best_name"],
        "selection_reason": res["reason"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "threshold": best.threshold,
        "threshold_info": best.threshold_info,
        "risk_bands": DEFAULT_RISK_BANDS,
        "best_params": best.best_params,
        "test_metrics": {k: round(float(metrics[k]), 4) for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]},
        "confusion_matrix": {k: int(metrics[k]) for k in ["tp", "tn", "fp", "fn"]},
        "cv_metrics": {m: {"mean": round(float(v[0]), 4), "std": round(float(v[1]), 4)} for m, v in best.cv.items()},
        "comparison": res["table"].round(4).reset_index().to_dict(orient="records"),
        "feature_columns": config.FEATURE_COLS,
        "numeric_columns": config.NUMERIC_COLS,
        "categorical_columns": config.CATEGORICAL_COLS,
        "engineered_features": res["setup"].engineered,
        "missing_indicators": res["setup"].missing_indicator,
        "numeric_ranges": numeric_ranges,
        "categorical_values": cat_values,
        "label_aliases": config.LABEL_MAPS,
        "feature_groups": config.FEATURE_GROUPS,
        "global_importance": ranking.head(15).round(4).to_dict(orient="records"),
        "n_train": int(len(res["X_train"])),
        "n_test": int(len(res["X_test"])),
        "random_state": config.RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "pandas_version": pd.__version__,
    }


def _median_row(df: pd.DataFrame) -> pd.Series:
    """The row whose probability is the group's median (a typical case, deterministic)."""
    ordered = df.sort_values(["proba", config.ID_COL])
    return ordered.iloc[len(ordered) // 2]


def pick_examples(res: dict) -> dict:
    """Two real test-set customers for the demo buttons: a churner predicted HIGH and a loyal one predicted LOW."""
    best = res["trained"][res["best_name"]]
    df = res["test_df"].copy()
    df["proba"] = best.test_proba
    high = df[(df[config.TARGET] == 1) & (df["proba"] >= DEFAULT_RISK_BANDS["high"][0])]
    # prefer a textbook case (new customer with a complaint) if the model is confident about one
    textbook = high[(high["Complain"] == 1) & (high["Tenure"] <= 2)]
    high_row = _median_row(textbook if len(textbook) else high)
    low = df[(df[config.TARGET] == 0) & (df["proba"] < DEFAULT_RISK_BANDS["low"][1]) & df[config.FEATURE_COLS].notna().all(axis=1)]
    low_row = _median_row(low[(low["Tenure"] >= 6) & (low["Complain"] == 0)])  # a typical loyal customer, not the most extreme one

    def as_request(r: pd.Series) -> dict:
        out = {"CustomerID": int(r[config.ID_COL])}
        for c in config.FEATURE_COLS:
            v = r[c]
            out[c] = None if pd.isna(v) else (v if isinstance(v, str) else (int(v) if float(v).is_integer() else float(v)))
        return out

    return {
        "high_risk": {"description": "Real test-set customer who churned", "actual_churn": 1,
                      "model_probability": round(float(high_row["proba"]), 4), "customer": as_request(high_row)},
        "loyal": {"description": "Real test-set customer who stayed", "actual_churn": 0,
                  "model_probability": round(float(low_row["proba"]), 4), "customer": as_request(low_row)},
    }


def finalize(res: dict) -> dict:
    """Plots, feature ranking, fairness check, and the saved model + metadata."""
    import matplotlib.pyplot as plt
    from src import evaluate as ev

    best_name = res["best_name"]
    best = res["trained"][best_name]
    print("\n[5] Evaluation plots")
    ev.plot_confusion_matrices(res["table"])
    ev.plot_roc_curves(res["trained"], res["y_test"])
    ev.plot_pr_curve(best_name, best.test_proba, res["y_test"], best.threshold)
    ev.plot_metric_comparison(res["table"])
    plt.close("all")

    print("[6] Feature ranking (built-in, permutation, SHAP, LR coefficients)")
    imps = ev.plot_model_importances(res["trained"])
    perm = ev.permutation_ranking(best.pipeline, res["X_test"], res["y_test"])
    ev.plot_permutation(perm, best_name)
    ev.plot_lr_coefficients(res["trained"]["Logistic Regression"].pipeline)
    _, _, shap_rank = ev.shap_summary(best.pipeline, res["X_test"], best_name)
    plt.close("all")
    ranking = (perm.set_index("feature")[["mean_auc_drop"]].rename(columns={"mean_auc_drop": "permutation_auc_drop"})
               .join(shap_rank.rename("mean_abs_shap"), how="outer")
               .join(imps["XGBoost"].rename("xgb_importance"), how="outer")
               .join(imps["Random Forest"].rename("rf_importance"), how="outer")
               .sort_values("permutation_auc_drop", ascending=False))
    ranking.index.name = "feature"
    ranking.round(4).to_csv(config.REPORTS_DIR / "feature_ranking.csv")
    print(ranking.head(10).round(3).to_string())

    print("[7] Fairness check")
    fair = fairness_check(res)
    print(fair[["check", "group", "recall", "f1", "roc_auc"]].round(3).to_string(index=False))

    print("[8] Saving model, metadata and demo examples")
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best.pipeline, config.MODEL_FILE)
    ranking_records = ranking.reset_index()[["feature", "permutation_auc_drop", "mean_abs_shap"]]
    meta = build_metadata(res, ranking_records)
    config.METADATA_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    examples = pick_examples(res)
    examples_path = config.ROOT_DIR / "app" / "static" / "examples.json"
    examples_path.parent.mkdir(parents=True, exist_ok=True)
    examples_path.write_text(json.dumps(examples, indent=2), encoding="utf-8")
    print(f"  saved {config.MODEL_FILE.relative_to(config.ROOT_DIR)} and {config.METADATA_FILE.relative_to(config.ROOT_DIR)}")
    print(f"  demo examples: high-risk p={examples['high_risk']['model_probability']}, loyal p={examples['loyal']['model_probability']}")
    res.update({"ranking": ranking, "fairness": fair, "metadata": meta, "permutation": perm})
    return res


def main() -> dict:
    res = finalize(run_training())
    from src import quick_model  # local import: quick_model imports from this module

    print("\n[9] Quick model (key fields only)")
    res["quick_model"] = quick_model.main()
    return res


if __name__ == "__main__":
    main()
