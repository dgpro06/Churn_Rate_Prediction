"""Quick model: the same XGBoost set-up, trained on only the most important customer fields.

    python -m src.quick_model          (also run at the end of `python -m src.train`)

Why: the full model needs 18 fields. Filling most of them with the training median works for the odd
missing value, but not for half a form (on the test set, recall fell to 0.64 with only 8 of 18 fields
given). A model trained on the short list from the start does much better.

How (training set only, no leakage):
1. Rank the fields by permutation importance of the full XGBoost pipeline, measured on the validation
   folds of a 5-fold CV on the training set.
2. For k = 4..10 top fields, train the pipeline and get out-of-fold predictions; pick each k's threshold
   with the same rule as the main models (max F1 with recall >= 0.80).
   (personal attributes in EXCLUDED_FROM_QUICK are never candidates)
3. Keep the SMALLEST k whose out-of-fold F1 is within 0.01 of the best k (fewer fields to type).
4. Fit on the full training set, score once on the test set, save model + metadata.
Hyper-parameters are the full XGBoost's tuned values (not re-tuned).
"""
from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_predict

from src import config
from src.data import get_xy, load_split
from src.evaluate import choose_threshold, compute_metrics
from src.features import FeatureEngineer
from src.pipeline import build_pipeline
from src.train import CV, model_specs

K_RANGE = range(4, 11)
# Personal attributes are left out of the quick form (team decision, 2026-12-18): MaritalStatus was a key
# field, but it is a personal trait with a fairness concern (see the fairness check), so the short form asks
# about behaviour instead. The full model still uses every field.
EXCLUDED_FROM_QUICK = ["MaritalStatus", "Gender"]
TOLERANCE = 0.01  # accept a smaller field set if its out-of-fold F1 is at most this much below the best
ENGINEERED_INPUTS = {"IsNewCustomer": ["Tenure"], "OrderedInLastDay": ["DaySinceLastOrder"]}


def quick_pipeline(fields: list[str], model, engineered: list[str], missing_indicator: bool):
    """The full pipeline restricted to `fields` (engineered features kept only if their input is a field)."""
    eng = [f for f in engineered if set(ENGINEERED_INPUTS.get(f, [f])) <= set(fields)]
    num = [c for c in config.NUMERIC_COLS if c in fields] + eng
    cat = [c for c in config.CATEGORICAL_COLS if c in fields]
    return build_pipeline(clone(model), FeatureEngineer(eng) if eng else None, num, cat, missing_indicator)


def rank_fields_on_train(full_pipe, X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Mean ROC-AUC drop when a field is shuffled, on each CV validation fold of the training set."""
    drops = []
    for tr_idx, va_idx in CV.split(X, y):
        pipe = clone(full_pipe).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        r = permutation_importance(pipe, X.iloc[va_idx], y.iloc[va_idx], scoring="roc_auc", n_repeats=5,
                                   random_state=config.RANDOM_STATE, n_jobs=-1)
        drops.append(pd.Series(r.importances_mean, index=X.columns))
    return pd.concat(drops, axis=1).mean(axis=1).sort_values(ascending=False)


def main() -> dict:
    train_df, test_df = load_split()
    X, y = get_xy(train_df)
    Xt, yt = get_xy(test_df)
    meta = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
    params = json.loads((config.REPORTS_DIR / "best_params.json").read_text(encoding="utf-8"))["XGBoost"]["params"]
    model = model_specs(int((y == 0).sum()), int(y.sum()))["XGBoost"][0].set_params(**params)
    eng, ind = meta["engineered_features"], meta["missing_indicators"]

    print("[1/3] Ranking fields (permutation importance on training CV folds)")
    full = quick_pipeline(config.FEATURE_COLS, model, eng, ind)
    ranking_all = rank_fields_on_train(full, X, y)
    print(ranking_all.round(4).to_string())
    ranking = ranking_all.drop(EXCLUDED_FROM_QUICK)
    print(f"  excluded from the quick form (personal attributes): {EXCLUDED_FROM_QUICK}")

    print("[2/3] Choosing how many fields (out-of-fold F1 on the training set)")
    rows = []
    for k in K_RANGE:
        fields = ranking.index[:k].tolist()
        oof = cross_val_predict(quick_pipeline(fields, model, eng, ind), X, y, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
        t, info = choose_threshold(y, oof)
        rows.append({"k": k, "fields": fields, "threshold": t, "oof_f1": info["oof_f1"], "oof_recall": info["oof_recall"],
                     "oof_roc_auc": compute_metrics(y, oof, t)["roc_auc"]})
        print(f"  k={k:2d}  OOF F1 {info['oof_f1']:.3f}  recall {info['oof_recall']:.3f}  threshold {t:.2f}  + {fields[-1]}")
    table = pd.DataFrame(rows)
    best = table["oof_f1"].max()
    chosen = table[table["oof_f1"] >= best - TOLERANCE].sort_values("k").iloc[0]
    fields, threshold = list(chosen["fields"]), float(chosen["threshold"])
    print(f"  -> {len(fields)} fields: {fields}")

    print("[3/3] Fitting on the full training set and scoring once on the test set")
    pipe = quick_pipeline(fields, model, eng, ind).fit(X, y)
    test = compute_metrics(yt, pipe.predict_proba(Xt)[:, 1], threshold)
    print({k: round(v, 3) for k, v in test.items() if k in ("recall", "precision", "f1", "roc_auc")})

    joblib.dump(pipe, config.QUICK_MODEL_FILE)
    quick_meta = {
        "project": "CSE440 · Customer Churn Prediction",
        "model_name": f"{meta['model_name']} (quick, {len(fields)} fields)",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "fields": fields,
        "threshold": threshold,
        "selection": f"smallest k in {K_RANGE.start}-{K_RANGE.stop - 1} with out-of-fold F1 within {TOLERANCE} of the best",
        "field_ranking_train": {k: round(float(v), 4) for k, v in ranking_all.items()},
        "excluded_from_quick": EXCLUDED_FROM_QUICK,
        "k_search": table.assign(fields=table["fields"].apply(lambda f: f[-1])).rename(columns={"fields": "added_field"})
                         .round(4).to_dict(orient="records"),
        "oof_metrics": {"f1": round(float(chosen["oof_f1"]), 4), "recall": round(float(chosen["oof_recall"]), 4),
                        "roc_auc": round(float(chosen["oof_roc_auc"]), 4)},
        "test_metrics": {k: round(float(test[k]), 4) for k in ("accuracy", "precision", "recall", "f1", "roc_auc")},
        "confusion_matrix": {k: int(test[k]) for k in ("tp", "tn", "fp", "fn")},
        "full_model_test_metrics": meta["test_metrics"],
    }
    config.QUICK_METADATA_FILE.write_text(json.dumps(quick_meta, indent=2), encoding="utf-8")
    table.assign(fields=table["fields"].str.join(", ")).round(4).to_csv(config.REPORTS_DIR / "quick_model_k_search.csv", index=False)
    print(f"  saved {config.QUICK_MODEL_FILE.relative_to(config.ROOT_DIR)} and {config.QUICK_METADATA_FILE.name}")
    return quick_meta


if __name__ == "__main__":
    main()
