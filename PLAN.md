# CSE440 · Customer Churn Prediction — Build Plan

Source of truth: [CLAUDE.md](CLAUDE.md). This file tracks *what* gets built, *in what order*, and *who* does it.
Tick boxes as phases are approved.

---

## 0. Prerequisites (team — before Phase 1 can finish)

- [x] Download `E Commerce Dataset.xlsx` from Kaggle (ankitverma2010/ecommerce-customer-churn-analysis-and-prediction)
      and place it at `data/raw/E Commerce Dataset.xlsx`. **Claude cannot download it and will not simulate data.**
- [ ] Python 3.10+ installed (this machine: 3.11.6 ✔)
- [ ] Postman installed (for Phase 6 screenshots)
- [ ] Optional: GitHub remote URL if you want the repo pushed

---

## Time estimate

| Phase | Proposal week | Claude build time* | Team time (review, screenshots, writing) |
|---|---|---|---|
| 1 · Skeleton + loader + sanity check | Week 1 | ~20–30 min | download dataset, check output |
| 2 · Preprocessing pipeline + split + tests | Week 2 | ~30–45 min | review choices |
| 3 · EDA notebook + figures + key findings | Week 3 | ~45–60 min | read findings, sanity-check |
| 4 · Feature engineering + 5 models + tuning + threshold | Weeks 4–5 | ~1–1.5 h (incl. grid-search run time) | review comparison table |
| 5 · Evaluation, feature ranking, SHAP, save model | Week 6 | ~45 min | |
| 6 · FastAPI + web form + Postman + API tests | Week 6 | ~1–1.5 h | try the demo, take screenshots |
| 7 · README, report material, presentation outline | Week 7 | ~45–60 min | turn into PDF/slides, rehearse |
| **Total** | 7 weeks | **≈ 5–7 hours of working sessions** | ≈ 1–2 days spread over the phases |

\* Active build time, assuming the dataset is in place and there's no waiting between phases. CLAUDE.md asks for a
review stop after each phase, so in calendar terms it's however fast you approve: **2–3 focused days**
is realistic, or stretch it to match the 7-week course schedule.

---

## Phase 1 — Dataset collection (Week 1)

- [x] `requirements.txt` (per CLAUDE.md §3)
- [x] `.venv` created, dependencies installed and verified
- [x] Folder skeleton from §5 (`src/`, `app/`, `notebooks/`, `models/`, `reports/figures/`, `postman/`, `tests/`)
- [x] `src/config.py` — paths, `RANDOM_STATE=42`, `TEST_SIZE=0.2`, column lists, label maps
- [x] `src/data.py::load_raw()` — xlsx (sheet `E Comm`) or CSV fallback; clear error if file missing
- [x] Sanity check: shape 5630×20, dtypes, missing counts, category values, churn rate, duplicates
- [x] Update CLAUDE.md §2 if the real data differs
- [x] Duplicates: drop before splitting (decision A) — 557 rows removed, 5,073 left
- **Checkpoint:** show the sanity-check numbers

## Phase 2 — Preprocessing (Week 2)

- [x] `clean_labels()` — Phone→Mobile Phone, CC→Credit Card, COD→Cash on Delivery, Mobile→Mobile Phone
- [x] `split()` — 80/20 stratified, seed 42 → `data/processed/split.json`
- [x] `src/pipeline.py` — `build_preprocessor()` (median impute + scale / mode impute + one-hot), `build_pipeline(model)`
- [x] Optional `MissingIndicator` switch built in (`add_missing_indicator=True`); tested in Phase 4
- [x] `tests/test_pipeline.py` — fits, no leakage (transformers fitted on train only), predicts on 1 row
- **Checkpoint:** `pytest -q` green, split sizes + class balance per split

## Phase 3 — EDA (Week 3) → `notebooks/01_eda.ipynb`

- [x] Colab setup cell (pip install + dataset upload)
- [x] Overview table (dtypes, missing %, unique)
- [x] Churn balance bar chart
- [x] Missing-value chart
- [x] Numeric features: histograms/KDE + box plots by churn
- [x] Churn rate per category (Complain, SatisfactionScore, PaymentMode, CityTier, MaritalStatus, LoginDevice, OrderCat)
- [x] Tenure buckets (0–1, 2–6, 7–12, 13–24, 25+) vs churn rate
- [x] Correlation heatmap + correlation with Churn
- [x] Charts grouped by Activity / Satisfaction / Value / Profile
- [x] "Key findings" cell: 5–8 bullets, each backed by a real number
- [x] All figures saved to `reports/figures/`
- Note: pattern charts use the training split only (no test-set peeking); 12 figures `reports/figures/eda_*.png`
- **Checkpoint:** findings + figures for review

## Phase 4 — Model development (Weeks 4–5)

- [x] `src/features.py::FeatureEngineer` — 5 candidates tested by CV; kept IsNewCustomer, OrderedInLastDay + missing indicators
      (RecentlyInactive replaced by OrderedInLastDay: EDA showed recent buyers churn more)
- [x] `src/train.py` — Dummy, LR, Decision Tree, Random Forest, KNN, XGBoost with the §4 grids, 5-fold stratified CV on train only
- [x] Imbalance: class weights / `scale_pos_weight`; threshold tuned on out-of-fold train predictions (F1 max, recall ≥ 0.80)
- [x] SMOTE not needed: class weights + threshold tuning already give recall ≥ 0.80 (skipped, documented)
- [x] `notebooks/02_modelling.ipynb` importing from `src/`
- **Checkpoint:** comparison table + recommended best model with a one-paragraph justification

## Phase 5 — Evaluation & explanation (Week 6, part 1)

- [x] `src/evaluate.py` — Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix for every model on the same test set
- [x] `reports/model_comparison.csv` (sorted Recall → F1 → ROC-AUC)
- [x] Figures: `confusion_matrix_<model>.png`, `roc_curves_all.png`, `pr_curve_best.png`
- [x] CV mean ± std table (`reports/cv_results.csv`)
- [x] Feature ranking: RF/XGB importances, permutation importance (test), SHAP summary, LR coefficients; one-hot mapped back
- [x] `notebooks/03_explainability.ipynb` + error analysis
- [x] `src/explain.py` — per-row SHAP top-3 factors (+ fallback), plain-English templates vs training medians
- [x] Save `models/churn_model.joblib` + `models/model_metadata.json` (real metrics, threshold, risk bands, ranges, versions)
- [x] Fairness check: performance with/without Gender & MaritalStatus
- Result: **XGBoost** chosen — test recall 0.917, F1 0.922, ROC-AUC 0.985 (threshold 0.50)
- **Checkpoint:** metrics, plots, top features

## Phase 6 — API & demo (Week 6, part 2)

- [x] `app/schemas.py` — Pydantic request/response, validation (ranges, allowed values after normalisation, nulls allowed)
- [x] `app/predictor.py` — load model once at startup, clear error if missing
- [x] `app/main.py` — `/`, `/health`, `/model-info`, `/predict`, `/predict/batch`, `/docs`
- [x] Risk level + suggested action (bands from metadata; refined by top factor)
- [x] `app/templates/index.html` + `static/style.css` + `static/app.js` — two-column form/result card,
      grouped inputs, example buttons, "Model report" tab, footer, offline (no CDN), distinctive design
- [x] `app/static/examples.json` — one real HIGH churner + one real LOW non-churner from the test set
- [x] `tests/test_api.py` — health, valid predict, invalid predict (422), batch
- [x] `postman/churn_api.postman_collection.json` — 6 requests with `{{base_url}}` and tests
- [x] Screenshots of form, result cards, model report and Swagger in `docs/screenshots/` (headless Chrome)
- [ ] Postman app screenshot — team (needs the Postman desktop app)
- **Checkpoint:** live demo run-through

## Phase 7 — Documentation & report (Week 7)

- [x] `README.md` — setup in < 10 min, run commands, engineered-feature table, screenshots
- [x] `reports/report_material.md` — problem, data + EDA findings, methods, results, chosen model, limitations, future work (real numbers only)
- [x] `reports/presentation_outline.md` — slide-by-slide (Intro → Data → Method → Evaluation → Results) + figures + demo script
- [ ] Optional: PowerPoint deck (distinctive design, Morph transitions) — on request
- [x] Final check of Definition of Done (CLAUDE.md §7)

---

## Definition of done (from CLAUDE.md §7)

- [x] `python -m src.train` reproduces the same metrics from the raw file (seed 42)
- [x] All 5 models evaluated on the identical test set; table + plots saved
- [x] One joblib file = preprocessing + model; API serves predictions with top factors
- [x] Web form works offline; both example buttons give sensible results
- [x] `pytest` passes (30 tests); Postman requests verified (status codes) — run in the Postman app for the screenshot
- [x] README: clone → running demo in < 10 minutes
