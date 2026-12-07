# CSE440 · Customer Churn Prediction — Presentation outline

Roadmap (same 5 parts as the proposal): **Introduction → Data → Method → Evaluation → Results & demo**.
Target: about 12 minutes plus a 3-minute live demo. Figures are in `reports/figures/` and screenshots in `docs/screenshots/`.

**Design notes for the deck:** a warm off-white background with dark ink text and **one burnt-orange accent** (`#c2410c`),
matching the demo app and the charts (blue = stay, orange = churn). Serif headlines, sans body. Avoid the default
blue-and-black template. Use **Morph** between slides that share an element, such as the roadmap bar and the pipeline
diagram, so the audience can follow what comes next.

---

| # | Section | Slide title | Content (keep to 3 bullets) | Visual | Transition |
|---|---|---|---|---|---|
| 1 | — | **Customer Churn Prediction** | CSE440 · team names · "spot customers who are likely to leave, before they stop buying" | Large orange donut (16.8% churners) | — |
| 2 | Intro | Roadmap | Introduction → Data → Method → Evaluation → Results | 5-step bar, step 1 highlighted | Morph (the bar stays on later section slides) |
| 3 | Intro | The problem | Customers leave without warning · lost revenue + higher marketing cost · act *before* they go | Icon row: customer → leaves → cost | Fade |
| 4 | Intro | Our solution & objectives | Binary supervised classification (churn / not churn + probability) · 4 objectives: build, analyse factors, compare algorithms, rank features | Two output cards: `1 Churn`, `0 Not churn` | Morph |
| 5 | Data | The dataset | Kaggle e-commerce data · 5,630 customers × 20 columns · 16.8% churn | `eda_churn_balance.png` | Morph (roadmap → step 2) |
| 6 | Data | Cleaning the data | 7 columns with 4.5–5.5% missing · duplicate labels merged (COD → Cash on Delivery …) · 557 duplicate customers removed **before** splitting | `eda_missing_values.png` | Fade |
| 7 | Data | What drives churn? (1/2) | First-month customers churn at **52%** vs ≤ 7% later · complaint → 31.8% vs 10.6% | `eda_tenure_buckets.png` | Push |
| 8 | Data | What drives churn? (2/2) | Surprises: recent buyers churn **more** (31.5% vs 7.1%) · satisfaction 5 churns more than 1 · missing tenure → 30% | `eda_churn_rate_activity.png` (crop) + `eda_missingness_vs_churn.png` | Push |
| 9 | Method | The pipeline | One sklearn Pipeline: label fixes → features → impute/scale/encode → model · same file used by the API · no leakage (fit on train only) | Pipeline diagram (7 boxes) | Morph (roadmap → step 3) |
| 10 | Method | Feature engineering | `IsNewCustomer`, `OrderedInLastDay`, missing-value indicators kept · others rejected by CV · CV ROC-AUC 0.933 → 0.943 | Small table from `reports/feature_experiments.csv` | Fade |
| 11 | Method | Five algorithms, one test set | LR (baseline), Decision Tree, Random Forest, KNN, XGBoost + Dummy floor · 5-fold GridSearchCV, F1 · class weights + threshold tuned on training data (recall ≥ 0.80) | 5 model "cards" | Morph |
| 12 | Evaluation | Why not accuracy? | Dummy model: **83.5% accuracy, 0 churners caught** · we rank by recall, F1, ROC-AUC · "missing a churner costs a customer; a false alarm costs a small offer" | Dummy confusion matrix | Morph (roadmap → step 4) |
| 13 | Evaluation | Model comparison | All 5 beat the baseline · XGBoost best F1 0.922 · KNN best recall 0.929 · RF best ROC-AUC 0.989 | `model_comparison.png` | Fade |
| 14 | Evaluation | ROC curves | All tree ensembles above 0.98 AUC; LR 0.898 | `roc_curves_all.png` | Fade |
| 15 | Evaluation | The chosen model: XGBoost | Rule: best F1 with recall ≥ 0.80 · catches **154 of 168** churners, only **12 false alarms** · also best in cross-validation (F1 0.879 ± 0.015) | `confusion_matrix_xgboost.png` + `pr_curve_best.png` | Morph |
| 16 | Results | Which features matter? | Tenure ≫ complaints > saved addresses > distance, satisfaction, last order, cashback | `permutation_importance_best.png` | Morph (roadmap → step 5) |
| 17 | Results | How features push churn | Short tenure, complaints, more addresses → churn · long tenure, high cashback → stay | `shap_summary_best.png` | Fade |
| 18 | Results | Explaining one customer | Probability, risk level, top 3 factors, suggested action | `result_high_risk.png` (crop to the result card) | Zoom |
| 19 | Results | **Live demo** | (see script below) | Browser | — |
| 20 | Results | Fairness & limitations | Without Gender/MaritalStatus: F1 0.922 → 0.894 · one dataset, a snapshot, slightly optimistic test scores, uncalibrated probabilities | `reports/fairness_check.csv` mini table | Fade |
| 21 | — | Future work & thanks | Hosted deployment · real-time scoring · retention-offer recommender · calibration | Roadmap bar fully lit | Morph |

---

## Demo script (about 3 minutes)

**Before class:** `python -m src.train` has already been run (or use the committed model). Start `uvicorn app.main:app` and
open http://127.0.0.1:8000. No internet is needed.

1. **Open the web form.** "Customer details are grouped as in our proposal: Activity, Satisfaction, Value, Profile."
2. Click **Fill example: high-risk customer** → **Predict churn**.
   Say: "This is a real customer from our test set who did leave. The model gives 1.00, HIGH RISK, and explains why:
   one month of tenure, a complaint last month, and paying by e-wallet. The suggested action is a retention offer plus onboarding."
3. **Change things live:** set *Complaint last month* to **No** → predict: still **HIGH (0.86)**, because tenure
   dominates. Now also set *Tenure* to **20** → predict: **LOW (0.003)**, with "long tenure, no complaint, high cashback"
   as the reasons to stay. The explanation follows the inputs, and tenure is the strongest factor.
4. Click **Fill example: loyal customer** → **Predict churn**. It comes out LOW RISK, with "reasons to stay": long tenure and no complaint.
5. Type **COD** as the payment method through the API (or show that an empty field still works). The pipeline handles it like the training data.
6. Open the **Model report** tab. Show the comparison table (XGBoost highlighted) and the ROC and SHAP charts.
7. Open **/docs** (Swagger). Show `/predict` with "Try it out", then the Postman collection run (6 requests, all green).

**Backup:** if the live app fails, use `docs/screenshots/*.png` and `notebooks/02_modelling.ipynb`.

## Likely viva questions (short answers)

- *Why drop duplicates before splitting?* A copy in both train and test would make the test score look better than it really is.
- *Why median imputation?* It is robust to the outliers (e.g. a 127 km warehouse distance), and missingness is captured by indicator columns.
- *Why tune the threshold on out-of-fold predictions?* Tuning on the test set would leak information. Out-of-fold predictions are honest estimates on training data.
- *Why is the Decision Tree's threshold 0.95?* An unpruned tree outputs probabilities of almost exactly 0 or 1. It never reached 0.80 recall out-of-fold, so its F1-best threshold was used.
- *Why does high satisfaction go with churn?* That is what the data shows (23.7% at score 5 vs 12.4% at score 1). We report it as an association and do not claim a cause.
- *Is 0.985 ROC-AUC too good to be true?* It is measured on unseen customers, after duplicates were removed and with no leakage. Cross-validation agrees (0.976). It is still one dataset from one company.
