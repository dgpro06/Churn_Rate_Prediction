# CSE440 · Customer Churn Prediction — Report material

*Draft text, tables and figure references for the final PDF report. Every number comes from running the code in
this repository (`python -m src.train`, the three notebooks) on the Kaggle dataset, with seed 42.*

---

## 1. Introduction

### 1.1 Problem
Customer churn means customers stop using a company's products or services: they go inactive or switch to a
competitor. In e-commerce they usually leave without warning, so the business loses revenue and has to spend more
on marketing to replace them. If we can spot customers who are likely to leave **before** they stop buying, the
business can try to keep them with a targeted retention offer.

### 1.2 Approach
We treat churn prediction as a **binary supervised classification** problem. We learn from past customer data
to label each customer as **churn (1)**, likely to leave, or **not churn (0)**, likely to stay. The model also outputs
a **churn probability**, so customers can be ranked and grouped into risk levels.

### 1.3 Objectives and how they were met

| Objective | Result |
|---|---|
| 1. Build a churn model | XGBoost pipeline saved as one file (`models/churn_model.joblib`), served by an API and a web form |
| 2. Analyse churn factors | EDA of 19 features grouped as Activity, Satisfaction, Value, Profile and Other (Section 3) |
| 3. Compare algorithms | 5 algorithms plus a dummy baseline compared on the **same** held-out test set (Section 5) |
| 4. Rank key features | Permutation importance, SHAP, tree importances and LR coefficients (Section 6) |

### 1.4 Success criteria

| Criterion | Target | Achieved |
|---|---|---|
| Reliable prediction | Clearly beat the Logistic Regression baseline and the dummy model | F1 0.922 vs 0.665 (LR) and 0.000 (dummy) ✅ |
| Useful recall | ≥ 0.80 on the churn class | **0.917** (154 of 168 test churners) ✅ |
| Explainable output | Risk level + top factors for every prediction | SHAP top 3 factors in plain English + suggested action ✅ |
| Working demo | Web form → prediction | FastAPI + web form + Swagger + Postman ✅ |

---

## 2. Data

**Source:** Kaggle, *Ecommerce Customer Churn Analysis and Prediction* (Ankit Verma), file `E Commerce Dataset.xlsx`,
sheet `E Comm`. One row per customer: **5,630 rows × 20 columns** (an ID, the target `Churn` and 18 features).

**Target balance:** 948 churners (**16.84%**) vs 4,682 non-churners. A model that always predicts "not churn" would be
83.4% accurate and catch no churners at all, which is why we rank models by recall, F1 and ROC-AUC rather than accuracy.

**Data quality issues found and how we handled them:**

| Issue | Finding | Handling |
|---|---|---|
| Missing values | 7 numeric columns, 251–307 rows each (4.5–5.5%): Tenure 264, WarehouseToHome 251, HourSpendOnApp 255, OrderAmountHikeFromlastYear 265, CouponUsed 256, OrderCount 258, DaySinceLastOrder 307 | Median imputation inside the pipeline (robust to outliers) + missing-value indicator columns |
| Same category spelled two ways | `Phone`/`Mobile Phone` (1,231 rows), `CC`/`Credit Card` (273), `COD`/`Cash on Delivery` (365), `Mobile`/`Mobile Phone` (809) | Merged before encoding, inside the pipeline, so the API does the same |
| Duplicate customers | 556 rows identical except `CustomerID` (+1 more pair once labels are merged) | **557 dropped before splitting** → 5,073 customers, so a copy can't sit in both train and test |
| Outliers | e.g. WarehouseToHome up to 127 km (median 14), NumberOfAddress up to 22 (median 3) | Kept; median imputation and scaling are robust, and tree models are insensitive |
| Class imbalance | 16.6% churners after cleaning | Class weights / `scale_pos_weight`, plus decision-threshold tuning |

**Split:** 80/20 stratified, `random_state=42` → **4,058 training** customers (16.58% churn) and **1,015 test** customers
(16.55% churn, 168 churners). The customer IDs of each side are saved in `data/processed/split.json`, so every model
is evaluated on the identical test set.

---

## 3. Exploratory data analysis (Objective 2)

Dataset-level facts above use the whole file. Every **pattern** below is computed on the **training split only**, so no
modelling decision has seen the test set. Figures: `reports/figures/eda_*.png`.

**Key findings** (training split, overall churn rate 16.6%):

1. **New customers are the biggest risk.** Customers in their first month (tenure 0–1) churn at **52%**, while every later
   tenure bucket churns at **7% or less**, and none of the 309 customers with 25+ months churned. Tenure has the
   strongest correlation with churn (**−0.35**). *(Figure: `eda_tenure_buckets.png`)*
2. **Complaints triple the risk:** 31.8% churn with a complaint last month vs 10.6% without (correlation +0.26).
3. **Counter-intuitive: recent buyers churn more.** Last order today: 31.5% churn. Last order 11+ days ago: 7.1%. So
   "inactive for a long time" is *not* a churn warning in this dataset.
4. **Counter-intuitive: satisfaction score goes the "wrong" way.** Score 5 churns at 23.7%, score 1 at 12.4%.
5. **Low cashback goes with churn:** lowest quartile 23.9% vs highest quartile 11.4%.
6. **Profile matters:** single customers churn at 27.2% (married 11.3%), city tier 3 at 22.1% (tier 1 13.9%),
   Cash on Delivery 26.9% and E-wallet 22.8% vs about 14% for card payers, and mobile-phone shoppers 26.6% vs grocery 4.5%.
7. **Missing data is itself a signal:** customers with no recorded tenure churn at 30.1%, missing warehouse distance
   29.7%, missing hours-on-app 21.6%.
8. **More registered devices, more churn:** 6 devices → 36.4%, 1–2 devices → under 10%.

These are associations, not causes. For example, recent buyers churning more may reflect how the company defined
churn in this snapshot.

Suggested figures for the report: `eda_churn_balance.png`, `eda_tenure_buckets.png`, `eda_churn_rate_satisfaction.png`,
`eda_churn_rate_profile.png`, `eda_missingness_vs_churn.png`, `eda_correlation.png`.

---

## 4. Methodology

### 4.1 Pipeline
All preprocessing lives in **one scikit-learn `Pipeline`**, saved together with the model, so training, evaluation
and the API run exactly the same steps:

`LabelNormalizer → FeatureEngineer → ColumnTransformer[ numeric: median impute (+ missing indicators) → StandardScaler ; categorical: most-frequent impute → OneHotEncoder(handle_unknown="ignore") ] → classifier`

Every step that learns anything (imputers, scaler, encoder) is fitted on the **training data only**. A unit test
checks that the fitted medians and means equal the training-set statistics.

### 4.2 Feature engineering
Candidates came from the EDA. Each was added on its own and kept only if it raised the mean 5-fold CV ROC-AUC
(training set) of two probe models, Logistic Regression and XGBoost, by at least 0.001:

| Experiment | Mean CV ROC-AUC | Kept |
|---|---|---|
| Baseline (no extras) | 0.9331 | — |
| + missing-value indicators | 0.9351 | ✅ |
| + `IsNewCustomer` (Tenure ≤ 1) | 0.9413 | ✅ |
| + `OrderedInLastDay` (DaySinceLastOrder ≤ 1) | 0.9373 | ✅ |
| + `ComplainAndNew` | 0.9353 | ❌ (+0.0002) |
| + `CouponsPerOrder` | 0.9348 | ❌ |
| + `CashbackPerOrder` | 0.9340 | ❌ |
| **Final set** (2 features + indicators) | **0.9429** | |

The engineered flags help the linear model most (LR CV ROC-AUC 0.893 → 0.913). XGBoost can already learn such
thresholds itself, so its score barely changes (0.973). The originally planned "recently inactive" flag was replaced
by `OrderedInLastDay`, because EDA showed the opposite direction.

### 4.3 Algorithms

| Role | Model | Imbalance handling | Tuning grid (5-fold stratified GridSearchCV, scoring = F1) | Best parameters |
|---|---|---|---|---|
| Floor | Dummy (most frequent) | — | — | — |
| Baseline | Logistic Regression | `class_weight="balanced"` | C ∈ {0.01, 0.1, 1, 10} | C = 1 |
| Interpretable | Decision Tree | `class_weight="balanced"` | max_depth ∈ {3, 5, 8, None}, min_samples_leaf ∈ {1, 5, 20} | None, 1 |
| Ensemble | Random Forest | `class_weight="balanced"` | n_estimators ∈ {200, 400}, max_depth ∈ {None, 10, 20} | 400, None |
| Similarity | KNN | threshold tuning only | n_neighbors ∈ {3, 5, 11, 21}, weights ∈ {uniform, distance} | 3, distance |
| Boosting | XGBoost | `scale_pos_weight` = 3,385 / 673 ≈ 5.03 | n_estimators ∈ {200, 400}, max_depth ∈ {3, 5, 7}, learning_rate ∈ {0.05, 0.1} | 400, 7, 0.1 |

### 4.4 Decision threshold
For each model we picked the probability threshold on **out-of-fold predictions from the training set**
(`cross_val_predict`, 5 folds). The rule is the highest F1 among thresholds with recall ≥ 0.80. The test set was never
used for this. Resulting thresholds: XGBoost 0.50, Random Forest 0.52, LR 0.56, KNN 0.35. The Decision Tree never
reached 0.80 recall out-of-fold, so its F1-best threshold (0.95) was used. Threshold tuning matters most for KNN, which
has no class weights: at the default 0.5 its test recall is 0.798, and at 0.35 it is 0.929.

### 4.5 Evaluation
Every model is scored **once** on the same 1,015 test customers: accuracy, precision, recall, F1 (churn class), ROC-AUC
and the confusion matrix. **Selection rule (from the proposal):** the strongest recall, F1 and ROC-AUC; when they disagree,
the best F1 among models with recall ≥ 0.80.

---

## 5. Results (Objective 3)

### 5.1 Test-set comparison

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| KNN | 0.35 | 0.960 | 0.843 | **0.929** | 0.884 | 0.969 | 156 | 12 | 29 | 818 |
| **XGBoost** | 0.50 | **0.974** | **0.928** | 0.917 | **0.922** | 0.985 | 154 | 14 | **12** | 835 |
| Random Forest | 0.52 | 0.970 | 0.901 | 0.917 | 0.909 | **0.989** | 154 | 14 | 17 | 830 |
| Decision Tree | 0.95 | 0.952 | 0.844 | 0.869 | 0.856 | 0.919 | 146 | 22 | 27 | 820 |
| Logistic Regression | 0.56 | 0.863 | 0.559 | 0.821 | 0.665 | 0.898 | 138 | 30 | 109 | 738 |
| Dummy (majority) | 0.50 | 0.835 | 0.000 | 0.000 | 0.000 | 0.500 | 0 | 168 | 0 | 847 |

*(Figures: `model_comparison.png`, `roc_curves_all.png`, `confusion_matrices_all.png`, `pr_curve_best.png`)*

### 5.2 Cross-validation on the training set (mean ± std over 5 folds, threshold 0.5)

| Model | F1 | Recall | Precision | ROC-AUC |
|---|---|---|---|---|
| XGBoost | **0.879 ± 0.015** | **0.871 ± 0.023** | **0.889 ± 0.028** | **0.976 ± 0.009** |
| Random Forest | 0.847 ± 0.016 | 0.845 ± 0.024 | 0.849 ± 0.028 | 0.972 ± 0.008 |
| Decision Tree | 0.771 ± 0.023 | 0.764 ± 0.031 | 0.779 ± 0.020 | 0.860 ± 0.016 |
| KNN | 0.749 ± 0.023 | 0.685 ± 0.035 | 0.826 ± 0.015 | 0.924 ± 0.013 |
| Logistic Regression | 0.642 ± 0.026 | 0.832 ± 0.044 | 0.523 ± 0.022 | 0.913 ± 0.014 |

### 5.3 Chosen model and why
The three selection metrics point to different models: KNN has the best recall, Random Forest the best ROC-AUC and
XGBoost the best F1. Applying the rule (best F1 among models with recall ≥ 0.80) selects **XGBoost**:

- It catches **154 of 168** churners (recall 0.917, above the 0.80 target) with only **12 false alarms** (precision 0.928).
- KNN catches 2 more churners but raises 29 false alarms instead of 12. Random Forest's ROC-AUC is 0.004 higher, but its
  F1 is lower (0.909) and it has 17 false alarms.
- XGBoost is also the best model in training-set cross-validation on every metric, so the choice does not depend on one
  favourable test split.
- Against the baseline it raises F1 from 0.665 to 0.922 and cuts false alarms from 109 to 12.

**Why recall matters most:** missing a real churner means losing that customer and their revenue, while a false alarm
only costs a small retention offer.

---

## 6. Feature ranking and explanations (Objective 4)

| Rank | Feature | Permutation importance (drop in test ROC-AUC) | Mean \|SHAP\| (log-odds) | Direction (from SHAP / EDA) |
|---|---|---|---|---|
| 1 | Tenure | **0.181** | **2.90** | short tenure → churn |
| 2 | Complain | 0.044 | 1.23 | complaint → churn |
| 3 | NumberOfAddress | 0.032 | 1.03 | more saved addresses → churn |
| 4 | WarehouseToHome | 0.014 | 0.63 | farther → slightly more churn |
| 5 | SatisfactionScore | 0.013 | 0.61 | higher score → more churn (counter-intuitive, matches EDA) |
| 6 | DaySinceLastOrder | 0.011 | 0.61 | recent order → more churn (matches EDA) |
| 7 | CashbackAmount | 0.009 | 0.89 | low cashback → churn |
| 8 | MaritalStatus | 0.009 | 0.76 | single → churn |
| 9 | PreferedOrderCat | 0.007 | 0.70 | mobile phone category → churn; laptop → stay |

*(Figures: `permutation_importance_best.png`, `shap_summary_best.png`, `shap_importance_best.png`,
`feature_importance_xgboost.png`, `feature_importance_random_forest.png`, `lr_coefficients.png`)*

All methods agree on the top two, **tenure and complaints**. XGBoost's built-in (split-gain) importance ranks
PreferedOrderCat and PreferredPaymentMode much higher than permutation importance does. Built-in importances
overstate features that are used in many splits, so we rely on permutation importance and SHAP.

**Per-customer explanations.** For each prediction the API computes SHAP values for that customer, sums the one-hot and
indicator columns back to the original field, and returns the three fields that push the probability up (or, for LOW
risk, the three strongest reasons to stay) as plain-English phrases. Example from the test set (customer #53672, who
really churned):

```
Customer #53672                      HIGH RISK
Churn probability                    1.00 (0.998)
Top factors
  • Short tenure (1 month)            impact +3.78
  • Complaint filed recently          impact +2.26
  • Pays by E wallet                  impact +0.95
Suggested action: Send a retention offer (discount or cashback) and schedule a support call;
                  add the customer to the new-customer onboarding programme
```

Risk levels: LOW < 0.30 ≤ MEDIUM < 0.60 ≤ HIGH. Each level maps to a suggested action (keep normal engagement /
send a reminder or personalised recommendation / retention offer and support call), refined by the top factor
(e.g. complaint → resolve it first).

---

## 7. Error analysis
On the test set XGBoost makes 14 false negatives (missed churners) and 12 false positives.
- **Missed churners look loyal:** 79% had no complaint, and their median tenure is 4.5 months (1 month for the churners
  it caught). Most get very low probabilities (median 0.08, highest 0.37), so lowering the threshold would not catch
  them without flagging many loyal customers. The data has no strong signal for this group.
- **False alarms are mostly brand-new customers** (median tenure 1 month), exactly the profile that usually churns.
  Sending them a retention offer is a cheap mistake.

---

## 8. Fairness check (Gender, MaritalStatus)

| Check | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Chosen model (with Gender + MaritalStatus) | 0.928 | 0.917 | 0.922 | 0.985 |
| Same model retrained **without** them | 0.884 | 0.905 | 0.894 | 0.986 |
| Female (n = 416, 76 churners) | 0.945 | 0.908 | 0.926 | 0.988 |
| Male (n = 599, 92 churners) | 0.914 | 0.924 | 0.919 | 0.983 |
| Married (n = 532, 60 churners) | 0.864 | 0.850 | 0.857 | 0.984 |
| Single (n = 327, 82 churners) | 0.951 | 0.951 | 0.951 | 0.980 |
| Divorced (n = 156, 26 churners) | 1.000 | 0.962 | 0.980 | 0.998 |

The personal attributes add some signal: removing them costs about 0.03 F1 and 2 more missed churners, but ROC-AUC
is unchanged. Recall is similar for women and men. It is lower for married customers, who churn less, so the model sees
fewer married churners. A real business should decide whether using these attributes is acceptable; the model without
them is a reasonable alternative.

---

## 9. Demo system
- **REST API (FastAPI):** `/health`, `/model-info`, `/predict`, `/predict/batch`, plus auto-generated Swagger docs at `/docs`.
  Pydantic validates types, ranges (e.g. CityTier ∈ {1, 2, 3}, values above the training maximum rejected) and category
  values (aliases such as "COD" accepted). Bad input returns 422 with one message per field.
- **Web form:** inputs grouped as Activity, Satisfaction, Value, Profile and Other, filled from the model metadata. Example buttons
  load two real test-set customers. The result card shows the risk badge, a probability gauge with risk bands and the
  threshold, the top 3 factors and the suggested action. A "Model report" tab shows the comparison table and key figures.
  It works offline (no external CDN).
- **Testing:** 30 pytest tests (pipeline, leakage, features, API) and a Postman collection with 6 requests and tests.

Screenshots: `docs/screenshots/form_empty.png`, `result_high_risk.png`, `result_loyal.png`, `model_report.png`,
`swagger_docs.png` (the Postman screenshot is taken in the Postman app).

---

### 9.1 Quick prediction and suggested discount (added after the main demo)
- **Quick model.** Filling most of the form with training medians does not work: with only the top 8 of 18 fields given,
  the full model's test recall drops to 0.64. So a second XGBoost (same tuned settings) is trained on only 8 key fields,
  chosen on the training set: fields ranked by permutation importance on the validation folds of a 5-fold CV, then the
  smallest k (4–10) whose out-of-fold F1 is within 0.01 of the best (k = 8: Tenure, Complain, NumberOfAddress,
  CashbackAmount, SatisfactionScore, WarehouseToHome, OrderAmountHikeFromlastYear, DaySinceLastOrder). Personal
  attributes (MaritalStatus, Gender) are not candidates for the short form, for fairness; with MaritalStatus allowed it
  had been picked instead of DaySinceLastOrder and scored lower (test F1 0.865). Test set: recall
  0.923, precision 0.886, F1 0.904, ROC-AUC 0.984 (full model: 0.917 / 0.928 / 0.922 / 0.985). The app uses the full
  model when every field is given and the quick model otherwise. (`src/quick_model.py`, `reports/quick_model_k_search.csv`)
- **Suggested discount.** Each prediction includes a discount size from a transparent business rule (`DISCOUNT_POLICY`
  in `src/config.py`), not learned from data, because the dataset says nothing about how customers respond to offers:
  < 0.30 → 0%, 0.30–0.60 → 5%, 0.60–0.80 → 10%, ≥ 0.80 → 15%, +5% for customers in their first month, max 20%.

## 10. Additional analyses (`src/experiments.py`, `notebooks/04_extra_analyses.ipynb`)

These checks were added after the main experiment. They do **not** change the chosen model, its threshold, the app or
the split. Thresholds, calibration and every "which variant is better" decision were made with 5-fold CV on the training
set. Test-set numbers for new variants are reported for information only. Tables: `reports/experiments/`.

### 10.1 How certain are the test scores? (bootstrap + McNemar)
The test set has only 168 churners, so we resampled it 2,000 times (stratified bootstrap) to get 95% confidence intervals.

| Model | Recall (95% CI) | F1 (95% CI) | ROC-AUC (95% CI) |
|---|---|---|---|
| XGBoost (chosen) | 0.917 (0.875–0.958) | 0.922 (0.892–0.950) | 0.985 (0.973–0.995) |
| Random Forest | 0.917 (0.875–0.952) | 0.909 (0.877–0.938) | 0.989 (0.982–0.994) |

- XGBoost is **significantly better** than Logistic Regression, Decision Tree and KNN (exact McNemar test, p < 0.001,
  p = 0.001 and p = 0.032).
- XGBoost vs **Random Forest is not significant**: the paired F1 difference is +0.014 with a 95% CI of −0.015 to +0.045,
  and McNemar p = 0.46 (17 customers only XGBoost got right, 12 only Random Forest got right). The two are effectively tied
  on this test set; XGBoost stays the choice because of the selection rule and its higher CV F1 (0.879 vs 0.846 out-of-fold).
- Even the lower end of XGBoost's recall interval (0.875) is above the 0.80 target.

Figure: `exp_bootstrap_ci.png`.

### 10.2 Can the probabilities be trusted? (calibration)
| Model | Brier score (lower = better) | Mean predicted churn | Actual churn rate |
|---|---|---|---|
| XGBoost (chosen) | **0.022** | 0.170 | 0.166 |
| XGBoost + isotonic calibration | 0.023 | 0.166 | 0.166 |
| Random Forest | 0.037 | 0.224 | 0.166 |
| KNN | 0.037 | 0.161 | 0.166 |
| Logistic Regression | 0.119 | 0.318 | 0.166 |

- XGBoost's probabilities are already close to reality; isotonic calibration (fitted on training folds) did not improve
  them, so the deployed model was left as it is. Logistic Regression over-predicts churn (a side effect of class weights).
- Observed churn rate inside each risk band of the deployed model: **LOW** 836 customers, 1.6% churned · **MEDIUM** 16
  customers, 6.2% churned · **HIGH** 163 customers, 94.5% churned. The bands separate customers well, but very few land in
  MEDIUM because the model is confident.

Figure: `exp_calibration.png`.

### 10.3 Business view: who to contact, and at what cost
- **Cumulative gains:** contacting the riskiest **10%** of customers (XGBoost ranking) reaches **60.7%** of all churners
  (lift 6.1); the riskiest **20%** reaches **95.2%**. Logistic Regression reaches 47.6% and 75.0% for the same effort.
- **Expected cost (assumed values):** the dataset has no money values, so we assumed one retention offer costs 1 unit and
  a missed churner costs 3, 5, 10 or 20 units (and, simply, that a contacted churner is kept). The cost-minimising threshold
  was chosen on out-of-fold training predictions:

| Missed churner costs | Threshold (from training) | Test cost per customer | Cost at deployed threshold 0.50 | Contact nobody |
|---|---|---|---|---|
| 3× an offer | 0.46 | 0.207 | 0.205 | 0.497 |
| 5× | 0.16 | 0.237 | 0.233 | 0.828 |
| 10× | 0.03 | 0.300 | 0.301 | 1.655 |
| 20× | 0.03 | 0.340 | 0.439 | 3.310 |

  Up to a 10× ratio the deployed threshold is already close to the cheapest one. Only when losing a customer is very
  expensive (20×) does a much lower threshold pay off (cost −23%), at the price of contacting 265 instead of 166 customers.

Figures: `exp_cumulative_gains.png`, `exp_cost_threshold.png`.

### 10.4 Would more data help? (learning curve)
XGBoost's cross-validated F1 rises steadily from 0.611 with 324 training customers to 0.875 with 3,246, and ROC-AUC from
0.877 to 0.974, without levelling off. Training scores stay at 1.000 (the model fits the training data perfectly). This
gap means the model has high variance, and **more data would very likely still improve it**. Figure: `exp_learning_curve.png`.

### 10.5 Which feature group matters most? (ablation, 5-fold CV on training)
| Removed | CV F1 | Drop vs full model (0.879) |
|---|---|---|
| Activity (Tenure, OrderCount, DaySinceLastOrder, HourSpendOnApp) | 0.809 | −0.071 |
| Tenure alone | 0.808 | −0.071 |
| Satisfaction (SatisfactionScore, Complain) | 0.815 | −0.065 |
| Complain alone | 0.822 | −0.057 |
| Other (Gender, MaritalStatus, WarehouseToHome, devices, addresses, order category) | 0.825 | −0.054 |
| Profile (payment mode, login device, city tier) | 0.838 | −0.041 |
| Value (cashback, coupons, order growth) | 0.862 | −0.017 |

Activity (almost entirely through Tenure) and Satisfaction (mostly Complain) matter most, which agrees with the SHAP and
permutation rankings in section 6. The Value group adds the least. Figure: `exp_group_ablation.png`.

### 10.6 SMOTE vs class weights (5-fold CV on training)
| Model | Imbalance handling | CV recall | CV precision | CV F1 | CV ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | class weights | 0.832 | 0.523 | 0.642 | 0.913 |
| Logistic Regression | SMOTE | 0.832 | 0.523 | 0.642 | 0.912 |
| XGBoost | class weights | **0.871** | 0.889 | **0.879** | **0.976** |
| XGBoost | SMOTE | 0.822 | 0.890 | 0.854 | 0.970 |

SMOTE (placed inside the pipeline so it only sees training folds) gave no gain for Logistic Regression and was worse for
XGBoost, so class weights were kept, as planned.

### 10.7 Soft-voting ensemble (Random Forest + XGBoost + KNN)
Out-of-fold on the training set the ensemble scored F1 0.870 (recall 0.863) vs 0.879 (recall 0.871) for XGBoost alone, so
by our rule it is **not** better and was not adopted. (For information only: on the test set it had recall 0.929,
F1 0.915, ROC-AUC 0.993.)

### 10.8 Neural network (multilayer perceptron)
To test the "deep learning" idea from our future work, we trained a small feed-forward neural network
(scikit-learn `MLPClassifier`, ReLU, Adam, early stopping, seed 42) inside the **same pipeline** (same imputation, scaling,
one-hot encoding and engineered features). It was tuned with 5-fold CV on the training set (scoring F1) over hidden layers
{(16), (32), (64), (128), (32,16), (64,32), (128,64)} × L2 penalty α ∈ {1e-5 … 1e-1}. Best: **two hidden layers (64, 32),
α = 1e-4**. The network has no class-weight option, so (like KNN) the imbalance is handled by the threshold chosen on
out-of-fold training predictions: **0.21**.

| Model | OOF F1 (train CV) | OOF ROC-AUC | Test recall | Test precision | Test F1 (95% CI) | Test ROC-AUC (95% CI) |
|---|---|---|---|---|---|---|
| Neural network (64, 32) | 0.716 | 0.930 | 0.863 | 0.797 | 0.829 (0.788–0.867) | 0.978 (0.969–0.987) |
| XGBoost (chosen) | 0.879 | 0.976 | 0.917 | 0.928 | 0.922 (0.892–0.950) | 0.985 (0.973–0.995) |

McNemar test on the same 1,015 test customers: XGBoost was right where the network was wrong 43 times, the reverse
9 times (**p < 0.001**), so XGBoost is significantly better. The network would rank below KNN and Random Forest and
above the Decision Tree on test F1. It meets the recall target (0.86 ≥ 0.80) but with many more false alarms. This matches
what is commonly seen on small tabular datasets (4,058 rows, 18 columns): tree ensembles beat neural networks, which
need far more data. The network was therefore **not adopted**; it is reported as an extra comparison, not one of the five
proposal models.

## 11. Limitations
- **One dataset, one company:** a single public, anonymous dataset, so results may not generalise to other shops or markets.
- **Snapshot, no time dimension:** we cannot see behaviour over time, so this is not true real-time churn prediction, and
  some patterns (recent buyers churning more) may reflect how churn was labelled.
- **Class imbalance and thresholds:** precision and recall depend on the chosen threshold (0.50 here). The risk bands are a
  business choice.
- **Slightly optimistic test scores:** the test set was used once to compare models and also to pick the winner. The
  cross-validation scores (F1 0.879) are the more conservative estimate.
- **Very confident probabilities:** XGBoost gives many customers probabilities near 0 or 1, so few land in the MEDIUM band.
  A calibration check (section 10.2) showed the probabilities match observed churn rates well (Brier 0.022).
- **Small test set:** 168 test churners give wide-ish confidence intervals; XGBoost and Random Forest are statistically tied (section 10.1).
- **Assumed costs:** the cost analysis (section 10.3) uses assumed cost ratios, not real business figures.
- **Personal attributes:** Gender and MaritalStatus are used. See the fairness check.
- **Local demo only:** not a hosted, monitored production system.

## 12. Future work
Larger neural networks only if much more data becomes available (a small MLP lost clearly to XGBoost, section 10.8) · stacked ensembles · more training data (the learning curve has not levelled off) · full hosted web deployment ·
real-time scoring as new customer data arrives, with retraining and drift monitoring · a retention recommender that
suggests the best offer for each customer.

---

### Appendix: reproducibility
`python -m src.train` runs everything end to end from the raw file and produces identical tables on repeated runs
(verified). Library versions are recorded in `models/model_metadata.json` (scikit-learn 1.9.1, XGBoost 3.2.0,
pandas 3.1.2). Seed 42 everywhere.
