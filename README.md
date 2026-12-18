# CSE440 · Customer Churn Prediction

Predicts which e-commerce customers are likely to **churn** (stop buying) using **supervised classification** on
past customer data, so a business can act **before** they leave. Each prediction comes with a **churn probability**,
a **risk level**, the **top factors** behind it and a **suggested retention action**. A FastAPI REST API and a
small web form serve the predictions.

![Web form with a high-risk prediction](docs/screenshots/result_high_risk.png)

| | |
|---|---|
| **Data** | Kaggle *E Commerce Dataset* (5,630 customers × 20 columns, target `Churn`, 16.8% churners) |
| **Models compared** | Logistic Regression (baseline), Decision Tree, Random Forest, KNN, XGBoost (+ Dummy floor) |
| **Chosen model** | **XGBoost** — test **recall 0.917**, **F1 0.922**, **ROC-AUC 0.985** (154 of 168 churners caught, 12 false alarms) |
| **Top churn factors** | Tenure (new customers), complaints, number of saved addresses, cashback, warehouse distance |
| **Demo** | FastAPI + web form (`/`), Swagger UI (`/docs`), Postman collection |

---

## Quick start (about 5 minutes)

**Requirements:** Python 3.10+ and the dataset file.

```bash
git clone https://github.com/dgpro06/Churn_Rate_Prediction.git
cd Churn_Rate_Prediction

python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. **Get the dataset** (not stored in Git because of the Kaggle licence). Download
   [Ecommerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction)
   and save **`E Commerce Dataset.xlsx`** as `data/raw/E Commerce Dataset.xlsx`.
2. **Train** (about 1 minute). This trains every model, writes `models/` and `reports/`, and reproduces the same numbers every time (seed 42):
   ```bash
   python -m src.train
   ```
   A trained model is already committed in `models/`, so you can skip this step to try the demo straight away.
3. **Run the demo:**
   ```bash
   uvicorn app.main:app --reload
   ```
   Open **http://127.0.0.1:8000** for the web form and **http://127.0.0.1:8000/docs** for the API docs.
   Shortcuts for a live demo: `/?example=high`, `/?example=loyal`, `/?tab=report`.
4. **Test:**
   ```bash
   pytest -q          # 30 tests: pipeline, features, no-leakage checks, API
   ```

**Google Colab:** open any notebook in `notebooks/`. The first cell clones the repo, installs requirements and asks
you to upload the dataset.

---

## How it works

```
1 Collect → 2 Explore (EDA) → 3 Preprocess → 4 Engineer features → 5 Train & compare → 6 Evaluate & explain → 7 Deploy demo
```

| Step | Where | What |
|---|---|---|
| Collect | `src/data.py` | Load the `.xlsx` (sheet `E Comm`) or a CSV, check the columns and the 0/1 target |
| Clean | `src/data.py` | Merge duplicate labels (`Phone`→`Mobile Phone`, `CC`→`Credit Card`, `COD`→`Cash on Delivery`, `Mobile`→`Mobile Phone`); drop **557** duplicate customers (5,630 → 5,073) **before** splitting |
| Split | `data/processed/split.json` | 80/20 stratified, seed 42: **4,058 train / 1,015 test**. The same test set is used for every model |
| EDA | `notebooks/01_eda.ipynb` | 12 charts and the key findings. Patterns are computed on the **training split only** |
| Preprocess | `src/pipeline.py` | One sklearn `Pipeline`: label fixes → feature engineering → median imputation + scaling / mode imputation + one-hot → model |
| Features | `src/features.py` | Candidate features tested with cross-validation; only the helpful ones are kept (table below) |
| Train | `src/train.py` | 5-fold CV `GridSearchCV` (scoring = F1) per model; class weights / `scale_pos_weight` for imbalance |
| Threshold | `src/evaluate.py` | Per model: maximise F1 with recall ≥ 0.80 on **out-of-fold training** predictions (never the test set) |
| Evaluate | `src/evaluate.py`, `notebooks/02_modelling.ipynb` | Accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC and PR curves |
| Explain | `src/explain.py`, `notebooks/03_explainability.ipynb` | Permutation importance, SHAP, tree importances, LR coefficients, error analysis, fairness check |
| Deploy | `app/` | FastAPI loads `models/churn_model.joblib` (full pipeline) once at startup |

**No data leakage:** every imputer, scaler, encoder, feature and threshold is fitted on training data only, and the
test set is touched once, for the final comparison. `tests/test_pipeline.py` checks that the fitted medians and
means equal the training-set statistics.

### Engineered features

| Feature | Formula | Reason (from EDA, training split) | Kept? |
|---|---|---|---|
| `IsNewCustomer` | `Tenure <= 1` | First-month customers churn at 52% vs ≤ 7% later | ✅ (+0.006 CV ROC-AUC) |
| `OrderedInLastDay` | `DaySinceLastOrder <= 1` | Counter-intuitive: recent buyers churn **more** (≈30% vs 7%) | ✅ (+0.002) |
| Missing-value indicators | 1 if the value was missing | Missing tenure → 30% churn vs 16.6% average | ✅ (+0.002) |
| `CashbackPerOrder` | `CashbackAmount / (OrderCount + 1)` | Low cashback goes with churn | ❌ no gain |
| `CouponsPerOrder` | `CouponUsed / (OrderCount + 1)` | How deal-driven a customer is | ❌ no gain |
| `ComplainAndNew` | `Complain == 1 and Tenure <= 1` | Combines the two strongest signals | ❌ gain < 0.001 |

A feature was kept only if it raised the mean 5-fold CV ROC-AUC of two probe models (LR and XGBoost) by at least
0.001 (`reports/feature_experiments.csv`). The planned `RecentlyInactive` flag was replaced by
`OrderedInLastDay`, because the data shows the opposite direction.

---

## Results (held-out test set: 1,015 customers, 168 churners)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Missed churners (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|---|---|
| KNN | 0.35 | 0.960 | 0.843 | **0.929** | 0.884 | 0.969 | 12 | 29 |
| **XGBoost (chosen)** | 0.50 | **0.974** | **0.928** | 0.917 | **0.922** | 0.985 | 14 | **12** |
| Random Forest | 0.52 | 0.970 | 0.901 | 0.917 | 0.909 | **0.989** | 14 | 17 |
| Decision Tree | 0.95 | 0.952 | 0.844 | 0.869 | 0.856 | 0.919 | 22 | 27 |
| Logistic Regression (baseline) | 0.56 | 0.863 | 0.559 | 0.821 | 0.665 | 0.898 | 30 | 109 |
| Dummy (majority) | 0.50 | 0.835 | 0.000 | 0.000 | 0.000 | 0.500 | 168 | 0 |

**Why XGBoost?** The selection rule from the proposal is the best F1 among models with recall ≥ 0.80. KNN catches 2 more churners
but raises 17 more false alarms, and Random Forest ranks slightly better (ROC-AUC) but has a lower F1. XGBoost is also the
best model in training-set cross-validation (CV F1 0.879 ± 0.015), so the choice doesn't rest on one test split.
Recall matters most: missing a real churner means losing that customer and their revenue, while a false alarm only
costs a small retention offer.

<p align="center">
  <img src="reports/figures/roc_curves_all.png" width="48%" alt="ROC curves">
  <img src="reports/figures/permutation_importance_best.png" width="48%" alt="Permutation importance">
</p>

### Extra analyses (`python -m src.experiments`, about 6 minutes)

Run after training. They add evidence around the chosen model without changing it (decisions use training-set CV only):

| Question | Finding |
|---|---|
| How certain are the scores? | XGBoost test F1 0.922 (95% bootstrap CI 0.892–0.950). Significantly better than LR, Decision Tree and KNN (McNemar), but **statistically tied with Random Forest** (p = 0.46). |
| Are the probabilities trustworthy? | Yes: Brier score 0.022; isotonic calibration didn't improve it. HIGH band: 94.5% actually churned; LOW band: 1.6%. |
| Business value? | Contacting the riskiest 10% of customers reaches 60.7% of churners; the riskiest 20% reaches 95.2%. Cost-based thresholds (assumed costs) in `reports/experiments/cost_thresholds.csv`. |
| Would more data help? | Likely: CV F1 is still rising at full training size (0.611 → 0.875). |
| Which feature group matters most? | Activity (mainly Tenure) and Satisfaction (mainly Complain); Value matters least. |
| SMOTE or ensemble better? | No: SMOTE lowered XGBoost CV F1 (0.854 vs 0.879); a soft-voting RF+XGBoost+KNN ensemble scored 0.870. |
| Would a neural network do better? | No: a tuned MLP (hidden layers 64, 32) reached test F1 0.829 vs 0.922 for XGBoost; McNemar p < 0.001. |

Details: section 10 of the report material and `notebooks/04_extra_analyses.ipynb`.

Full write-up: [reports/report_material.md](reports/report_material.md) · slides plan:
[reports/presentation_outline.md](reports/presentation_outline.md).

---

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Web form and model report |
| `GET` | `/health` | `{"status": "ok", "model_loaded": true}` |
| `GET` | `/model-info` | Model name, threshold, test metrics, comparison table, allowed values and ranges |
| `POST` | `/predict` | One customer → prediction |
| `POST` | `/predict/batch` | Up to 1,000 customers |
| `GET` | `/docs` | Swagger UI (FastAPI loads its assets from a CDN, so this page needs internet; the web form doesn't) |

Request fields are the dataset's column names (original spellings such as `PreferedOrderCat` are kept). Aliases such
as `"COD"` are accepted.

**Two models, chosen automatically per request:**

| You send | Model used | Test recall / F1 / ROC-AUC |
|---|---|---|
| All fields (numbers that can be missing may be `null`) | **Full** XGBoost, 18 fields | 0.917 / 0.922 / 0.985 |
| Only the 8 key fields: Tenure, Complain, NumberOfAddress, CashbackAmount, SatisfactionScore, WarehouseToHome, OrderAmountHikeFromlastYear, DaySinceLastOrder | **Quick** XGBoost, same settings, trained on those 8 only | 0.923 / 0.904 / 0.984 |

The quick model exists because filling most of the form with typical values does not work: with only 8 of 18 fields given,
the full model's recall drops to 0.64. The 8 key fields were chosen on the training set only (permutation importance on CV
folds, then the smallest set within 0.01 out-of-fold F1 of the best). Personal attributes (MaritalStatus, Gender) are
not allowed in the short form, for fairness; see `src/quick_model.py` and
`reports/quick_model_k_search.csv`. The response says which model was used (`model_used`, `fields_used`).

**Suggested discount:** every prediction includes `suggested_discount` (percent + reason). It is a transparent
**business rule, not learned from data** (the dataset has no information on how customers react to offers), set in
`DISCOUNT_POLICY` in `src/config.py`: churn probability < 0.30 → 0%, 0.30–0.60 → 5%, 0.60–0.80 → 10%, ≥ 0.80 → 15%,
+5% for new customers (tenure ≤ 1 month, the highest-churn group), capped at 20%.

Invalid input returns **422** with one message per field:

```json
{"error": "Invalid input", "details": [{"field": "CityTier", "message": "Input should be 1, 2 or 3"}]}
```

Example response:

```json
{
  "customer_id": 53672,
  "churn_probability": 0.998,
  "prediction": 1,
  "label": "Churn",
  "risk_level": "HIGH",
  "threshold": 0.5,
  "top_factors": [
    {"feature": "Tenure", "value": 1.0, "impact": 3.778, "direction": "increases_risk", "text": "Short tenure (1 month)"},
    {"feature": "Complain", "value": 1.0, "impact": 2.258, "direction": "increases_risk", "text": "Complaint filed recently"},
    {"feature": "PreferredPaymentMode", "value": "E wallet", "impact": 0.951, "direction": "increases_risk", "text": "Pays by E wallet"}
  ],
  "suggested_action": "Send a retention offer (a 20% discount) and schedule a support call; add the customer to the new-customer onboarding programme",
  "suggested_discount": {"percent": 20, "reason": "15% for a churn probability of 1.00, +5% because the customer is new (1 month)."},
  "model_name": "XGBoost",
  "model_used": "full",
  "fields_used": 18
}
```

`impact` is the SHAP value (log-odds) of that customer field, with one-hot and indicator columns summed back to the
original field. Risk levels are LOW < 0.30 ≤ MEDIUM < 0.60 ≤ HIGH. The bands live in `models/model_metadata.json`.

**Postman:** import `postman/churn_api.postman_collection.json`. It has 7 requests with tests (including a quick prediction with key fields only), and `{{base_url}}` defaults to `http://127.0.0.1:8000`.

---

## Screenshots

| Web form: loyal customer | Model report tab | Swagger UI |
|---|---|---|
| ![](docs/screenshots/result_loyal.png) | ![](docs/screenshots/model_report.png) | ![](docs/screenshots/swagger_docs.png) |

---

## Repository layout

```
├── src/            config, data loading/cleaning/split, features, pipeline, train, evaluate, explain, EDA + plot style
├── notebooks/      01_eda · 02_modelling · 03_explainability · 04_extra_analyses (all import from src/, Colab-ready)
├── app/            FastAPI (main, schemas, predictor), templates/index.html, static/ (CSS, JS, examples.json)
├── models/         churn_model.joblib (full pipeline) + model_metadata.json
├── reports/        comparison tables, CV results, feature ranking, fairness check, experiments/, figures/, report + slide material
├── postman/        API collection
├── tests/          pipeline, feature and API tests
└── data/           raw/ (dataset, not committed) · processed/split.json (customer IDs of the train/test split)
```

## Limitations

A single public dataset from one anonymous company · a snapshot with no time dimension · the class imbalance means metrics
depend on the threshold · test scores are slightly optimistic because the test set was also used to pick the winner ·
`Gender` and `MaritalStatus` are personal attributes (dropping them costs about 0.03 F1, see the fairness check) · local demo only.

*CSE440 · Customer Churn Prediction · Demo — not for real business decisions.*
