# CLAUDE.md — CSE440 Customer Churn Prediction Project

> **Read this whole file before writing any code.** It is the single source of truth for this project.
> It was written from our CSE440 project proposal ("Customer Churn Prediction — using past customer
> data to spot e-commerce customers who are likely to leave, before they stop buying").
> When something here conflicts with a guess you would otherwise make, follow this file.
> When something is genuinely unclear, ask us before building on it.

---

## 0. TL;DR for Claude

You are helping a student team build a **CSE440 (Introduction to Artificial Intelligence) course project**:

1. Load the **Kaggle e-commerce customer churn dataset** (5,630 customers, 20 columns, target `Churn`).
2. Do **EDA**, **clean + preprocess**, and **engineer features**.
3. Train and compare **5 classifiers**: Logistic Regression, Decision Tree, Random Forest, KNN, XGBoost.
4. Evaluate with **Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC**; pick the best model by **Recall, F1 and ROC-AUC** (recall matters most).
5. Save the best model **together with its preprocessing** as one file.
6. Build a **small demo app**: a **FastAPI REST API** + a **simple web form** where a user enters customer details and gets back
   **churn probability, risk level, top factors and a suggested action**. Test the API with **Postman**.
7. Produce documentation (README, setup steps, screenshots) that feeds our **final PDF report** and **presentation**.

Keep it **small, clean, reproducible, and demo-ready**. This is a course project, not a production system.

---

## 1. Project context (from the proposal)

### 1.1 Problem
Customer churn = customers stop using a company's products/services (go inactive or switch to a competitor).
Customers leave without warning → lost revenue, higher marketing costs.

### 1.2 Solution
Learn from past customer data to classify each customer as:

| Output | Meaning |
|---|---|
| `1` — Churn | customer is likely to leave |
| `0` — Not churn | customer is likely to stay |

This is a **binary supervised classification** problem.

### 1.3 Objectives (all four must be visibly met in the final work)
1. **Build a churn model** — predicts whether a customer will churn.
2. **Analyse churn factors** — which behaviours and traits lead to churn (EDA).
3. **Compare algorithms** — train several algorithms and compare them on the **same test data**.
4. **Rank key features** — identify the features that contribute most to churn.

**Overall goal:** predict each customer's churn **probability** and support data-driven retention decisions.

### 1.4 Success criteria
| Criterion | How we prove it |
|---|---|
| Reliable prediction | Chosen model clearly beats the **Logistic Regression baseline** (and a dummy majority-class model) on the test set |
| Useful recall | Most real churners are flagged as high risk (target: **recall ≥ 0.80** on the churn class; report honestly if not reached) |
| Explainable output | Every prediction returns a **risk level** and its **top factors** |
| Working demo | A user enters customer details in a web form and gets a churn prediction |

### 1.5 Example demo output (from the proposal — the app must look like this)
```
Customer #1042                      HIGH RISK
Churn probability                   0.82
Top factors
  • Short tenure (2 months)
  • Complaint filed recently
  • No order in the last 12 days
Suggested action: send a retention offer
```

---

## 2. Dataset

### 2.1 Source
- **Kaggle:** "Ecommerce Customer Churn Analysis and Prediction" by Ankit Verma
  `https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction`
- File: **`E Commerce Dataset.xlsx`**, data is on sheet **`E Comm`** (another sheet holds the data dictionary).
- Shape: **5,630 rows × 20 columns**, one row per customer.
- **You (Claude) probably cannot download from Kaggle.** We will download it manually and place it at
  `data/raw/E Commerce Dataset.xlsx`. If the file is missing, stop and tell us — **do not fabricate or simulate data**.
- The loader must also accept a CSV version (`data/raw/*.csv`) in case a teammate exported it.

### 2.2 Columns (exact names — note the original spelling mistakes; keep them as-is)

| Column | Type | Group (proposal) | Notes |
|---|---|---|---|
| `CustomerID` | int | — | ID only. **Drop before training** (never a feature). Keep for display. |
| `Churn` | 0/1 | **Target** | 1 = churned |
| `Tenure` | float | Activity | months with the company; has missing values |
| `PreferredLoginDevice` | category | Profile | values: `Mobile Phone`, `Phone`, `Computer` |
| `CityTier` | int 1–3 | Profile | treat as ordinal number |
| `WarehouseToHome` | float | — | distance (km); missing values; has outliers |
| `PreferredPaymentMode` | category | Profile | `Debit Card`, `Credit Card`, `CC`, `Cash on Delivery`, `COD`, `E wallet`, `UPI` |
| `Gender` | category | — | `Male` / `Female` |
| `HourSpendOnApp` | float | Activity | missing values |
| `NumberOfDeviceRegistered` | int | — | |
| `PreferedOrderCat` | category | — | (sic) `Laptop & Accessory`, `Mobile`, `Mobile Phone`, `Fashion`, `Grocery`, `Others` |
| `SatisfactionScore` | int 1–5 | Satisfaction | |
| `MaritalStatus` | category | — | `Single`, `Married`, `Divorced` |
| `NumberOfAddress` | int | — | |
| `Complain` | 0/1 | Satisfaction | complaint raised in last month |
| `OrderAmountHikeFromlastYear` | float | Value | % growth in order amount; missing values |
| `CouponUsed` | float | Value | missing values |
| `OrderCount` | float | Activity | missing values |
| `DaySinceLastOrder` | float | Activity | missing values |
| `CashbackAmount` | float | Value | average cashback last month |

> Values above are what public analyses of this dataset report. **Verify them in EDA** (print `df.dtypes`,
> `df.isna().sum()`, `value_counts()` for every categorical) and update this table if anything differs.
>
> **Verified on the real file (2026-12-07, `python -m src.data`):** 5,630 × 20; all columns and category labels
> as listed above. Churn = 948 (16.84%). Missing: Tenure 264, WarehouseToHome 251, HourSpendOnApp 255,
> OrderAmountHikeFromlastYear 265, CouponUsed 256, OrderCount 258, DaySinceLastOrder 307 (4.5–5.5% each).
> Ranges: Tenure 0–61 (median 9; note **0** exists), WarehouseToHome 5–127, HourSpendOnApp 0–5,
> NumberOfAddress 1–22, OrderAmountHikeFromlastYear 11–26, CouponUsed 0–16, OrderCount 1–16,
> DaySinceLastOrder 0–46, CashbackAmount 0–325. **556 duplicate rows** ignoring CustomerID (each a pair,
> no conflicting labels); CustomerIDs are all unique. After label normalisation 1 more pair matches,
> so **557 rows are dropped → 5,073 rows** (decision 2026-12-07: drop before splitting, to avoid train/test copies).
> Split: train 4,058 (churn 16.58%), test 1,015 (churn 16.55%).

### 2.3 Known data issues to handle
1. **Missing values** in 7 columns: `Tenure`, `WarehouseToHome`, `HourSpendOnApp`, `OrderAmountHikeFromlastYear`,
   `CouponUsed`, `OrderCount`, `DaySinceLastOrder` (roughly 250–310 each).
2. **Inconsistent category labels** — normalise **before** encoding:
   - `PreferredLoginDevice`: `Phone` → `Mobile Phone`
   - `PreferredPaymentMode`: `CC` → `Credit Card`, `COD` → `Cash on Delivery`
   - `PreferedOrderCat`: `Mobile` → `Mobile Phone`
3. **Class imbalance** — churners are a minority (about 17%; confirm in EDA). Handle it (see §4.4).
4. **Outliers** in e.g. `WarehouseToHome`, `Tenure`, `NumberOfAddress`. Inspect; tree models don't care much;
   for LR/KNN scaling is enough — optionally clip with an IQR/percentile clipper **fitted on train only**.
5. Check for **duplicate rows** (ignoring `CustomerID`) and report the count.

### 2.4 Proposal's feature groups (use these group names in EDA charts and the report)
- **Activity:** Tenure, Order count, Days since last order, Hours on app
- **Satisfaction:** Satisfaction score, Complaints filed
- **Value:** Cashback amount, Coupons used, Order amount growth
- **Profile:** Payment method, Login device, City tier

---

## 3. Tech stack (fixed by the proposal — don't swap without asking)

| Area | Use |
|---|---|
| Language / env | **Python 3.10+**, Jupyter Notebook (must also run on **Google Colab**) |
| Data | **pandas**, **NumPy**, **openpyxl** (to read .xlsx) |
| EDA plots | **Matplotlib**, **Seaborn** |
| Modelling | **scikit-learn**, **XGBoost** |
| Model file | **joblib** (`.joblib`) — one file containing the full sklearn `Pipeline` |
| Explanations | **SHAP** (TreeExplainer / LinearExplainer); fallback described in §6.3 |
| API | **FastAPI** + **Uvicorn** + **Pydantic** (proposal said "Flask / FastAPI" — we choose FastAPI for auto-docs and validation) |
| Web form | Plain **HTML + CSS + vanilla JS**, served by FastAPI (no React, no build step) |
| API testing | **Postman** collection + **pytest** |
| Optional | `imbalanced-learn` (SMOTE) — only if class weights aren't enough |

`requirements.txt` (pin major versions; adjust if install fails):
```
pandas>=2.0
numpy>=1.24
openpyxl>=3.1
scikit-learn>=1.3
xgboost>=2.0
shap>=0.44
matplotlib>=3.7
seaborn>=0.13
joblib>=1.3
fastapi>=0.110
uvicorn[standard]>=0.27
pydantic>=2.5
jinja2>=3.1
pytest>=7.4
httpx>=0.27
jupyter
```

---

## 4. Methodology pipeline (the 7 steps from the proposal)

```
1 Collect → 2 Explore (EDA) → 3 Preprocess → 4 Engineer features → 5 Train & compare → 6 Evaluate & explain → 7 Deploy demo
```

### Step 1 — Collect
- `src/data.py::load_raw()` reads `data/raw/E Commerce Dataset.xlsx` (sheet `E Comm`) or a CSV.
- Print shape, dtypes, head; assert `Churn` exists and is 0/1.

### Step 2 — Explore (EDA) → `notebooks/01_eda.ipynb`
Must include (each chart saved to `reports/figures/` as PNG, named clearly):
1. Dataset overview table: rows, columns, dtypes, missing count & %, unique values.
2. **Churn balance**: bar chart of churn vs not churn with counts and %.
3. Missing-value bar chart.
4. Numeric features: histograms / KDE split by churn; box plots by churn.
5. Categorical features: **churn rate per category** (bar chart) — e.g. churn rate by `Complain`, `SatisfactionScore`, `PreferredPaymentMode`, `CityTier`, `MaritalStatus`, `PreferredLoginDevice`, `PreferedOrderCat`.
6. Tenure buckets (0–1, 2–6, 7–12, 13–24, 25+ months) vs churn rate.
7. Correlation heatmap of numeric features (+ correlation with `Churn`).
8. A short **"Key findings"** markdown cell: 5–8 bullet insights written in plain language, each backed by a number from the data (this directly serves Objective 2). **Never state a finding the data doesn't show.**

### Step 3 — Preprocess
**Golden rule: split first, then fit every transformer on the training set only** (no data leakage).
Implement as an sklearn `Pipeline` / `ColumnTransformer` so the **exact same steps run in the API**.

1. Drop `CustomerID` from features.
2. Normalise category labels (§2.3) — implement as a small custom transformer or a function applied in `prepare_features()` that **both training and API call**.
3. Train/test split: **80/20, `stratify=y`, `random_state=42`**. Save the split indices to `data/processed/split.json` so every model uses the identical test set.
4. Numeric pipeline: `SimpleImputer(strategy="median")` → `StandardScaler()` (scaling matters for LR and KNN; harmless for trees).
5. Categorical pipeline: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`.
6. Optional: add `MissingIndicator` for columns with many NaNs (missingness itself can be predictive — test whether it helps).

### Step 4 — Engineer features (`src/features.py`)
Implement as a **custom sklearn transformer** (`FeatureEngineer(BaseEstimator, TransformerMixin)`) placed **before** the ColumnTransformer, so the API gets them automatically. Candidate features (keep only those that help on CV):
- `CashbackPerOrder = CashbackAmount / (OrderCount + 1)`
- `CouponsPerOrder = CouponUsed / (OrderCount + 1)`
- `IsNewCustomer = Tenure <= 1`
- `RecentlyInactive = DaySinceLastOrder >= 7` (choose threshold from EDA)
- `LowSatisfactionAndComplaint = (SatisfactionScore <= 2) & (Complain == 1)` — check the actual direction of SatisfactionScore vs churn in EDA first; it may be counter-intuitive in this dataset. Don't assume.
Document each engineered feature (formula + reason) in the README and report.

> **Outcome (2026-12-07):** EDA showed recent buyers churn *more* (last order 0 days: 31.5% vs 11+ days: 7.1%), so
> `RecentlyInactive` was replaced by `OrderedInLastDay = DaySinceLastOrder <= 1`. CV kept `IsNewCustomer`,
> `OrderedInLastDay` and missing-value indicators; the others were rejected (`reports/feature_experiments.csv`).
> Explanation texts therefore say e.g. "Ordered today" / "Last order 12 days ago", and the direction comes from SHAP.

### Step 5 — Train & compare (`src/train.py` + `notebooks/02_modelling.ipynb`)
Train these 5 models (all with `random_state=42` where applicable), each wrapped in the same preprocessing pipeline:

| Role | Model | Imbalance handling | Light tuning grid (GridSearchCV / RandomizedSearchCV, 5-fold stratified, `scoring="f1"` or `"recall"`) |
|---|---|---|---|
| Baseline | `LogisticRegression(max_iter=1000)` | `class_weight="balanced"` | `C`: [0.01, 0.1, 1, 10] |
| Interpretable | `DecisionTreeClassifier` | `class_weight="balanced"` | `max_depth`: [3, 5, 8, None], `min_samples_leaf`: [1, 5, 20] |
| Ensemble | `RandomForestClassifier` | `class_weight="balanced"` | `n_estimators`: [200, 400], `max_depth`: [None, 10, 20] |
| Similarity | `KNeighborsClassifier` | (none built-in; rely on threshold tuning) | `n_neighbors`: [3, 5, 11, 21], `weights`: ["uniform", "distance"] |
| Boosting | `XGBClassifier(eval_metric="logloss")` | `scale_pos_weight = n_neg / n_pos` (from train set) | `n_estimators`: [200, 400], `max_depth`: [3, 5, 7], `learning_rate`: [0.05, 0.1] |

Also train `DummyClassifier(strategy="most_frequent")` as a sanity floor.

Tuning uses **only the training set** (cross-validation inside it). The test set is touched **once**, at the end, for the final comparison.

### 4.4 Class imbalance strategy
1. Default: class weights / `scale_pos_weight` as above.
2. **Decision threshold tuning**: for the chosen model, pick the probability threshold on **out-of-fold training predictions** (`cross_val_predict(..., method="predict_proba")`) that maximises F1 while keeping recall ≥ 0.80. Store it in model metadata. Don't tune the threshold on the test set.
3. SMOTE (via `imblearn.pipeline.Pipeline`) only as an optional experiment; if used, it must be inside the CV pipeline.

### Step 6 — Evaluate & explain (`src/evaluate.py` + notebook)
For **every** model on the **same held-out test set**:
- Accuracy, Precision, Recall, F1 (for churn class = 1), ROC-AUC
- Confusion matrix (TP, TN, FP, FN) — plot for each model
- ROC curves of all 5 models on **one** chart
- Precision-Recall curve for the best model
- Optional: 5-fold stratified CV mean ± std for each metric on the training set

Outputs:
- `reports/model_comparison.csv` and a formatted table in the notebook (sorted by Recall, then F1, then ROC-AUC).
- `reports/figures/confusion_matrix_<model>.png`, `roc_curves_all.png`, `pr_curve_best.png`.

**Model selection rule (from proposal):** best = strongest **Recall, F1-score and ROC-AUC** on the test set. If they disagree, prefer the model with the best F1 among those with recall ≥ 0.80; explain the choice in one paragraph.

**Feature ranking (Objective 4):**
- Random Forest / XGBoost `feature_importances_` (bar chart, top 15).
- **Permutation importance** on the test set for the best model (more trustworthy).
- **SHAP summary plot** for the best model.
- LR coefficients (sign = pushes churn up/down) — matches the proposal's "shows how each feature pushes churn up or down".
- Map one-hot columns back to original feature names when presenting (e.g. sum importances of `PreferredPaymentMode_*`).

**Why recall matters most** (put this sentence in the report): missing a real churner means losing that customer and their revenue, while a false alarm only costs a small retention offer.

### Step 7 — Deploy demo
- Save the best fitted pipeline to `models/churn_model.joblib`.
- Save `models/model_metadata.json`:
```json
{
  "model_name": "XGBoost",
  "trained_at": "2026-12-xxTxx:xx:xx",
  "threshold": 0.42,
  "risk_bands": {"low": [0.0, 0.30], "medium": [0.30, 0.60], "high": [0.60, 1.0]},
  "test_metrics": {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0, "roc_auc": 0},
  "feature_columns": ["Tenure", "PreferredLoginDevice", "..."],
  "numeric_ranges": {"Tenure": {"min": 0, "max": 61, "median": 9}, "...": {}},
  "categorical_values": {"PreferredPaymentMode": ["Debit Card", "Credit Card", "..."]},
  "sklearn_version": "x.y.z", "xgboost_version": "x.y.z"
}
```
  (Numbers above are placeholders — **fill from real training output; never invent metrics.**)
- `numeric_ranges` and `categorical_values` are computed from the **training data** and drive both API validation and the web form's dropdowns/limits.

---

## 5. Repository structure (create exactly this)

```
churn-prediction/
├── CLAUDE.md                    ← this file
├── README.md                    ← setup + run + screenshots (for teammates and graders)
├── requirements.txt
├── .gitignore                   ← ignore data/raw/*, .venv, __pycache__, .ipynb_checkpoints
├── data/
│   ├── raw/                     ← E Commerce Dataset.xlsx (not committed; Kaggle licence)
│   └── processed/               ← cleaned csv, split.json
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_modelling.ipynb       ← train, compare, tune
│   └── 03_explainability.ipynb  ← feature importance, SHAP, error analysis
├── src/
│   ├── __init__.py
│   ├── config.py                ← paths, RANDOM_STATE=42, TEST_SIZE=0.2, column lists, label maps
│   ├── data.py                  ← load_raw(), clean_labels(), split()
│   ├── features.py              ← FeatureEngineer transformer
│   ├── pipeline.py              ← build_preprocessor(), build_pipeline(model)
│   ├── train.py                 ← CLI: python -m src.train  → trains all, saves best + metadata + reports
│   ├── evaluate.py              ← metrics, plots, comparison table
│   └── explain.py               ← per-prediction top factors + human-readable text
├── models/
│   ├── churn_model.joblib
│   └── model_metadata.json
├── app/
│   ├── main.py                  ← FastAPI app
│   ├── schemas.py               ← Pydantic request/response models
│   ├── predictor.py             ← loads model once, predict + explain
│   ├── templates/index.html     ← web form + result card
│   └── static/style.css, app.js
├── reports/
│   ├── model_comparison.csv
│   └── figures/*.png
├── postman/
│   └── churn_api.postman_collection.json
└── tests/
    ├── test_pipeline.py         ← pipeline fits, no leakage, predicts on 1 row
    └── test_api.py              ← /health, /predict valid & invalid input
```

The notebooks should **import from `src/`** rather than duplicating code, so the notebook results and the API use the same logic. For Colab, add a first cell that installs requirements and lets the user upload the dataset.

---

## 6. The demo app

### 6.1 API endpoints (FastAPI)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serves the web form (HTML page) |
| `GET` | `/health` | `{"status": "ok", "model_loaded": true}` |
| `GET` | `/model-info` | model name, threshold, test metrics, feature list, allowed values/ranges (from metadata) |
| `POST` | `/predict` | one customer → prediction |
| `POST` | `/predict/batch` | list of customers → list of predictions (optional, nice for demo) |
| `GET` | `/docs` | auto Swagger UI (FastAPI built-in) — show this in the presentation |

### 6.2 `/predict` contract

**Request** (field names = dataset column names, so no mapping bugs):
```json
{
  "CustomerID": 1042,
  "Tenure": 2,
  "PreferredLoginDevice": "Mobile Phone",
  "CityTier": 1,
  "WarehouseToHome": 15,
  "PreferredPaymentMode": "Debit Card",
  "Gender": "Male",
  "HourSpendOnApp": 3,
  "NumberOfDeviceRegistered": 4,
  "PreferedOrderCat": "Laptop & Accessory",
  "SatisfactionScore": 3,
  "MaritalStatus": "Single",
  "NumberOfAddress": 2,
  "Complain": 1,
  "OrderAmountHikeFromlastYear": 15,
  "CouponUsed": 1,
  "OrderCount": 2,
  "DaySinceLastOrder": 12,
  "CashbackAmount": 140
}
```
- `CustomerID` optional (display only, never fed to the model).
- Numeric fields may be `null` → the pipeline's imputer handles them (mirrors real missing data).
- Validate with Pydantic: types, `CityTier ∈ {1,2,3}`, `SatisfactionScore ∈ 1..5`, `Complain ∈ {0,1}`, non-negative numbers, categorical values from the allowed list (after label normalisation, so `"COD"` is accepted and mapped). Return **422** with a clear message on bad input.

**Response:**
```json
{
  "customer_id": 1042,
  "churn_probability": 0.82,
  "prediction": 1,
  "label": "Churn",
  "risk_level": "HIGH",
  "threshold": 0.42,
  "top_factors": [
    {"feature": "Tenure", "value": 2, "impact": 0.31, "direction": "increases_risk", "text": "Short tenure (2 months)"},
    {"feature": "Complain", "value": 1, "impact": 0.22, "direction": "increases_risk", "text": "Complaint filed recently"},
    {"feature": "DaySinceLastOrder", "value": 12, "impact": 0.12, "direction": "increases_risk", "text": "No order in the last 12 days"}
  ],
  "suggested_action": "Send a retention offer",
  "model_name": "XGBoost"
}
```

### 6.3 Explanations ("top factors") — `src/explain.py`
- Primary: **SHAP** values for the single input row (TreeExplainer for RF/XGBoost/DT, LinearExplainer for LR). Sum SHAP values of one-hot columns back to the original feature. Return the **top 3 features pushing churn up** (or top 3 by absolute impact if the risk is low, phrased as "reasons to stay").
- Fallback if SHAP is unavailable/slow: for XGBoost use `booster.predict(DMatrix, pred_contribs=True)`; for LR use `coef × scaled value`; otherwise compare the input with the training median and use global importance.
- Turn each factor into plain English with a template map, e.g.:
  - `Tenure` → `"Short tenure ({v} months)"` / `"Long tenure ({v} months)"`
  - `Complain=1` → `"Complaint filed recently"`
  - `DaySinceLastOrder` → `"No order in the last {v} days"` / `"Ordered recently ({v} days ago)"`
  - `CashbackAmount` → `"Low cashback ({v})"` / `"High cashback ({v})"`
  - `SatisfactionScore` → `"Satisfaction score {v}/5"`
  - `PreferredPaymentMode` → `"Pays by {v}"`, etc.
  "Short/long", "low/high" are decided by comparing with the training median.

### 6.4 Risk level + suggested action
| Risk | Probability | Suggested action |
|---|---|---|
| LOW | < 0.30 | No action — keep normal engagement |
| MEDIUM | 0.30 – 0.60 | Send a reminder / personalised recommendation |
| HIGH | ≥ 0.60 | Send a retention offer (discount/cashback) and a support call |

Bands live in `model_metadata.json` so we can change them without code changes. Refine the action text with the top factor where obvious (e.g. complaint → "contact customer support to resolve the complaint").

### 6.5 Web form (`app/templates/index.html`)
- One page, two columns: **form on the left, result card on the right** (stacks on mobile).
- Group the inputs using the proposal's groups: **Activity, Satisfaction, Value, Profile**, plus "Other".
- Dropdowns for categoricals (values from `/model-info`), number inputs with min/max from training ranges.
- Buttons: **Predict**, **Fill example: high-risk customer**, **Fill example: loyal customer**, **Reset**.
  (Pick the two example customers from the **test set** — one true churner predicted HIGH, one non-churner predicted LOW — and store them in `app/static/examples.json`.)
- Result card exactly like §1.5: customer ID, big risk badge (colour-coded), probability bar/gauge, top factors list, suggested action.
- A second tab/section **"Model report"**: comparison table of the 5 models, confusion matrix, ROC curves, feature-importance chart (serve the PNGs from `reports/figures`). Great for the live demo.
- Footer: "CSE440 · Customer Churn Prediction · Demo — not for real business decisions".
- Design: clean and distinctive — **avoid the generic default blue-and-black look**; use one accent colour, clear typography, good spacing. No external CDN required (must work offline in class).

### 6.6 Running
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train                                     # trains all models, writes models/ and reports/
uvicorn app.main:app --reload                           # open http://127.0.0.1:8000
pytest -q
```
The API must load the model **once at startup** and fail with a clear message if `models/churn_model.joblib` is missing ("run `python -m src.train` first").

### 6.7 Postman
`postman/churn_api.postman_collection.json` with requests: Health, Model info, Predict — high risk, Predict — low risk, Predict — invalid input (expect 422), Batch predict. Use a `{{base_url}}` variable (`http://127.0.0.1:8000`). Add simple Postman tests (status code, `churn_probability` between 0 and 1). Take screenshots for the report.

---

## 7. Work plan (7 weeks, from the proposal) — Claude's checklist

Work **phase by phase**. At the end of each phase, show us results (numbers, charts) and wait for a go-ahead before the next big phase.

- [ ] **Week 1 — Dataset collection**: repo skeleton, `requirements.txt`, `config.py`, `data.py` loader, dataset sanity check.
- [ ] **Week 2 — Preprocessing**: label normalisation, split + `split.json`, preprocessing pipeline, `test_pipeline.py`.
- [ ] **Week 3 — EDA**: `01_eda.ipynb` with all charts in §4 Step 2 and the "Key findings" cell.
- [ ] **Weeks 4–5 — Model development**: feature engineering, 5 models + dummy, tuning, threshold selection, comparison table.
- [ ] **Week 6 — Evaluation & API demo**: all metrics/plots, feature ranking, SHAP, save best model + metadata, FastAPI app, web form, Postman collection, `test_api.py`.
- [ ] **Week 7 — Documentation & report**: README with screenshots, report material (see §8), presentation material.

### Definition of done
- `python -m src.train` runs end-to-end from the raw file with no manual steps and reproduces the same metrics (seed 42).
- All 5 models evaluated on the identical test set; comparison table and plots saved.
- Best model + preprocessing saved in one joblib file; API loads it and serves predictions with top factors.
- Web form works offline; both example buttons produce sensible results.
- `pytest` passes; Postman collection runs green.
- README lets a teammate go from `git clone` to running demo in < 10 minutes.

---

## 8. Deliverables (from the proposal) and what Claude should prepare for each

| Deliverable | Claude's job |
|---|---|
| **Code repository** | GitHub-ready repo (structure in §5), notebooks for EDA + training, clean `src/`, README |
| **Trained model** | `models/churn_model.joblib` + `model_metadata.json` |
| **Demo system** | FastAPI + web form returning churn risk; Postman collection + screenshots |
| **Final report (PDF)** | Write `reports/report_material.md` with: problem, data (+ EDA findings), methods (preprocessing, features, 5 algorithms), results (comparison table, confusion matrices, ROC, top features), discussion of the chosen model, **limitations**, future work. Use only real numbers from our runs. |
| **Presentation** | `reports/presentation_outline.md`: slide-by-slide outline (same 5-part roadmap: Introduction → Data → Method → Evaluation → Plan/Results) + which figure goes on each slide + demo script. If asked to build the PowerPoint: advanced, distinctive design (not a basic template, not the default blue-and-black), and use **Morph** and other transitions so the audience can follow what comes after what. |
| **Documentation** | Setup instructions, screenshots (form, result card, Swagger `/docs`, Postman), explanation of key components |

### Limitations to discuss honestly in the report
- Single public dataset from one (anonymous) company; may not generalise.
- Class imbalance; metrics depend on the chosen threshold.
- `Gender` and `MaritalStatus` are personal attributes — mention fairness; optionally test whether dropping them changes performance.
- Snapshot data, no time dimension → not true real-time prediction.
- Local demo only, not a hosted production system.

### Future work (from the proposal)
Advanced models (deep learning, tuned ensembles) · full hosted web deployment · real-time scoring as new data arrives · retention recommender suggesting the best offer per customer.

---

## 9. Rules for Claude while working on this project

1. **No fake data, no fake numbers.** Every metric, chart and finding must come from actually running code on the real dataset. If you can't run something, say so.
2. **No data leakage.** Split before fitting anything; imputers/scalers/encoders/feature engineering/threshold tuning use training data only; the test set is used once for the final comparison.
3. **Same preprocessing everywhere.** Training, evaluation and the API all go through the same saved `Pipeline`. Never re-implement preprocessing by hand inside the API.
4. **Reproducible:** `RANDOM_STATE = 42` everywhere; record library versions in metadata.
5. **Keep it simple.** Small, readable functions with docstrings and type hints. No databases, auth, Docker, cloud deploy or front-end frameworks unless we ask.
6. **Explain as you go**, briefly: we must be able to defend every choice in the viva. When you make a decision (e.g. median imputation, threshold 0.42), add a one-line reason in a comment or markdown cell.
7. **Wording:** label everything "CSE440 · Customer Churn Prediction". Follow the proposal's vocabulary ("prediction model", "supervised classification", "churn / not churn", "retention"). Keep the UI text business-friendly.
8. **Ask before** changing the tech stack, the 5 algorithms, the metrics, or the selection rule — these were promised in the proposal.
9. **Commit-sized steps:** after each meaningful piece works, summarise what changed and what to run to check it.
10. If the dataset differs from §2 (columns, values), update §2 of this file and tell us.

---

## 10. Quick reference

- Target: `Churn` (1 = churn, 0 = not churn)
- Drop: `CustomerID`
- Split: 80/20 stratified, seed 42
- Models: LR (baseline), Decision Tree, Random Forest, KNN, XGBoost (+ Dummy floor)
- Metrics: Accuracy, Precision, Recall, F1, Confusion matrix, ROC-AUC; **recall first**
- Selection: best Recall + F1 + ROC-AUC on the same test set
- Saved artefacts: `models/churn_model.joblib`, `models/model_metadata.json`
- Demo: `uvicorn app.main:app --reload` → http://127.0.0.1:8000 (form) and /docs (API)
- Output per customer: probability, risk level (LOW/MEDIUM/HIGH), top 3 factors, suggested action
