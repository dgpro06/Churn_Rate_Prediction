"""Project-wide settings for CSE440 · Customer Churn Prediction.

Every path, seed and column list lives here so notebooks, training and the API
all agree on the same definitions.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

RAW_XLSX: Path = RAW_DIR / "E Commerce Dataset.xlsx"
RAW_SHEET: str = "E Comm"  # the other sheet is the data dictionary
SPLIT_FILE: Path = PROCESSED_DIR / "split.json"
MODEL_FILE: Path = MODELS_DIR / "churn_model.joblib"
METADATA_FILE: Path = MODELS_DIR / "model_metadata.json"
QUICK_MODEL_FILE: Path = MODELS_DIR / "churn_model_quick.joblib"  # same model type, key fields only (src/quick_model.py)
QUICK_METADATA_FILE: Path = MODELS_DIR / "model_quick_metadata.json"

# --- Reproducibility ---------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2  # 80/20 split, stratified on the target

# --- Columns (original Kaggle spelling kept on purpose, e.g. "PreferedOrderCat") ---
ID_COL: str = "CustomerID"
TARGET: str = "Churn"

NUMERIC_COLS: list[str] = [
    "Tenure",
    "CityTier",  # ordinal 1-3, treated as a number
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",  # ordinal 1-5
    "NumberOfAddress",
    "Complain",  # 0/1 flag
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]

CATEGORICAL_COLS: list[str] = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
]

FEATURE_COLS: list[str] = NUMERIC_COLS + CATEGORICAL_COLS
EXPECTED_COLUMNS: list[str] = [ID_COL, TARGET] + FEATURE_COLS

# --- Label normalisation (same meaning, different spelling in the raw data) ---
LABEL_MAPS: dict[str, dict[str, str]] = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
}

# --- Feature groups from the proposal (used in EDA charts and the report) ---
FEATURE_GROUPS: dict[str, list[str]] = {
    "Activity": ["Tenure", "OrderCount", "DaySinceLastOrder", "HourSpendOnApp"],
    "Satisfaction": ["SatisfactionScore", "Complain"],
    "Value": ["CashbackAmount", "CouponUsed", "OrderAmountHikeFromlastYear"],
    "Profile": ["PreferredPaymentMode", "PreferredLoginDevice", "CityTier"],
}

# --- Suggested retention discount (a BUSINESS RULE, not learned from data) ---
# The dataset says nothing about how customers react to discounts, so the size of the offer is a
# transparent, adjustable rule: bigger risk -> bigger offer; new customers (the highest-churn group in
# the EDA: 52% churn in the first month) get a little extra; never above max_pct.
DISCOUNT_POLICY: dict = {
    "tiers": [  # [probability from, discount %] - the highest tier reached applies
        [0.00, 0],
        [0.30, 5],
        [0.60, 10],
        [0.80, 15],
    ],
    "new_customer_months": 1,  # Tenure <= this counts as a new customer
    "new_customer_bonus_pct": 5,
    "max_pct": 20,
}
