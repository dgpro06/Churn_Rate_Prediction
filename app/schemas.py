"""Pydantic request/response models for the churn API.

Field names are the dataset's column names (original spelling kept), so there is no mapping layer to get wrong.
Allowed category values and numeric upper limits come from models/model_metadata.json (computed on the
training data), so the API only accepts inputs the model has seen the like of.
"""
from __future__ import annotations

import json
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from src import config


def _load_metadata() -> dict:
    try:
        return json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


_META = _load_metadata()
NUMERIC_RANGES: dict[str, dict] = _META.get("numeric_ranges", {})
CATEGORY_VALUES: dict[str, list[str]] = _META.get("categorical_values", {})


def _accepted_labels(field: str) -> dict[str, str]:
    """lower-case input -> canonical label, including aliases such as 'COD' -> 'Cash on Delivery'."""
    accepted = {v.lower(): v for v in CATEGORY_VALUES.get(field, [])}
    for alias, canonical in config.LABEL_MAPS.get(field, {}).items():
        accepted[alias.lower()] = canonical
    return accepted


EXAMPLE_REQUEST = {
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
    "CashbackAmount": 140,
}


class CustomerIn(BaseModel):
    """One customer. Every field is optional here; the predictor decides which model can be used:

    - all of FULL_REQUIRED given -> full model (18 fields; a missing number is imputed as in training)
    - otherwise the quick model's key fields must all be given -> quick model
    - otherwise 422 listing the missing key fields
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_REQUEST})

    CustomerID: Optional[int] = Field(None, ge=0, description="Display only — never used by the model")
    # Activity
    Tenure: Optional[float] = Field(None, ge=0, description="Months with the company")
    OrderCount: Optional[float] = Field(None, ge=0, description="Orders in the last month")
    DaySinceLastOrder: Optional[float] = Field(None, ge=0, description="Days since the last order")
    HourSpendOnApp: Optional[float] = Field(None, ge=0, description="Hours spent on the app/website")
    # Satisfaction
    SatisfactionScore: Optional[int] = Field(None, ge=1, le=5, description="1 (low) to 5 (high)")
    Complain: Optional[Literal[0, 1]] = Field(None, description="1 if a complaint was raised last month")
    # Value
    CashbackAmount: Optional[float] = Field(None, ge=0, description="Average cashback last month")
    CouponUsed: Optional[float] = Field(None, ge=0, description="Coupons used last month")
    OrderAmountHikeFromlastYear: Optional[float] = Field(None, ge=0, description="% growth in order amount")
    # Profile
    PreferredPaymentMode: Optional[str] = None
    PreferredLoginDevice: Optional[str] = None
    CityTier: Optional[Literal[1, 2, 3]] = None
    # Other
    Gender: Optional[str] = None
    MaritalStatus: Optional[str] = None
    PreferedOrderCat: Optional[str] = Field(None, description="Preferred order category (original column spelling)")
    NumberOfDeviceRegistered: Optional[int] = Field(None, ge=1)
    NumberOfAddress: Optional[int] = Field(None, ge=1)
    WarehouseToHome: Optional[float] = Field(None, ge=0, description="Distance warehouse -> home (km)")

    @field_validator(*config.CATEGORICAL_COLS, mode="before")
    @classmethod
    def normalise_category(cls, v, info: ValidationInfo):
        if v is None:  # not given: allowed when the quick model can be used (checked in the predictor)
            return None
        if not isinstance(v, str) or not v.strip():
            raise ValueError("must be a non-empty text value")
        accepted = _accepted_labels(info.field_name)
        if not accepted:  # metadata not available: accept as-is (pipeline normalises labels too)
            return v.strip()
        key = v.strip().lower()
        if key not in accepted:
            raise ValueError(f"'{v}' is not allowed; use one of {sorted(set(accepted.values()))}")
        return accepted[key]

    @field_validator(*config.NUMERIC_COLS)
    @classmethod
    def within_training_range(cls, v, info: ValidationInfo):
        rng = NUMERIC_RANGES.get(info.field_name)
        if v is not None and rng and v > rng["max"]:
            raise ValueError(
                f"{v} is above the largest value seen in training ({rng['max']:g}); "
                "the model cannot make a reliable prediction for it"
            )
        return v


class Factor(BaseModel):
    feature: str
    value: Optional[float | str] = None
    impact: float = Field(description="SHAP contribution in log-odds (+ pushes towards churn)")
    direction: Literal["increases_risk", "decreases_risk"]
    text: str


class Discount(BaseModel):
    percent: int = Field(ge=0, le=100, description="Suggested one-off discount on the next order")
    reason: str = Field(description="Why this size (business rule in src/config.py, not learned from data)")


class PredictionOut(BaseModel):
    customer_id: Optional[int] = None
    churn_probability: float = Field(ge=0, le=1)
    prediction: Literal[0, 1]
    label: Literal["Churn", "Not churn"]
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    threshold: float
    top_factors: list[Factor]
    suggested_action: str
    suggested_discount: Discount
    model_name: str
    model_used: Literal["full", "quick"] = Field(description="full = all 18 fields; quick = key fields only")
    fields_used: int


class BatchIn(BaseModel):
    customers: list[CustomerIn] = Field(..., min_length=1, max_length=1000)


class BatchOut(BaseModel):
    count: int
    predictions: list[PredictionOut]
