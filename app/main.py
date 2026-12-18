"""FastAPI app: REST API + web form for CSE440 · Customer Churn Prediction.

    uvicorn app.main:app --reload      ->  http://127.0.0.1:8000  (form)   /docs  (Swagger UI)
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.predictor import FULL_REQUIRED, MissingFieldsError, Predictor
from app.schemas import BatchIn, BatchOut, CustomerIn, PredictionOut
from src import config

APP_DIR = Path(__file__).resolve().parent
FIGURES_FOR_REPORT = [
    ("model_comparison.png", "Recall, F1 and ROC-AUC of every model on the same test set"),
    ("roc_curves_all.png", "ROC curves of all five models"),
    ("confusion_matrices_all.png", "Confusion matrices on the test set", True),
    ("pr_curve_best.png", "Precision–recall curve of the chosen model"),
    ("permutation_importance_best.png", "Which customer fields matter most (permutation importance)"),
    ("shap_summary_best.png", "How each field pushes churn up or down (SHAP)"),
    ("eda_tenure_buckets.png", "Churn rate by tenure (EDA)"),
    ("eda_correlation.png", "Correlation with churn (EDA)", True),
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model ONCE at startup; fails with a clear message if `python -m src.train` hasn't been run.
    app.state.predictor = Predictor()
    yield


app = FastAPI(
    title="CSE440 · Customer Churn Prediction API",
    description=(
        "Predicts whether an e-commerce customer is likely to churn, with a risk level, the top factors "
        "behind the prediction and a suggested retention action. Demo — not for real business decisions."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=config.FIGURES_DIR), name="figures")
templates = Jinja2Templates(directory=APP_DIR / "templates")


@app.exception_handler(RequestValidationError)
async def readable_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """422 with one clear line per bad field, e.g. {"field": "CityTier", "message": "Input should be 1, 2 or 3"}."""
    details = []
    for err in exc.errors():
        loc = [str(p) for p in err.get("loc", []) if p not in ("body",)]
        msg = err.get("msg", "invalid value").removeprefix("Value error, ")
        details.append({"field": ".".join(loc) or "body", "message": msg})
    return JSONResponse(status_code=422, content=jsonable_encoder({"error": "Invalid input", "details": details}))


@app.exception_handler(MissingFieldsError)
async def missing_fields_error(request: Request, exc: MissingFieldsError) -> JSONResponse:
    """422 in the same format, one line per missing key field (prefixed with the customer index for batches)."""
    batch = request.url.path.endswith("/batch")
    details = [{"field": f"customers.{i}.{f}" if batch else f, "message": "Field required (needed for a prediction)"}
               for i, fields in exc.missing.items() for f in fields]
    return JSONResponse(status_code=422, content={"error": "Invalid input", "details": details})


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index(request: Request):
    # ?v=<last change time> makes the browser reload app.js / style.css after every update (no stale cache)
    version = int(max((APP_DIR / "static" / f).stat().st_mtime for f in ("app.js", "style.css")))
    return templates.TemplateResponse(request, "index.html",
                                      {"title": "CSE440 · Customer Churn Prediction", "asset_version": version})


@app.get("/health", tags=["status"])
def health(request: Request) -> dict:
    return {"status": "ok", "model_loaded": getattr(request.app.state, "predictor", None) is not None}


@app.get("/model-info", tags=["model"])
def model_info(request: Request) -> dict:
    """Model name, threshold, test metrics, the model comparison and the allowed input values/ranges."""
    m = request.app.state.predictor.metadata
    keys = [
        "project", "model_name", "selection_reason", "trained_at", "threshold", "risk_bands", "best_params",
        "test_metrics", "confusion_matrix", "cv_metrics", "comparison", "feature_columns", "numeric_ranges",
        "categorical_values", "label_aliases", "feature_groups", "engineered_features", "missing_indicators",
        "global_importance", "n_train", "n_test", "sklearn_version", "xgboost_version",
    ]
    info = {k: m.get(k) for k in keys}
    q = request.app.state.predictor.quick
    info["full_required_fields"] = FULL_REQUIRED
    info["quick_model"] = None if q is None else {
        k: q["metadata"].get(k) for k in ("model_name", "fields", "threshold", "test_metrics", "oof_metrics", "selection")}
    info["discount_policy"] = config.DISCOUNT_POLICY
    info["figures"] = [{"file": f[0], "url": f"/figures/{f[0]}", "caption": f[1], "wide": len(f) > 2}
                       for f in FIGURES_FOR_REPORT if (config.FIGURES_DIR / f[0]).exists()]
    return info


@app.post("/predict", response_model=PredictionOut, tags=["prediction"])
def predict(customer: CustomerIn, request: Request) -> dict:
    """Predict churn for one customer.

    Send all fields for the full model, or only the quick model's key fields (see `/model-info` →
    `quick_model.fields`) for a faster, slightly less accurate prediction."""
    return request.app.state.predictor.predict_one(customer.model_dump())


@app.post("/predict/batch", response_model=BatchOut, tags=["prediction"])
def predict_batch(batch: BatchIn, request: Request) -> dict:
    """Predict churn for a list of customers (up to 1,000)."""
    preds = request.app.state.predictor.predict_many([c.model_dump() for c in batch.customers])
    return {"count": len(preds), "predictions": preds}
