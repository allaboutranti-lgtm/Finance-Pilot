"""
api/main.py — Production FastAPI ML Model Serving API (v1.0)

Concepts you will learn here:
1. Serving local ML models over HTTP REST APIs (decoupled from Streamlit UI!)
2. Strict request & response validation with Pydantic models
3. Auto-generated OpenAPI / Swagger interactive docs at http://localhost:8000/docs
4. Clean health checks (/health) used by Docker, Kubernetes, and load balancers
"""

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

import db
from ml import anomalies, categorizer, forecaster

app = FastAPI(
    title="Finance Pilot ML API",
    description=(
        "Production REST API serving Finance Pilot's local scikit-learn categorizer, "
        "Isolation Forest anomaly detector, and time-series spending forecaster."
    ),
    version="1.0.0",
)

SAMPLE_DATA_PATH = Path(__file__).parent.parent / "data" / "sample_expenses.csv"


def _ensure_ready() -> None:
    db.init_db()
    db.seed_sample_data_if_empty(SAMPLE_DATA_PATH)


class PredictCategoryRequest(BaseModel):
    merchant: str = Field(..., examples=["SQ *BLUE BOTTLE COFFEE"])
    item: str = Field(..., examples=["Iced Oat Latte"])
    amount: float = Field(..., gt=0, examples=[6.25])


class CategoryProbability(BaseModel):
    category: str
    probability: float


class PredictCategoryResponse(BaseModel):
    predicted_category: str
    confidence: float
    top_3: list[CategoryProbability]


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Liveness and model readiness endpoint."""
    _ensure_ready()
    tx_count = len(db.get_all_transactions())
    return {
        "status": "ok",
        "version": "1.0.0",
        "transactions_in_db": tx_count,
        "categorizer_model_ready": categorizer.model_exists(),
    }


@app.post("/predict-category", response_model=PredictCategoryResponse)
def predict_category_endpoint(payload: PredictCategoryRequest) -> PredictCategoryResponse:
    """Predict a transaction's spending category using the local scikit-learn pipeline."""
    _ensure_ready()
    if not categorizer.model_exists():
        categorizer.train_categorizer(db.get_all_transactions())

    pred_cat, pred_conf, top3 = categorizer.predict_category(
        merchant=payload.merchant,
        item=payload.item,
        amount=payload.amount,
    )
    return PredictCategoryResponse(
        predicted_category=pred_cat,
        confidence=round(pred_conf, 4),
        top_3=[
            CategoryProbability(category=cat, probability=round(prob, 4))
            for cat, prob in top3
        ],
    )


@app.get("/anomalies")
def anomalies_endpoint(
    contamination: float = Query(default=0.05, ge=0.02, le=0.25),
    min_pct_increase: float = Query(default=10.0, ge=1.0, le=200.0),
) -> dict[str, Any]:
    """Run item price-inflation tracking and Isolation Forest spending anomaly detection."""
    _ensure_ready()
    df = db.get_all_transactions()
    spikes = anomalies.detect_price_spikes(df, min_pct_increase=min_pct_increase)
    outliers = anomalies.detect_spending_anomalies(df, contamination=contamination)
    return {
        "price_spikes": spikes.to_dict(orient="records") if not spikes.empty else [],
        "spending_anomalies": outliers.to_dict(orient="records") if not outliers.empty else [],
    }


@app.get("/forecast")
def forecast_endpoint(
    horizon_weeks: int = Query(default=4, ge=1, le=12),
) -> dict[str, Any]:
    """Run the chronological time-series Gradient Boosted spending forecaster."""
    _ensure_ready()
    df = db.get_all_transactions()
    res = forecaster.forecast_spending(df, horizon_weeks=horizon_weeks)
    if not res["ready"]:
        return res

    return {
        "ready": True,
        "weeks_available": res["weeks_available"],
        "train_weeks": res["train_weeks"],
        "test_weeks": res["test_weeks"],
        "ml_mae": res["ml_mae"],
        "baseline_mae": res["baseline_mae"],
        "ml_mape": res["ml_mape"],
        "beats_baseline": res["beats_baseline"],
        "projected_30d": res["projected_30d"],
        "band_30d": res["band_30d"],
        "forecast_weeks": res["forecast_df"].to_dict(orient="records"),
        "category_forecast": res["category_forecast"].to_dict(orient="records"),
    }


@app.get("/transactions")
def list_transactions(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    """Return recent saved transactions from SQLite."""
    _ensure_ready()
    df = db.get_all_transactions().head(limit)
    return {"count": len(df), "transactions": df.to_dict(orient="records")}
