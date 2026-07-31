"""
FastAPI backend for the Student Exam Score prediction service.

Run from inside the backend/ folder:
    uvicorn main:app --reload --port 8000

Expects trained artifacts (created by ../train_model.py) inside ./models/:
    model_linear_regression.pkl
    model_random_forest.pkl
    model_metrics.pkl
    schema_info.pkl
    feature_importance.pkl
"""

import os
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = FastAPI(title="Student Exam Score Prediction API", version="1.0.0")

# Allow the Streamlit frontend (running on a different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Load artifacts once at startup
# ---------------------------------------------------------------------------
_artifacts = {}


@app.on_event("startup")
def load_artifacts():
    required = [
        "model_linear_regression.pkl",
        "model_random_forest.pkl",
        "model_metrics.pkl",
        "schema_info.pkl",
        "feature_importance.pkl",
    ]
    missing = [f for f in required if not os.path.exists(os.path.join(MODELS_DIR, f))]
    if missing:
        raise RuntimeError(
            f"Missing model artifacts in {MODELS_DIR}: {missing}\n"
            f"Run `python train_model.py` from the project root first."
        )

    _artifacts["linreg"] = joblib.load(os.path.join(MODELS_DIR, "model_linear_regression.pkl"))
    _artifacts["rf"] = joblib.load(os.path.join(MODELS_DIR, "model_random_forest.pkl"))
    _artifacts["metrics"] = joblib.load(os.path.join(MODELS_DIR, "model_metrics.pkl"))
    _artifacts["schema"] = joblib.load(os.path.join(MODELS_DIR, "schema_info.pkl"))
    _artifacts["importance"] = joblib.load(os.path.join(MODELS_DIR, "feature_importance.pkl"))
    print("Model artifacts loaded successfully.")


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class StudentProfile(BaseModel):
    study_hours: float = Field(..., ge=0)
    attendance: float = Field(..., ge=0, le=100)
    previous_score: float = Field(..., ge=0, le=100)
    sleep_hours: float = Field(..., ge=0)
    tutoring: str
    part_time_job_hours: float = Field(..., ge=0)

    class Config:
        json_schema_extra = {
            "example": {
                "study_hours": 3.5,
                "attendance": 90.0,
                "previous_score": 75.0,
                "sleep_hours": 7.0,
                "tutoring": "Yes",
                "part_time_job_hours": 2.0,
            }
        }


class PredictionResponse(BaseModel):
    model_used: str
    predicted_exam_score: float


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "message": "Student Exam Score Prediction API is running"}


@app.get("/schema")
def get_schema():
    """Feature names, categories, and numeric ranges - used to build the frontend form."""
    return _artifacts["schema"]


@app.get("/metrics")
def get_metrics():
    """Evaluation metrics (RMSE, MAE, R^2) for both trained models."""
    return _artifacts["metrics"]


@app.get("/feature-importance")
def get_feature_importance():
    """Random Forest feature importances."""
    df = _artifacts["importance"]
    return df.to_dict(orient="records")


@app.post("/predict", response_model=PredictionResponse)
def predict(profile: StudentProfile, model: Literal["linreg", "rf"] = "rf"):
    if model not in ("linreg", "rf"):
        raise HTTPException(status_code=400, detail="model must be 'linreg' or 'rf'")

    pipeline = _artifacts["linreg"] if model == "linreg" else _artifacts["rf"]
    model_name = "Linear Regression" if model == "linreg" else "Random Forest"

    input_df = pd.DataFrame([profile.model_dump()])

    try:
        pred = float(pipeline.predict(input_df)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

    # Exam scores are typically bounded 0-100; clip for a sane display value
    pred_clipped = max(0.0, min(100.0, pred))

    return PredictionResponse(
        model_used=model_name,
        predicted_exam_score=round(pred_clipped, 2),
    )
