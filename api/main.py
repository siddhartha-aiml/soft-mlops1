"""FastAPI inference service for the disaster-tweet classifier."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "model.joblib"))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", ROOT / "models" / "metrics.json"))

app = FastAPI(
    title="Disaster Tweet Classifier",
    version="1.0.0",
    description="Logistic-regression classifier that predicts whether a tweet describes a real disaster.",
)

_model = None
_metrics: dict = {}


def get_model():
    global _model, _metrics
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact not found at {MODEL_PATH}. Run training first.",
            )
        _model = joblib.load(MODEL_PATH)
        if METRICS_PATH.exists():
            with open(METRICS_PATH) as f:
                _metrics = json.load(f)
    return _model


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Tweet text to classify")


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1)


class PredictResponse(BaseModel):
    text: str
    label: int
    label_name: str
    probability: float


@app.on_event("startup")
def _warmup() -> None:
    if MODEL_PATH.exists():
        get_model()


@app.get("/")
def root() -> dict:
    return {
        "service": "disaster-tweet-classifier",
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
        "endpoints": ["/health", "/metrics", "/predict", "/predict/batch"],
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/metrics")
def metrics() -> dict:
    get_model()
    return _metrics


def _predict_one(model, text: str) -> PredictResponse:
    cleaned = clean_text(text)
    proba = float(model.predict_proba([cleaned])[0, 1])
    label = int(proba >= 0.5)
    return PredictResponse(
        text=text,
        label=label,
        label_name="disaster" if label == 1 else "not_disaster",
        probability=proba,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    model = get_model()
    return _predict_one(model, req.text)


@app.post("/predict/batch", response_model=List[PredictResponse])
def predict_batch(req: BatchPredictRequest) -> List[PredictResponse]:
    model = get_model()
    return [_predict_one(model, t) for t in req.texts]
