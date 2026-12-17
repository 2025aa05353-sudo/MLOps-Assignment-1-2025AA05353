"""
===============================================================================
File:        src/serve.py
Project:     Heart Disease Prediction MLOps Pipeline
Name:        Sheetal Prakash Baranwal
Student ID:  2025AA05353
Description: FastAPI inference service exposing liveness (/live), readiness/health
             (/health), prediction (/predict), and Prometheus metrics (/metrics)
             endpoints with request timing and structured logging.
===============================================================================
"""
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import time
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field

# Author identifier attached to logs, response headers, and API responses
AUTHOR_LABEL = "Sheetal Prakash Baranwal (Student ID : 2025AA05353)"

# Configure structured logging format for the inference service
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("heart-disease-api")

# Path to serialized model artifact (can be overridden via MODEL_PATH env var)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))

# Prometheus counter tracking predictions per predicted class label
PREDICTION_COUNTER = Counter(
    "heart_predictions_total",
    "Total heart disease predictions served",
    ["predicted_class"],
)
# Prometheus histogram measuring request inference latency in seconds
REQUEST_LATENCY = Histogram(
    "heart_inference_latency_seconds",
    "Inference latency in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
)

# Shared runtime dictionary holding the loaded model pipeline
state = {"model": None}


def load_model_artifact():
    # Load model artifact from disk if present; log a warning if missing
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
        logger.info("Loaded model artifact from %s (%s)", MODEL_PATH, AUTHOR_LABEL)
    else:
        logger.warning("Model artifact not found at %s", MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model artifact once when the FastAPI application starts up
    load_model_artifact()
    yield


# Initialize FastAPI app and mount Prometheus metrics endpoint at /metrics
app = FastAPI(
    title="Heart Disease Prediction API",
    version="1.0.0",
    description=f"Developed by {AUTHOR_LABEL}",
    lifespan=lifespan,
)
app.mount("/metrics", make_asgi_app())


class PatientFeatures(BaseModel):
    # Schema and validation bounds for patient clinical input features
    age: float = Field(..., ge=1, le=120, json_schema_extra={"example": 54})
    sex: int = Field(..., ge=0, le=1, json_schema_extra={"example": 1})
    cp: int = Field(..., ge=1, le=4, json_schema_extra={"example": 4})
    trestbps: float = Field(..., ge=50, le=260, json_schema_extra={"example": 140})
    chol: float = Field(..., ge=50, le=650, json_schema_extra={"example": 239})
    fbs: int = Field(..., ge=0, le=1, json_schema_extra={"example": 0})
    restecg: int = Field(..., ge=0, le=2, json_schema_extra={"example": 0})
    thalach: float = Field(..., ge=40, le=250, json_schema_extra={"example": 160})
    exang: int = Field(..., ge=0, le=1, json_schema_extra={"example": 0})
    oldpeak: float = Field(..., ge=0.0, le=10.0, json_schema_extra={"example": 1.2})
    slope: int = Field(..., ge=1, le=3, json_schema_extra={"example": 2})
    ca: float = Field(..., ge=0, le=4, json_schema_extra={"example": 0})
    thal: float = Field(..., ge=3, le=7, json_schema_extra={"example": 3})


@app.middleware("http")
async def log_requests(request: Request, call_next):
    # Time each HTTP request, add X-Author header, and log status and latency
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Author"] = AUTHOR_LABEL
    logger.info(
        "%s %s -> status=%d latency=%.2fms | author=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        AUTHOR_LABEL,
    )
    return response


@app.get("/live")
def live():
    # Liveness probe endpoint indicating the service process is running
    return {"status": "alive", "created_by": AUTHOR_LABEL}


@app.get("/health")
def health():
    # Health/readiness probe checking whether the model artifact is loaded
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model artifact unavailable")
    return {"status": "ok", "model_loaded": True, "created_by": AUTHOR_LABEL}


@app.post("/predict")
def predict(patient: PatientFeatures):
    # Convert validated payload to DataFrame, run prediction with latency tracking, and update metrics
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model artifact unavailable")

    df = pd.DataFrame([patient.model_dump()])
    with REQUEST_LATENCY.time():
        pred = int(state["model"].predict(df)[0])
        proba = float(state["model"].predict_proba(df)[0][pred])

    PREDICTION_COUNTER.labels(predicted_class=str(pred)).inc()
    return {
        "prediction": pred,
        "diagnosis": "Heart Disease Present" if pred == 1 else "No Heart Disease",
        "confidence": round(proba, 4),
        "created_by": AUTHOR_LABEL,
    }
