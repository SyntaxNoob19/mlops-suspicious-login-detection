import time
from typing import Optional

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.monitoring import (
    PREDICTION_LATENCY,
    record_failure,
    record_request,
    record_suspicious_prediction,
)
from app.predict import LoginEvent, PredictionResponse, load_model, predict_event


app = FastAPI(title="Suspicious Login Detection API")
model: Optional[object] = None


@app.on_event("startup")
def load_model_on_startup() -> None:
    global model
    model = load_model()


@app.get("/")
def root() -> dict:
    record_request("/")
    return {"message": "Suspicious login detection service is running"}


@app.get("/health")
def health() -> dict:
    record_request("/health")
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(event: LoginEvent) -> PredictionResponse:
    record_request("/predict")
    start = time.perf_counter()
    try:
        if model is None:
            raise RuntimeError("Model is not loaded. Check server logs and model file path.")
        response = predict_event(model, event)
        if response.prediction == "suspicious":
            record_suspicious_prediction()
        return response
    except Exception as exc:
        record_failure("/predict")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        PREDICTION_LATENCY.observe(time.perf_counter() - start)


@app.get("/metrics")
def metrics() -> Response:
    record_request("/metrics")
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
