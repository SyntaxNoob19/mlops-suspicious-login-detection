import os
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from pydantic import BaseModel, Field


MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")


class LoginEvent(BaseModel):
    event_id: Optional[str] = Field(default=None, description="Event identifier")
    timestamp: Optional[str] = Field(default=None, description="Event timestamp")
    user_id: Optional[str] = Field(default=None, description="User identifier")
    ip_address: Optional[str] = Field(default=None, description="IP address")
    country: str
    city: str
    device_type: str
    browser: str
    operating_system: str
    login_success: int
    failed_attempts_last_5min: int
    attempts_last_1min: int
    attempts_last_10min: int
    distinct_accounts_attempted_from_ip: int
    is_new_device: int
    is_new_location: int
    vpn_detected: int
    proxy_detected: int
    user_agent_entropy: float
    ip_reputation_score: float
    hour_of_day: int
    time_since_last_attempt_sec: int
    weekend_login: int


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    risk_probability: float
    reason: Optional[str] = None


def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found at {path}. Train the model before starting the API."
        )
    return joblib.load(path)


def predict_event(model, event: LoginEvent) -> PredictionResponse:
    payload: Dict[str, Any] = event.model_dump()
    df = pd.DataFrame([payload])

    probabilities = model.predict_proba(df)[0]
    prediction_idx = int(probabilities.argmax())
    prediction_label = "suspicious" if prediction_idx == 1 else "normal"

    suspicious_signals = []
    if event.login_success == 0:
        suspicious_signals.append("login failed")
    if event.failed_attempts_last_5min >= 5:
        suspicious_signals.append("multiple failed attempts in the last 5 minutes")
    if event.attempts_last_1min >= 5:
        suspicious_signals.append("high activity in the last minute")
    if event.attempts_last_10min >= 10:
        suspicious_signals.append("unusually high activity in the last 10 minutes")
    if event.distinct_accounts_attempted_from_ip >= 5:
        suspicious_signals.append("one IP targeting many accounts")
    if event.is_new_device == 1:
        suspicious_signals.append("new device detected")
    if event.is_new_location == 1:
        suspicious_signals.append("new location detected")
    if event.vpn_detected == 1:
        suspicious_signals.append("VPN detected")
    if event.proxy_detected == 1:
        suspicious_signals.append("proxy detected")
    if event.user_agent_entropy >= 0.8:
        suspicious_signals.append("unusual user agent pattern")
    if event.ip_reputation_score <= 20:
        suspicious_signals.append("low IP reputation score")
    if event.time_since_last_attempt_sec <= 10:
        suspicious_signals.append("very short time between attempts")

    reason = None
    if prediction_label == "suspicious":
        reason = "Suspicious because " + ", ".join(suspicious_signals[:3])
        if len(suspicious_signals) > 3:
            reason += ", and other risk indicators were present"

    return PredictionResponse(
        prediction=prediction_label,
        confidence=float(probabilities[prediction_idx]),
        risk_probability=float(probabilities[1]),
        reason=reason,
    )
