# Run and Test the Model

## 1. Activate the environment
```powershell
cd D:\mlops-suspicious-login-detection\project
.\.venv\Scripts\Activate.ps1
```

## 2. Train the model
```powershell
python -m training.train
```

This creates:
- `models/model.pkl`
- `models/model_metrics.json`
- `models/confusion_matrix.png`

## 3. Start the API
```powershell
uvicorn app.main:app --reload
```

## 4. Test the API

### Health check
```powershell
curl http://localhost:8000/health
```

### Metrics endpoint
```powershell
curl http://localhost:8000/metrics
```

### Prediction endpoint
Send a POST request to `http://localhost:8000/predict` with a JSON body like this:

```json
{
  "country": "United Kingdom",
  "city": "Glasgow",
  "device_type": "laptop",
  "browser": "Chrome",
  "operating_system": "Windows 11",
  "login_success": 1,
  "failed_attempts_last_5min": 1,
  "attempts_last_1min": 1,
  "attempts_last_10min": 3,
  "distinct_accounts_attempted_from_ip": 1,
  "is_new_device": 0,
  "is_new_location": 0,
  "vpn_detected": 0,
  "proxy_detected": 0,
  "user_agent_entropy": 0.12,
  "ip_reputation_score": 80.5,
  "hour_of_day": 14,
  "time_since_last_attempt_sec": 180,
  "weekend_login": 0
}
```

## 5. Optional Docker run
```powershell
docker compose up --build
```

## Expected result
The API should return a response like:

```json
{
  "prediction": "normal",
  "confidence": 0.95,
  "risk_probability": 0.05,
  "reason": null
}
```
