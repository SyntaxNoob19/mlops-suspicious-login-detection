# Suspicious Login Detection System

## Project Overview
An end-to-end MLOps-based machine learning system for detecting suspicious and fraudulent login attempts using behavioral analysis. Implements a complete MLOps pipeline with automated model training, real-time predictions via REST API, and monitoring with Prometheus.

**Performance**: 99.95% accuracy | 99.87% precision | 100% recall | 0.9994 F1-score

Performance was achieved on a synthetic behavioral login dataset.

---

## Project Structure
```
project/
├── app/                       # FastAPI application
│   ├── main.py               # API server & endpoints
│   ├── predict.py            # Model inference & validation
│   └── monitoring.py         # Prometheus metrics
├── data/
│   └── login_events.csv      # Training dataset (19 features)
├── models/
│   ├── model.pkl             # Trained model artifact
│   └── model_metrics.json    # Performance metrics
├── monitoring/
│   └── prometheus.yml        # Metrics collection config
├── notebooks/
│   └── eda.ipynb             # Exploratory data analysis
├── training/
│   ├── train.py              # Model training pipeline
│   ├── preprocess.py         # Data preprocessing
│   └── __init__.py
├── Dockerfile                # Container image definition
├── docker-compose.yml        # Multi-container orchestration
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Component Details

| Component | Purpose |
|-----------|---------|
| **training/train.py** | Trains Decision Tree & Random Forest, selects best via F1 |
| **training/preprocess.py** | Categorical encoding, feature scaling, 80-20 split |
| **app/main.py** | FastAPI with `/`, `/health`, `/predict` endpoints |
| **app/predict.py** | Model loading, inference, input validation (Pydantic) |
| **app/monitoring.py** | Prometheus counters for requests, latency, predictions |
| **data/login_events.csv** | 19 behavioral features (location, device, VPN, IP reputation, etc.) |
| **notebooks/eda.ipynb** | Data exploration and feature analysis |

---

## Workflow
```
login_events.csv
    ↓
preprocessing (encode, scale, split)
    ↓
train both models (Decision Tree & Random Forest)
    ↓
select best model (highest F1)
    ↓
save to models/model.pkl
    ↓
API serves /predict endpoint
    ↓
Prometheus collects metrics
```

---

## Quick Start

### Prerequisites
- Python 3.12
- pip package manager

### Local Setup (Development)

1. **Create virtual environment:**
```bash
cd project
py -3.12 -m venv .venv
.\.venv\Scripts\activate  # Windows
# or: source .venv/bin/activate  # Linux/macOS
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Train the model:**
```bash
python -m training.train
```
This creates `models/model.pkl` and `models/model_metrics.json`

4. **Start API server:**
```bash
uvicorn app.main:app --reload
```
Server runs on http://localhost:8000

5. **Test endpoints:**
```bash
curl http://localhost:8000/health
```

## Important Setup Step

The trained model file (`models/model.pkl`) is not stored in GitHub.

After cloning the repository, you must train the model first before starting the API.

### Train the model
```bash
python -m training.train
```

This will generate:

- `models/model.pkl`
- `models/model_metrics.json`

### Start the API

```bash
uvicorn app.main:app --reload
```

---

## API Usage

### Request Format (POST /predict)

**Normal Login Example:**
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

**Suspicious Login Example:**
```json
{
  "country": "United Kingdom",
  "city": "Glasgow",
  "device_type": "desktop",
  "browser": "Firefox",
  "operating_system": "Windows 10",
  "login_success": 0,
  "failed_attempts_last_5min": 8,
  "attempts_last_1min": 12,
  "attempts_last_10min": 40,
  "distinct_accounts_attempted_from_ip": 15,
  "is_new_device": 1,
  "is_new_location": 1,
  "vpn_detected": 1,
  "proxy_detected": 1,
  "user_agent_entropy": 0.92,
  "ip_reputation_score": 12.0,
  "hour_of_day": 3,
  "time_since_last_attempt_sec": 2,
  "weekend_login": 0
}
```

### Response Format

```json
{
  "prediction": "normal|suspicious",
  "confidence": 0.95,
  "risk_probability": 0.05
}
```

---

## Deployment & Monitoring

### Docker Deployment

Build and run complete stack (API + Prometheus):
```bash
docker compose up --build
```

**Services:**
- API: http://localhost:8000
- Prometheus: http://localhost:9090

### Prometheus Metrics

Available metrics:
```
login_api_requests_total          # Total API requests
login_suspicious_predictions_total # Suspicious predictions count
login_prediction_latency_seconds   # Prediction execution time
login_api_failures_total          # API errors
```

### Monitoring Queries

```
# Requests per second
sum(rate(login_api_requests_total[1m]))

# Suspicious prediction percentage
sum(rate(login_suspicious_predictions_total[1m])) 
/ 
sum(rate(login_api_requests_total[1m]))

# Prediction latency (p95)
histogram_quantile(0.95, sum(rate(login_prediction_latency_seconds_bucket[1m])) by (le))
```

## Service Ports
- FastAPI: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **Framework** | FastAPI, scikit-learn |
| **Python Version** | 3.12 |
| **ML Models** | Decision Tree, Random Forest (scikit-learn) |
| **Data Processing** | Pandas, NumPy |
| **Monitoring** | Prometheus Client |
| **Containerization** | Docker, Docker Compose |
| **Validation** | Pydantic |

---

## Model Details

### Input Features (19 total)
- **Location**: Country, City
- **Device & Browser**: Device type, Browser, OS
- **Activity Metrics**: Login success, Failed attempts, Attempt counts
- **IP Anomalies**: Distinct accounts from IP, VPN/Proxy detection
- **User Agent**: Entropy score
- **IP Reputation**: Score (0-100)
- **Time**: Hour of day, Time since last attempt, Weekend flag
- **Device Status**: Is new device, Is new location

### Model Architecture
1. Decision Tree: max_depth=8, min_samples_split=10, balanced class weights
2. Random Forest: 250 estimators, max_depth=None, balanced class weights
3. Selection: Best model chosen by F1-score on test set

### Performance Metrics
- **Accuracy**: 99.95%
- **Precision**: 99.87%
- **Recall**: 100%
- **F1-Score**: 0.9994

---

## Key Features

- **Behavioral Analysis**: Detects credential stuffing and account takeover  
- **Real-time API**: Real-time prediction support  
- **End-to-End MLOps Pipeline**: Containerized deployment, Prometheus monitoring, error handling  
- **High Accuracy**: 99.95% with 100% recall on suspicious cases  
- **Modular Architecture**: Clear separation of training, API, and monitoring  
- **Well-documented**: Auto-generated API docs at `/docs`  

---

## Development

### Running Tests
```bash
# Health check
curl http://localhost:8000/health

# API documentation (interactive)
http://localhost:8000/docs

# Prometheus metrics
curl http://localhost:8000/metrics
```

### Training a New Model
```bash
python -m training.train
```
Outputs: `models/model.pkl`, `models/model_metrics.json`, `models/confusion_matrix.png`

---

## Notes

- Model trained on test/synthetic data; validate with production data before deployment
- Does not include 2FA or identity verification (separate security layer)
- Requires periodic retraining on new attack patterns
- API validates all inputs automatically (Pydantic schemas)

## Limitations

- Uses synthetic dataset for educational purposes
- Real-world systems would require larger and continuously updated datasets

---

## License & Credits

MLOps project for cybersecurity education
