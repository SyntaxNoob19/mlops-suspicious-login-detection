from prometheus_client import Counter, Histogram

REQUEST_COUNT = Counter(
    "login_api_requests_total",
    "Total number of API requests",
    ["endpoint"],
)
REQUEST_FAILURES = Counter(
    "login_api_request_failures_total",
    "Total number of failed API requests",
    ["endpoint"],
)
PREDICTION_LATENCY = Histogram(
    "login_prediction_latency_seconds",
    "Latency for prediction endpoint",
)
SUSPICIOUS_PREDICTIONS = Counter(
    "login_suspicious_predictions_total",
    "Total number of suspicious predictions",
)


def record_request(endpoint: str) -> None:
    REQUEST_COUNT.labels(endpoint=endpoint).inc()


def record_failure(endpoint: str) -> None:
    REQUEST_FAILURES.labels(endpoint=endpoint).inc()


def record_suspicious_prediction() -> None:
    SUSPICIOUS_PREDICTIONS.inc()
