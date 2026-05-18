import json
import logging
import os
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from training.preprocess import build_preprocessor, load_raw_data, split_dataset


DEFAULT_DATA_PATH = os.path.join("data", "login_events.csv")
MODEL_OUTPUT_PATH = os.path.join("models", "model.pkl")
METRICS_OUTPUT_PATH = os.path.join("models", "model_metrics.json")
CONFUSION_MATRIX_PATH = os.path.join("models", "confusion_matrix.png")


def evaluate_model(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def save_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, output_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["normal", "suspicious"])
    disp.plot(cmap="Blues", values_format="d")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def train_and_evaluate() -> Tuple[Pipeline, Dict[str, float], Tuple[pd.DataFrame, pd.Series]]:
    data_path = os.getenv("DATA_PATH", DEFAULT_DATA_PATH)
    df = load_raw_data(data_path)

    splits = split_dataset(df, test_size=0.2, random_state=42)
    preprocessor = build_preprocessor(df)

    candidates = {
        "decision_tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_split=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    best_model = None
    best_metrics = None

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipeline.fit(splits.X_train, splits.y_train)

        predictions = pipeline.predict(splits.X_test)
        metrics = evaluate_model(splits.y_test, predictions)

        logging.info("%s metrics: %s", name, metrics)

        if best_metrics is None or metrics["f1"] > best_metrics["f1"]:
            best_model = pipeline
            best_metrics = metrics

    return best_model, best_metrics, (splits.X_test, splits.y_test)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    best_model, best_metrics, test_split = train_and_evaluate()

    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_OUTPUT_PATH)
    with open(METRICS_OUTPUT_PATH, "w", encoding="utf-8") as metrics_file:
        json.dump(best_metrics, metrics_file, indent=2)

    X_test, y_test = test_split
    predictions = best_model.predict(X_test)
    save_confusion_matrix(
        y_test,
        predictions,
        CONFUSION_MATRIX_PATH,
    )

    logging.info("Saved best model to %s", MODEL_OUTPUT_PATH)
    logging.info("Best metrics: %s", best_metrics)


if __name__ == "__main__":
    main()
