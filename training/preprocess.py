from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DROP_COLUMNS = ["event_id", "timestamp", "ip_address", "user_id"]
TARGET_COLUMN = "risk_label"


@dataclass
class DatasetSplits:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_raw_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if "hour_of_day" not in df.columns and df["timestamp"].notna().any():
        df["hour_of_day"] = df["timestamp"].dt.hour
    if "weekend_login" not in df.columns and df["timestamp"].notna().any():
        df["weekend_login"] = (df["timestamp"].dt.weekday >= 5).astype(int)
    return df


def _get_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    feature_df = df.drop(columns=DROP_COLUMNS + [TARGET_COLUMN], errors="ignore")
    categorical_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = feature_df.select_dtypes(exclude=["object", "category"]).columns.tolist()
    return categorical_cols, numeric_cols


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    categorical_cols, numeric_cols = _get_feature_columns(df)
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("numeric", StandardScaler(), numeric_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def split_dataset(df: pd.DataFrame, test_size: float, random_state: int) -> DatasetSplits:
    y = df[TARGET_COLUMN].map({"normal": 0, "suspicious": 1})
    X = df.drop(columns=[TARGET_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return DatasetSplits(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
