import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "AirQuality.csv")
FEATURE_COLUMNS = [
    "CO(GT)",
    "PT08.S1(CO)",
    "NMHC(GT)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]


def parse_euro_number(value):
    if pd.isna(value):
        return np.nan

    text = str(value).strip().replace(" ", "")
    if "." in text and "," in text:
        text = text.replace(".", "").replace(",", ".")
    else:
        text = text.replace(",", ".")

    try:
        return float(text)
    except ValueError:
        return np.nan


def load_data(path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop(columns=["Date", "Time", "Unnamed: 15", "Unnamed: 16"], errors="ignore")

    object_columns = df.select_dtypes(include=["object"]).columns
    for column in object_columns:
        df[column] = df[column].apply(parse_euro_number)

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=0, how="any").reset_index(drop=True)
    return df


def build_pipeline(n_clusters: int = 3, random_state: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)),
        ]
    )


def train_model(
    df: pd.DataFrame,
    feature_names: List[str] = None,
    n_clusters: int = 3,
    random_state: int = 42,
) -> Tuple[Pipeline, List[str]]:
    if feature_names is None:
        feature_names = [name for name in FEATURE_COLUMNS if name in df.columns]

    X = df[feature_names]
    pipeline = build_pipeline(n_clusters=n_clusters, random_state=random_state)
    pipeline.fit(X)
    return pipeline, feature_names


def predict_cluster(model: Pipeline, values: List[float]) -> Tuple[int, np.ndarray]:
    x = np.array(values, dtype=float).reshape(1, -1)
    cluster_id = int(model.predict(x)[0])
    cluster_center = model.named_steps["kmeans"].cluster_centers_[cluster_id]
    return cluster_id, cluster_center
