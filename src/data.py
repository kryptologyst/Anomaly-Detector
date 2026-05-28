import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from loguru import logger
from typing import Tuple


def generate_anomaly_data(
    n_samples: int = 1000, anomaly_ratio: float = 0.1, random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, list]:
    rng = np.random.default_rng(random_state)
    n_normal = int(n_samples * (1 - anomaly_ratio))
    n_anomaly = n_samples - n_normal
    normal = rng.normal(0, 1, (n_normal, 4))
    anomalies = rng.normal(0, 1, (n_anomaly, 4)) * 3 + rng.uniform(-5, 5, (n_anomaly, 4))
    X = np.vstack([normal, anomalies])
    y = np.hstack([np.zeros(n_normal), np.ones(n_anomaly)]).astype(int)
    shuffle = rng.permutation(n_samples)
    X, y = X[shuffle], y[shuffle]
    feature_names = ["feature_1", "feature_2", "feature_3", "feature_4"]
    logger.info(f"Anomaly data: {n_normal} normal, {n_anomaly} anomalies")
    return X, y, feature_names


def load_credit_card_data() -> Tuple[np.ndarray, np.ndarray, list]:
    try:
        import urllib.request, io
        url = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
        with urllib.request.urlopen(url, timeout=15) as resp:
            df = pd.read_csv(io.BytesIO(resp.read()))
        df = df.sample(5000, random_state=42)
        X = df.drop(columns=["Time", "Class"]).values
        y = df["Class"].values
        feature_names = [f"V{i}" for i in range(1, X.shape[1] + 1)]
        logger.info(f"Credit card data: {len(X)} samples, {y.sum()} frauds")
        return X, y, feature_names
    except Exception:
        logger.warning("Download failed, using generated data")
        return generate_anomaly_data(5000, 0.01)
