import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support
from loguru import logger
from typing import Literal
import joblib


class AnomalyDetector:
    def __init__(
        self,
        method: Literal["isolation_forest", "lof", "one_class_svm"] = "isolation_forest",
        contamination: float = 0.1,
        random_state: int = 42,
    ):
        self.method = method
        self.contamination = contamination
        self.scaler = StandardScaler()
        if method == "isolation_forest":
            self.model = IsolationForest(
                contamination=contamination, random_state=random_state, n_estimators=100,
            )
        elif method == "lof":
            self.model = LocalOutlierFactor(
                contamination=contamination, novelty=True,
            )
        elif method == "one_class_svm":
            self.model = OneClassSVM(nu=contamination)
        self.feature_names_: list = []

    def fit(self, X: np.ndarray, feature_names: list = None) -> "AnomalyDetector":
        self.feature_names_ = feature_names or [f"f{i}" for i in range(X.shape[1])]
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        logger.info(f"Anomaly detector fitted: {self.method}, contamination={self.contamination}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        raw = self.model.predict(X_scaled)
        return np.where(raw == -1, 1, 0)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        if self.method == "isolation_forest":
            return -self.model.score_samples(X_scaled)
        elif self.method == "lof":
            return -self.model.score_samples(X_scaled)
        else:
            return -self.model.decision_function(X_scaled)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict:
        y_pred = self.predict(X)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary")
        return {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "n_anomalies_detected": int(y_pred.sum()),
            "contamination_detected": float(y_pred.mean()),
        }

    def save(self, path: str) -> None:
        joblib.dump({"model": self.model, "scaler": self.scaler}, path)

    def load(self, path: str) -> None:
        data = joblib.load(path)
        self.model = data["model"]
        self.scaler = data["scaler"]
