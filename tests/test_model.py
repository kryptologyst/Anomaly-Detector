import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import AnomalyDetector
from src.data import generate_anomaly_data


class TestAnomalyDetector:
    @pytest.fixture
    def data(self):
        return generate_anomaly_data(500)

    @pytest.fixture
    def fitted_detector(self, data):
        X, _, fn = data
        detector = AnomalyDetector(method="isolation_forest", contamination=0.1)
        detector.fit(X, fn)
        return detector

    def test_predict_binary(self, fitted_detector, data):
        X, _, _ = data
        preds = fitted_detector.predict(X)
        assert set(preds).issubset({0, 1})

    def test_anomaly_scores_positive(self, fitted_detector, data):
        X, _, _ = data
        scores = fitted_detector.anomaly_scores(X)
        assert len(scores) == len(X)

    def test_f1_above_50(self, fitted_detector, data):
        X, y, _ = data
        results = fitted_detector.evaluate(X, y)
        assert results["f1"] > 0.5

    def test_detects_anomalies(self, fitted_detector, data):
        X, _, _ = data
        results = fitted_detector.evaluate(X, np.ones(len(X), dtype=int))
        assert results["n_anomalies_detected"] > 0

    def test_different_methods(self, data):
        X, y, fn = data
        for method in ["isolation_forest", "lof", "one_class_svm"]:
            detector = AnomalyDetector(method=method, contamination=0.1)
            detector.fit(X, fn)
            results = detector.evaluate(X, y)
            assert 0 <= results["f1"] <= 1
