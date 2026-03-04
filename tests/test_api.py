"""
Comprehensive unit tests for the A/B Testing Framework API.
Tests cover traffic splitting, logging, prediction endpoints, and data integrity.
"""
import pytest
import sqlite3
import json
import os
import tempfile
import numpy as np
from unittest.mock import patch
from fastapi.testclient import TestClient

# ============================================================================
# MOCK MODELS — defined FIRST so they can be referenced in all tests
# ============================================================================

class MockModel:
    """Mock ML model for testing: predicts mean of input features."""
    def predict(self, X):
        return np.array([float(np.mean(x)) for x in X])

    def predict_proba(self, X):
        preds = self.predict(X)
        preds = np.clip(preds, 0.0, 1.0)
        return np.column_stack([1 - preds, preds])


class MockScaler:
    """Mock scaler that performs an identity transform."""
    def transform(self, X):
        return X


MOCK_MODELS = {
    "A": {"model": MockModel(), "scaler": MockScaler()},
    "B": {"model": MockModel(), "scaler": MockScaler()},
}

# ============================================================================
# SETUP — set env before importing the app
# ============================================================================

TEST_DB_PATH = tempfile.mktemp(suffix=".db")
os.environ["DATABASE_PATH"] = TEST_DB_PATH

from api.main import app, init_db, split_traffic  # noqa: E402
import api.main as _app_module  # noqa: E402

client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_teardown():
    """Fresh database + injected mock models for every test."""
    if os.path.exists(TEST_DB_PATH):
        os.remove(TEST_DB_PATH)
    init_db()

    _app_module.models.clear()
    _app_module.models.update(MOCK_MODELS)

    yield

    if os.path.exists(TEST_DB_PATH):
        os.remove(TEST_DB_PATH)


# ============================================================================
# TRAFFIC SPLITTING TESTS
# ============================================================================

class TestTrafficSplitting:

    def test_random_split_distribution(self):
        num_trials = 1000
        count_a = sum(1 for _ in range(num_trials) if split_traffic() == "A")
        count_b = num_trials - count_a
        assert abs(count_a - count_b) < num_trials * 0.1
        assert count_a + count_b == num_trials

    def test_consistent_user_splitting(self):
        user_id = "test_user_123"
        variants = [split_traffic(user_id=user_id) for _ in range(20)]
        assert len(set(variants)) == 1
        assert variants[0] in ("A", "B")

    def test_consistent_user_splitting_deterministic(self):
        """hashlib-based hashing must be deterministic across calls."""
        uid = "stable_user_42"
        first = split_traffic(user_id=uid)
        for _ in range(10):
            assert split_traffic(user_id=uid) == first

    def test_different_users_different_variants(self):
        user_ids = [f"user_{i}" for i in range(200)]
        variants = {uid: split_traffic(user_id=uid) for uid in user_ids}
        assert "A" in variants.values()
        assert "B" in variants.values()

    def test_split_ratio_parameter(self):
        num_trials = 1000
        count_a = sum(1 for _ in range(num_trials) if split_traffic(split_ratio=0.8) == "A")
        assert 700 < count_a < 900

    def test_split_returns_only_valid_variants(self):
        for _ in range(500):
            assert split_traffic() in ("A", "B")


# ============================================================================
# PREDICTION ENDPOINT TESTS
# ============================================================================

class TestPredictionEndpoint:

    def test_predict_successful_response(self):
        response = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
        assert response.status_code == 200
        data = response.json()
        assert "request_id" in data
        assert "model_variant" in data
        assert "prediction" in data
        assert "latency_ms" in data
        assert "timestamp" in data
        assert data["model_variant"] in ("A", "B")

    def test_predict_with_user_id_consistent(self):
        user_id = "fixed_user_001"
        variants = [
            client.post("/predict", json={"features": [1.0, 2.0], "user_id": user_id}).json()["model_variant"]
            for _ in range(5)
        ]
        assert len(set(variants)) == 1

    def test_predict_latency_is_positive(self):
        response = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
        assert response.status_code == 200
        assert response.json()["latency_ms"] > 0

    def test_predict_returns_valid_prediction_value(self):
        response = client.post("/predict", json={"features": [0.5, 0.5]})
        assert response.status_code == 200
        pred = response.json()["prediction"]
        assert isinstance(pred, (int, float))

    def test_predict_probability_present(self):
        response = client.post("/predict", json={"features": [0.3, 0.7]})
        assert response.status_code == 200
        data = response.json()
        assert data.get("prediction_probability") is not None

    def test_predict_invalid_features_missing(self):
        response = client.post("/predict", json={})
        assert response.status_code == 422

    def test_predict_invalid_features_wrong_type(self):
        response = client.post("/predict", json={"features": ["a", "b"]})
        assert response.status_code == 422

    def test_predict_single_feature(self):
        response = client.post("/predict", json={"features": [42.0]})
        assert response.status_code == 200

    def test_predict_large_feature_vector(self):
        features = list(range(100))
        response = client.post("/predict", json={"features": features})
        assert response.status_code in (200, 500)


# ============================================================================
# DATABASE LOGGING TESTS
# ============================================================================

class TestDatabaseLogging:

    def test_prediction_is_logged_to_database(self):
        response = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
        assert response.status_code == 200
        request_id = response.json()["request_id"]

        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM predictions WHERE request_id = ?", (request_id,))
        logged = cursor.fetchone()
        conn.close()

        assert logged is not None
        assert logged[0] == request_id

    def test_logged_data_integrity(self):
        features = [1.5, 2.5, 3.5]
        response = client.post("/predict", json={"features": features})
        assert response.status_code == 200
        data = response.json()

        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM predictions WHERE request_id = ?", (data["request_id"],))
        row = cursor.fetchone()
        cols = [d[0] for d in cursor.description]
        conn.close()

        logged = dict(zip(cols, row))
        assert logged["request_id"] == data["request_id"]
        assert logged["model_variant"] == data["model_variant"]
        assert float(logged["prediction"]) == pytest.approx(data["prediction"], rel=1e-5)
        assert json.loads(logged["input_features"]) == features

    def test_multiple_predictions_all_logged(self):
        for i in range(10):
            r = client.post("/predict", json={"features": [float(i), float(i + 1)]})
            assert r.status_code == 200

        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM predictions")
        count = cursor.fetchone()[0]
        conn.close()
        assert count == 10

    def test_request_ids_are_unique(self):
        ids = [
            client.post("/predict", json={"features": [1.0]}).json()["request_id"]
            for _ in range(50)
        ]
        assert len(set(ids)) == 50


# ============================================================================
# TRAFFIC DISTRIBUTION TESTS
# ============================================================================

class TestTrafficDistribution:

    def test_traffic_split_over_multiple_requests(self):
        num_requests = 200
        counts = {"A": 0, "B": 0}
        for _ in range(num_requests):
            r = client.post("/predict", json={"features": [1.0, 2.0]})
            assert r.status_code == 200
            counts[r.json()["model_variant"]] += 1
        assert abs(counts["A"] - counts["B"]) < num_requests * 0.2
        assert sum(counts.values()) == num_requests

    def test_all_variants_receive_traffic(self):
        variants = set()
        for _ in range(100):
            r = client.post("/predict", json={"features": [1.0, 2.0]})
            variants.add(r.json()["model_variant"])
        assert variants == {"A", "B"}


# ============================================================================
# OTHER ENDPOINT TESTS
# ============================================================================

class TestOtherEndpoints:

    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data

    def test_metrics_endpoint_after_predictions(self):
        for _ in range(20):
            client.post("/predict", json={"features": [1.0, 2.0]})
        response = client.get("/metrics")
        assert response.status_code == 200
        metrics = response.json()
        assert len(metrics) > 0
        for variant_data in metrics.values():
            assert "count" in variant_data
            assert "mean_prediction" in variant_data
            assert "mean_latency_ms" in variant_data

    def test_metrics_endpoint_no_data(self):
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "error" in response.json()

    def test_logs_endpoint(self):
        for _ in range(5):
            client.post("/predict", json={"features": [1.0, 2.0]})
        response = client.get("/logs?limit=10")
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 5
        assert "predictions" in data

    def test_logs_endpoint_variant_filter(self):
        for _ in range(30):
            client.post("/predict", json={"features": [1.0, 2.0]})
        response = client.get("/logs?variant=A&limit=100")
        assert response.status_code == 200
        for pred in response.json()["predictions"]:
            assert pred["model_variant"] == "A"

    def test_stats_endpoint(self):
        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert "database_path" in data
        assert "models_loaded" in data


# ============================================================================
# ERROR HANDLING TESTS
# ============================================================================

class TestErrorHandling:

    def test_predict_with_no_models_loaded(self):
        with patch.dict(_app_module.models, {}, clear=True):
            response = client.post("/predict", json={"features": [1.0, 2.0]})
        assert response.status_code in (500, 422)

    def test_invalid_request_format(self):
        response = client.post("/predict", json={"invalid_field": [1.0]})
        assert response.status_code == 422


# ============================================================================
# DATABASE SCHEMA TESTS
# ============================================================================

class TestDatabaseSchema:

    def test_predictions_table_exists(self):
        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'")
        result = cursor.fetchone()
        conn.close()
        assert result is not None

    def test_predictions_table_columns(self):
        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(predictions)")
        columns = {row[1] for row in cursor.fetchall()}
        conn.close()
        required = {"request_id", "timestamp", "model_variant", "input_features", "prediction", "latency_ms"}
        assert required.issubset(columns)

    def test_request_id_is_primary_key(self):
        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?)",
                       ("same-id", "2026-01-01", "A", "[1.0]", 0.5, 0.5, 10.0, None))
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError):
            cursor.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?)",
                           ("same-id", "2026-01-02", "B", "[2.0]", 0.8, 0.8, 12.0, None))
        conn.close()


# ============================================================================
# CONCURRENCY / VOLUME TESTS
# ============================================================================

class TestConcurrency:

    def test_50_sequential_requests_all_logged(self):
        request_ids = set()
        for i in range(50):
            r = client.post("/predict", json={"features": [float(i), float(i + 1)]})
            assert r.status_code == 200
            request_ids.add(r.json()["request_id"])

        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM predictions")
        count = cursor.fetchone()[0]
        conn.close()

        assert count == len(request_ids) == 50


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
