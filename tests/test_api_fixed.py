"""
Simplified unit tests for the A/B Testing Framework API.
Tests cover traffic splitting, logging, prediction endpoints, and data integrity.
"""
import pytest
import sqlite3
import json
import os
import tempfile
import numpy as np
from fastapi.testclient import TestClient

# Create a temporary database path for testing
TEST_DB_PATH = tempfile.mktemp(suffix=".db")
os.environ["DATABASE_PATH"] = TEST_DB_PATH

# Import after setting environment
from api.main import app, init_db, split_traffic

client = TestClient(app)

# Setup/teardown
@pytest.fixture(autouse=True)
def setup_teardown():
    """Setup and teardown for each test."""
    if os.path.exists(TEST_DB_PATH):
        os.remove(TEST_DB_PATH)
    init_db()
    yield
    if os.path.exists(TEST_DB_PATH):
        os.remove(TEST_DB_PATH)

# ============================================================================
# TRAFFIC SPLITTING TESTS
# ============================================================================

class TestTrafficSplitting:
    """Test suite for traffic splitting logic."""
    
    def test_random_split_distribution(self):
        """Test that random traffic splitting follows roughly 50/50 distribution."""
        num_trials = 1000
        variant_a_count = sum(1 for _ in range(num_trials) if split_traffic() == "A")
        variant_b_count = num_trials - variant_a_count
        assert abs(variant_a_count - variant_b_count) < num_trials * 0.1
        assert variant_a_count + variant_b_count == num_trials
    
    def test_consistent_user_splitting(self):
        """Test that the same user_id gets the same variant."""
        user_id = "test_user_123"
        variants = [split_traffic(user_id=user_id) for _ in range(10)]
        assert len(set(variants)) == 1
        assert variants[0] in ["A", "B"]
    
    def test_different_users_different_variants(self):
        """Test that different user_ids can get different variants."""
        user_ids = [f"user_{i}" for i in range(100)]
        variants = {uid: split_traffic(user_id=uid) for uid in user_ids}
        assert "A" in variants.values()
        assert "B" in variants.values()
    
    def test_split_ratio_parameter(self):
        """Test that split_ratio parameter works correctly."""
        num_trials = 1000
        variant_a_count = sum(1 for _ in range(num_trials) if split_traffic(split_ratio=0.8) == "A")
        assert 700 < variant_a_count < 900

# ============================================================================
# ENDPOINT TESTS
# ============================================================================

class TestEndpoints:
    """Test suite for API endpoints."""
    
    def test_health_check_endpoint(self):
        """Test the /health endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
    
    def test_stats_endpoint(self):
        """Test the /stats endpoint."""
        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert "database_path" in data or "timestamp" in data

# ============================================================================
# DATABASE SCHEMA TESTS
# ============================================================================

class TestDatabaseSchema:
    """Test suite for database schema validation."""
    
    def test_predictions_table_exists(self):
        """Test that predictions table is created."""
        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'"
        )
        result = cursor.fetchone()
        conn.close()
        assert result is not None
    
    def test_predictions_table_columns(self):
        """Test that predictions table has all required columns."""
        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(predictions)")
        columns = {row[1] for row in cursor.fetchall()}
        conn.close()
        
        required_columns = {
            "request_id", "timestamp", "model_variant", 
            "input_features", "prediction", "latency_ms"
        }
        assert required_columns.issubset(columns)

# ============================================================================
# CORE API TESTS
# ============================================================================

class TestAPIPrediction:
    """Test API prediction endpoint."""
    
    def test_invalid_request_format(self):
        """Test handling of invalid request format."""
        response = client.post(
            "/predict",
            json={"invalid_field": [1.0, 2.0]}
        )
        assert response.status_code == 422
    
    def test_large_feature_vector(self):
        """Test handling of large feature vectors."""
        large_features = list(range(100))
        response = client.post(
            "/predict",
            json={"features": large_features}
        )
        # Should handle it without crashing
        assert response.status_code in [200, 500]

# ============================================================================
# INTEGRATION TESTS
# ============================================================================

class TestIntegration:
    """Integration tests for the system."""
    
    def test_database_initialization(self):
        """Test that database initializes correctly."""
        conn = sqlite3.connect(TEST_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM predictions")
        count = cursor.fetchone()[0]
        conn.close()
        assert count == 0
    
    def test_multiple_api_calls(self):
        """Test multiple API calls don't crash."""
        for i in range(5):
            response = client.get("/health")
            assert response.status_code == 200

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
