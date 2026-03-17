"""Tests for the FastAPI serving endpoints."""

import os

import pytest
from fastapi.testclient import TestClient

# Force mock predictor for tests
os.environ["USE_MOCK_PREDICTOR"] = "true"

from src.serving.app import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def make_ad_features():
    """Create valid sample ad features."""
    return {
        "dense_features": [1.0] * 13,
        "sparse_features": ["abc123"] * 26,
    }


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_response_fields(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert data["status"] == "healthy"
        assert "model_version" in data
        assert "model_loaded" in data
        assert "uptime_seconds" in data


class TestPredictEndpoint:
    def test_predict_valid_input(self, client):
        resp = client.post("/predict", json=make_ad_features())
        assert resp.status_code == 200
        data = resp.json()
        assert 0 <= data["click_probability"] <= 1
        assert "model_version" in data
        assert "latency_ms" in data

    def test_predict_invalid_dense_length(self, client):
        payload = {
            "dense_features": [1.0] * 10,  # wrong length
            "sparse_features": ["abc"] * 26,
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_predict_invalid_sparse_length(self, client):
        payload = {
            "dense_features": [1.0] * 13,
            "sparse_features": ["abc"] * 10,  # wrong length
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_predict_missing_fields(self, client):
        resp = client.post("/predict", json={})
        assert resp.status_code == 422

    def test_predict_probability_range(self, client):
        resp = client.post("/predict", json=make_ad_features())
        prob = resp.json()["click_probability"]
        assert 0.0 <= prob <= 1.0


class TestBatchPredictEndpoint:
    def test_batch_predict(self, client):
        payload = {"ads": [make_ad_features(), make_ad_features()]}
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["predictions"]) == 2
        for pred in data["predictions"]:
            assert 0 <= pred["click_probability"] <= 1

    def test_batch_single_item(self, client):
        payload = {"ads": [make_ad_features()]}
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        assert len(resp.json()["predictions"]) == 1

    def test_batch_empty(self, client):
        payload = {"ads": []}
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        assert len(resp.json()["predictions"]) == 0


class TestMetricsEndpoint:
    def test_metrics_returns_200(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200

    def test_metrics_after_predictions(self, client):
        # Make some predictions first
        client.post("/predict", json=make_ad_features())
        client.post("/predict", json=make_ad_features())

        resp = client.get("/metrics")
        data = resp.json()
        assert data["total_requests"] >= 2
        assert "avg_latency_ms" in data
        assert "p99_latency_ms" in data
