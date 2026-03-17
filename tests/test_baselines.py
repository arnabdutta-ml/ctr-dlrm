"""Tests for baseline models and metrics."""

import tempfile

import numpy as np
import pytest

from src.models.baseline_lr import LogisticRegressionBaseline
from src.models.baseline_xgb import XGBoostBaseline
from src.training.metrics import MetricsAccumulator, compute_metrics


# --- Metrics Tests ---


class TestMetrics:
    def test_perfect_predictions(self):
        labels = np.array([0, 0, 1, 1])
        preds = np.array([0.1, 0.1, 0.9, 0.9])
        m = compute_metrics(preds, labels)
        assert m["auc_roc"] == 1.0
        assert m["accuracy"] == 1.0

    def test_random_predictions_auc_near_half(self):
        rng = np.random.RandomState(42)
        labels = rng.binomial(1, 0.5, size=1000)
        preds = rng.random(1000)
        m = compute_metrics(preds, labels)
        assert 0.4 < m["auc_roc"] < 0.6

    def test_metrics_keys(self):
        labels = np.array([0, 1, 0, 1])
        preds = np.array([0.2, 0.8, 0.3, 0.7])
        m = compute_metrics(preds, labels)
        expected_keys = {
            "auc_roc", "log_loss", "accuracy", "precision",
            "recall", "f1", "mean_predicted_ctr", "actual_ctr",
            "calibration_error",
        }
        assert set(m.keys()) == expected_keys

    def test_accumulator(self):
        acc = MetricsAccumulator()
        acc.update(np.array([0.1, 0.9]), np.array([0, 1]))
        acc.update(np.array([0.2, 0.8]), np.array([0, 1]))
        m = acc.compute()
        assert m["auc_roc"] == 1.0
        assert m["accuracy"] == 1.0

    def test_accumulator_reset(self):
        acc = MetricsAccumulator()
        acc.update(np.array([0.5]), np.array([1]))
        acc.reset()
        assert len(acc.predictions) == 0


# --- Logistic Regression Tests ---


class TestLogisticRegression:
    @pytest.fixture
    def sample_data(self):
        rng = np.random.RandomState(42)
        n = 200
        dense = rng.randn(n, 13).astype(np.float32)
        sparse = rng.randint(0, 100, size=(n, 26)).astype(np.int64)
        # Make labels somewhat correlated with first dense feature
        prob = 1 / (1 + np.exp(-dense[:, 0]))
        labels = rng.binomial(1, prob).astype(np.float32)
        return dense, sparse, labels

    def test_train_and_predict(self, sample_data):
        dense, sparse, labels = sample_data
        model = LogisticRegressionBaseline(max_iter=50)
        results = model.train(dense, sparse, labels)
        assert "train" in results
        assert 0 < results["train"]["auc_roc"] <= 1.0

        preds = model.predict(dense, sparse)
        assert preds.shape == (len(labels),)
        assert np.all((preds >= 0) & (preds <= 1))

    def test_evaluate(self, sample_data):
        dense, sparse, labels = sample_data
        model = LogisticRegressionBaseline(max_iter=50)
        model.train(dense, sparse, labels)
        metrics = model.evaluate(dense, sparse, labels)
        assert "auc_roc" in metrics

    def test_save_and_load(self, sample_data):
        dense, sparse, labels = sample_data
        model = LogisticRegressionBaseline(max_iter=50)
        model.train(dense, sparse, labels)
        preds_before = model.predict(dense, sparse)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)
            loaded = LogisticRegressionBaseline.load(tmpdir)
            preds_after = loaded.predict(dense, sparse)
            np.testing.assert_array_almost_equal(preds_before, preds_after)

    def test_with_validation(self, sample_data):
        dense, sparse, labels = sample_data
        model = LogisticRegressionBaseline(max_iter=50)
        results = model.train(
            dense[:150], sparse[:150], labels[:150],
            val_dense=dense[150:], val_sparse=sparse[150:], val_labels=labels[150:],
        )
        assert "val" in results


# --- XGBoost Tests ---


class TestXGBoost:
    @pytest.fixture
    def sample_data(self):
        rng = np.random.RandomState(42)
        n = 200
        dense = rng.randn(n, 13).astype(np.float32)
        sparse = rng.randint(0, 100, size=(n, 26)).astype(np.int64)
        prob = 1 / (1 + np.exp(-dense[:, 0]))
        labels = rng.binomial(1, prob).astype(np.float32)
        return dense, sparse, labels

    def test_train_and_predict(self, sample_data):
        dense, sparse, labels = sample_data
        model = XGBoostBaseline(n_estimators=10, max_depth=3)
        results = model.train(dense, sparse, labels)
        assert "train" in results
        assert 0 < results["train"]["auc_roc"] <= 1.0

        preds = model.predict(dense, sparse)
        assert preds.shape == (len(labels),)
        assert np.all((preds >= 0) & (preds <= 1))

    def test_feature_importance(self, sample_data):
        dense, sparse, labels = sample_data
        model = XGBoostBaseline(n_estimators=10, max_depth=3)
        model.train(dense, sparse, labels)
        importance = model.get_feature_importance(top_k=5)
        assert len(importance) == 5
        assert all(isinstance(name, str) and np.isfinite(val)
                    for name, val in importance)

    def test_save_and_load(self, sample_data):
        dense, sparse, labels = sample_data
        model = XGBoostBaseline(n_estimators=10, max_depth=3)
        model.train(dense, sparse, labels)
        preds_before = model.predict(dense, sparse)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)
            loaded = XGBoostBaseline.load(tmpdir)
            preds_after = loaded.predict(dense, sparse)
            np.testing.assert_array_almost_equal(preds_before, preds_after)

    def test_with_validation(self, sample_data):
        dense, sparse, labels = sample_data
        model = XGBoostBaseline(n_estimators=10, max_depth=3)
        results = model.train(
            dense[:150], sparse[:150], labels[:150],
            val_dense=dense[150:], val_sparse=sparse[150:], val_labels=labels[150:],
        )
        assert "val" in results
