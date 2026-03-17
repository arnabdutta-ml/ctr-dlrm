"""Tests for evaluation pipeline and model comparison."""

import json
import os
import tempfile

import numpy as np
import pytest

from src.evaluation.evaluate import (
    evaluate_model,
    plot_calibration,
    plot_prediction_distribution,
    plot_precision_recall_curve,
    plot_roc_curve,
)
from src.evaluation.compare import (
    build_comparison_table,
    compare_models,
    measure_inference_latency,
    print_comparison_table,
)


@pytest.fixture
def sample_predictions():
    """Generate sample predictions and labels for testing."""
    rng = np.random.RandomState(42)
    n = 500
    labels = rng.binomial(1, 0.25, size=n).astype(np.float32)
    # Make predictions somewhat correlated with labels
    noise = rng.normal(0, 0.3, size=n)
    raw = labels * 0.6 + (1 - labels) * 0.2 + noise
    predictions = np.clip(raw, 0.01, 0.99)
    return predictions, labels


# --- Evaluate Tests ---


class TestEvaluateModel:
    def test_returns_metrics(self, sample_predictions):
        preds, labels = sample_predictions
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics = evaluate_model(preds, labels, "test_model", tmpdir)
            assert "auc_roc" in metrics
            assert "log_loss" in metrics
            assert 0 < metrics["auc_roc"] <= 1

    def test_saves_metrics_json(self, sample_predictions):
        preds, labels = sample_predictions
        with tempfile.TemporaryDirectory() as tmpdir:
            evaluate_model(preds, labels, "test_model", tmpdir)
            json_path = os.path.join(tmpdir, "test_model_metrics.json")
            assert os.path.exists(json_path)
            with open(json_path) as f:
                saved = json.load(f)
            assert "auc_roc" in saved

    def test_generates_plots(self, sample_predictions):
        preds, labels = sample_predictions
        with tempfile.TemporaryDirectory() as tmpdir:
            evaluate_model(preds, labels, "mymodel", tmpdir)
            expected_plots = [
                "mymodel_roc.png",
                "mymodel_pr.png",
                "mymodel_calibration.png",
                "mymodel_pred_dist.png",
            ]
            for plot in expected_plots:
                path = os.path.join(tmpdir, plot)
                assert os.path.exists(path), f"Missing plot: {plot}"
                assert os.path.getsize(path) > 0

    def test_feature_importance_plot(self, sample_predictions):
        preds, labels = sample_predictions
        importance = [(f"feat_{i}", float(np.random.rand())) for i in range(20)]
        with tempfile.TemporaryDirectory() as tmpdir:
            evaluate_model(
                preds, labels, "xgb", tmpdir, feature_importance=importance
            )
            assert os.path.exists(os.path.join(tmpdir, "xgb_feature_importance.png"))


class TestIndividualPlots:
    def test_roc_curve(self, sample_predictions):
        preds, labels = sample_predictions
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmpdir:
            plot_roc_curve(preds, labels, "test", Path(tmpdir))
            assert os.path.exists(os.path.join(tmpdir, "test_roc.png"))

    def test_pr_curve(self, sample_predictions):
        preds, labels = sample_predictions
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmpdir:
            plot_precision_recall_curve(preds, labels, "test", Path(tmpdir))
            assert os.path.exists(os.path.join(tmpdir, "test_pr.png"))

    def test_calibration(self, sample_predictions):
        preds, labels = sample_predictions
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmpdir:
            plot_calibration(preds, labels, "test", Path(tmpdir))
            assert os.path.exists(os.path.join(tmpdir, "test_calibration.png"))

    def test_pred_distribution(self, sample_predictions):
        preds, labels = sample_predictions
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmpdir:
            plot_prediction_distribution(preds, labels, "test", Path(tmpdir))
            assert os.path.exists(os.path.join(tmpdir, "test_pred_dist.png"))


# --- Compare Tests ---


class TestCompareModels:
    @pytest.fixture
    def multi_model_data(self, sample_predictions):
        preds, labels = sample_predictions
        rng = np.random.RandomState(123)
        # Second model: slightly worse predictions
        preds2 = np.clip(preds + rng.normal(0, 0.1, len(preds)), 0.01, 0.99)
        return {
            "results": {
                "Model A": {"auc_roc": 0.85, "log_loss": 0.40, "accuracy": 0.80,
                             "precision": 0.75, "recall": 0.60, "f1": 0.67},
                "Model B": {"auc_roc": 0.80, "log_loss": 0.45, "accuracy": 0.77,
                             "precision": 0.70, "recall": 0.55, "f1": 0.62},
            },
            "predictions": {"Model A": preds, "Model B": preds2},
            "labels": labels,
        }

    def test_build_comparison_table(self, multi_model_data):
        table = build_comparison_table(multi_model_data["results"])
        assert len(table) == 2
        # Should be sorted by AUC descending
        assert table[0]["model"] == "Model A"
        assert table[1]["model"] == "Model B"

    def test_print_comparison_table(self, multi_model_data, capsys):
        table = build_comparison_table(multi_model_data["results"])
        print_comparison_table(table)
        captured = capsys.readouterr()
        assert "Model A" in captured.out
        assert "Model B" in captured.out

    def test_compare_generates_plots(self, multi_model_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            compare_models(
                multi_model_data["results"],
                multi_model_data["predictions"],
                multi_model_data["labels"],
                tmpdir,
            )
            assert os.path.exists(os.path.join(tmpdir, "roc_comparison.png"))
            assert os.path.exists(os.path.join(tmpdir, "auc_comparison.png"))
            assert os.path.exists(os.path.join(tmpdir, "comparison.json"))

    def test_compare_saves_json(self, multi_model_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = compare_models(
                multi_model_data["results"],
                multi_model_data["predictions"],
                multi_model_data["labels"],
                tmpdir,
            )
            assert "table" in result
            assert "model_results" in result

            with open(os.path.join(tmpdir, "comparison.json")) as f:
                saved = json.load(f)
            assert len(saved["table"]) == 2


class TestInferenceLatency:
    def test_measure_latency(self):
        def dummy_predict(dense, sparse):
            return dense.sum(axis=1)

        dense = np.random.rand(10, 13).astype(np.float32)
        sparse = np.random.randint(0, 100, (10, 26))
        latency = measure_inference_latency(dummy_predict, dense, sparse, n_runs=20)
        assert "mean_ms" in latency
        assert "p50_ms" in latency
        assert "p99_ms" in latency
        assert latency["mean_ms"] >= 0
        assert latency["p99_ms"] >= latency["p50_ms"]
