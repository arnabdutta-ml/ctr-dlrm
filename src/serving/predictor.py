"""Model loading and inference for serving."""

import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from src.features.dense import DenseFeatureProcessor
from src.features.sparse import SparseFeatureProcessor
from src.models.dlrm import DLRM


class DLRMPredictor:
    """Loads a trained DLRM model and runs inference with preprocessing.

    Handles the full pipeline: raw features -> preprocessing -> model -> probability.
    Tracks latency metrics for the /metrics endpoint.
    """

    def __init__(
        self,
        model_path: str,
        processor_dir: str,
        embedding_table_sizes: list[int],
        embedding_dim: int = 64,
        bottom_mlp_sizes: list[int] | None = None,
        top_mlp_sizes: list[int] | None = None,
        device: str = "cpu",
        model_version: str = "dlrm-v1",
    ):
        self.device = device
        self.model_version = model_version

        # Load preprocessors
        self.dense_processor = DenseFeatureProcessor.load(processor_dir)
        self.sparse_processor = SparseFeatureProcessor.load_config(processor_dir)

        # Load model
        if bottom_mlp_sizes is None:
            bottom_mlp_sizes = [256, 128, embedding_dim]
        if top_mlp_sizes is None:
            top_mlp_sizes = [512, 256, 1]

        self.model = DLRM(
            dense_dim=13,
            embedding_table_sizes=embedding_table_sizes,
            embedding_dim=embedding_dim,
            bottom_mlp_sizes=bottom_mlp_sizes,
            top_mlp_sizes=top_mlp_sizes,
        )

        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(device)
        self.model.eval()

        # Latency tracking
        self._latencies: deque[float] = deque(maxlen=10000)
        self._total_requests = 0

    def predict(
        self, dense_features: list[list[float]], sparse_features: list[list[str]]
    ) -> list[float]:
        """Run inference on a batch of ad features.

        Args:
            dense_features: list of lists, each inner list has 13 floats.
            sparse_features: list of lists, each inner list has 26 hex strings.

        Returns:
            List of click probabilities.
        """
        start = time.perf_counter()

        # Preprocess dense
        dense_arr = np.array(dense_features, dtype=np.float64)
        dense_processed = self.dense_processor.transform(dense_arr)

        # Preprocess sparse
        sparse_arr = np.array(sparse_features, dtype=object)
        sparse_processed = self.sparse_processor.transform(sparse_arr)

        # Convert to tensors
        dense_t = torch.from_numpy(dense_processed).float().to(self.device)
        sparse_t = torch.from_numpy(sparse_processed).long().to(self.device)

        # Inference
        with torch.no_grad():
            probs = self.model.predict(dense_t, sparse_t).squeeze(1)

        result = probs.cpu().numpy().tolist()

        elapsed_ms = (time.perf_counter() - start) * 1000
        self._latencies.append(elapsed_ms)
        self._total_requests += len(result)

        return result

    def predict_single(
        self, dense_features: list[float], sparse_features: list[str]
    ) -> tuple[float, float]:
        """Predict for a single ad. Returns (probability, latency_ms)."""
        start = time.perf_counter()
        probs = self.predict([dense_features], [sparse_features])
        latency_ms = (time.perf_counter() - start) * 1000
        return probs[0], latency_ms

    def get_metrics(self) -> dict:
        """Return serving metrics."""
        latencies = list(self._latencies)
        if not latencies:
            return {
                "total_requests": 0,
                "avg_latency_ms": 0.0,
                "p99_latency_ms": 0.0,
            }
        return {
            "total_requests": self._total_requests,
            "avg_latency_ms": float(np.mean(latencies)),
            "p99_latency_ms": float(np.percentile(latencies, 99)),
        }


class MockPredictor:
    """A mock predictor for testing without a trained model.

    Returns random predictions with realistic latency tracking.
    """

    def __init__(self, model_version: str = "mock-v1"):
        self.model_version = model_version
        self._latencies: deque[float] = deque(maxlen=10000)
        self._total_requests = 0

    def predict(
        self, dense_features: list[list[float]], sparse_features: list[list[str]]
    ) -> list[float]:
        start = time.perf_counter()
        rng = np.random.RandomState()
        result = rng.uniform(0.1, 0.9, size=len(dense_features)).tolist()
        elapsed_ms = (time.perf_counter() - start) * 1000
        self._latencies.append(elapsed_ms)
        self._total_requests += len(result)
        return result

    def predict_single(
        self, dense_features: list[float], sparse_features: list[str]
    ) -> tuple[float, float]:
        start = time.perf_counter()
        probs = self.predict([dense_features], [sparse_features])
        latency_ms = (time.perf_counter() - start) * 1000
        return probs[0], latency_ms

    def get_metrics(self) -> dict:
        latencies = list(self._latencies)
        if not latencies:
            return {"total_requests": 0, "avg_latency_ms": 0.0, "p99_latency_ms": 0.0}
        return {
            "total_requests": self._total_requests,
            "avg_latency_ms": float(np.mean(latencies)),
            "p99_latency_ms": float(np.percentile(latencies, 99)),
        }
