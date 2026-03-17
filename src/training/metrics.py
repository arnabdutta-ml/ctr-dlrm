"""Evaluation metrics for CTR prediction."""

from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


class MetricsAccumulator:
    """Accumulates predictions across batches and computes metrics at the end.

    Usage:
        acc = MetricsAccumulator()
        for batch in dataloader:
            preds = model(batch)
            acc.update(preds, labels)
        results = acc.compute()
    """

    def __init__(self):
        self.predictions: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []

    def reset(self) -> None:
        self.predictions.clear()
        self.labels.clear()

    def update(self, predictions: np.ndarray, labels: np.ndarray) -> None:
        """Add a batch of predictions and labels."""
        self.predictions.append(np.asarray(predictions).ravel())
        self.labels.append(np.asarray(labels).ravel())

    def compute(self, threshold: float = 0.5) -> dict[str, float]:
        """Compute all metrics from accumulated predictions.

        Args:
            threshold: decision threshold for binary classification.

        Returns:
            Dict with metric names and values.
        """
        all_preds = np.concatenate(self.predictions)
        all_labels = np.concatenate(self.labels)
        return compute_metrics(all_preds, all_labels, threshold=threshold)


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute classification metrics for CTR prediction.

    Args:
        predictions: predicted probabilities in [0, 1].
        labels: true binary labels (0 or 1).
        threshold: decision threshold.

    Returns:
        Dict with: auc_roc, log_loss, accuracy, precision, recall, f1,
        calibration (mean_pred vs actual positive rate).
    """
    predictions = np.asarray(predictions).ravel()
    labels = np.asarray(labels).ravel()

    # Clip predictions to avoid log(0)
    clipped = np.clip(predictions, 1e-7, 1 - 1e-7)
    binary_preds = (predictions >= threshold).astype(int)

    metrics = {
        "auc_roc": float(roc_auc_score(labels, predictions)),
        "log_loss": float(log_loss(labels, clipped)),
        "accuracy": float(accuracy_score(labels, binary_preds)),
        "precision": float(precision_score(labels, binary_preds, zero_division=0)),
        "recall": float(recall_score(labels, binary_preds, zero_division=0)),
        "f1": float(f1_score(labels, binary_preds, zero_division=0)),
        "mean_predicted_ctr": float(predictions.mean()),
        "actual_ctr": float(labels.mean()),
    }
    metrics["calibration_error"] = abs(
        metrics["mean_predicted_ctr"] - metrics["actual_ctr"]
    )

    return metrics
