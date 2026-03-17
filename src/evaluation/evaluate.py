"""Model evaluation pipeline with metrics, plots, and analysis."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
)

from src.training.metrics import compute_metrics


def evaluate_model(
    predictions: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    output_dir: str,
    feature_importance: list[tuple[str, float]] | None = None,
) -> dict:
    """Run full evaluation: compute metrics, generate plots, save results.

    Args:
        predictions: predicted probabilities in [0, 1].
        labels: true binary labels.
        model_name: identifier for this model (used in filenames).
        output_dir: directory to save plots and results JSON.
        feature_importance: optional list of (feature_name, importance_score)
            pairs for feature importance plot (e.g., from XGBoost).

    Returns:
        Dict with all computed metrics.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = np.asarray(predictions).ravel()
    labels = np.asarray(labels).ravel()

    # Compute metrics
    metrics = compute_metrics(predictions, labels)

    # Generate plots
    plot_roc_curve(predictions, labels, model_name, output_dir)
    plot_precision_recall_curve(predictions, labels, model_name, output_dir)
    plot_calibration(predictions, labels, model_name, output_dir)
    plot_prediction_distribution(predictions, labels, model_name, output_dir)

    if feature_importance:
        plot_feature_importance(feature_importance, model_name, output_dir)

    # Save metrics to JSON
    with open(output_dir / f"{model_name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def plot_roc_curve(
    predictions: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    output_dir: Path,
) -> None:
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(labels, predictions)
    auc_val = compute_metrics(predictions, labels)["auc_roc"]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_roc.png", dpi=150)
    plt.close(fig)


def plot_precision_recall_curve(
    predictions: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    output_dir: Path,
) -> None:
    """Plot and save Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(labels, predictions)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, label=model_name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {model_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_pr.png", dpi=150)
    plt.close(fig)


def plot_calibration(
    predictions: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    output_dir: Path,
    n_bins: int = 10,
) -> None:
    """Plot and save calibration curve (reliability diagram)."""
    prob_true, prob_pred = calibration_curve(labels, predictions, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(prob_pred, prob_true, "o-", label=model_name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfectly calibrated")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(f"Calibration Plot — {model_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_calibration.png", dpi=150)
    plt.close(fig)


def plot_prediction_distribution(
    predictions: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    output_dir: Path,
) -> None:
    """Plot prediction distribution histogram, split by positive/negative class."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(
        predictions[labels == 0],
        bins=50,
        alpha=0.6,
        label="Negative (no click)",
        density=True,
    )
    ax.hist(
        predictions[labels == 1],
        bins=50,
        alpha=0.6,
        label="Positive (click)",
        density=True,
    )
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Density")
    ax.set_title(f"Prediction Distribution — {model_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_pred_dist.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(
    importance: list[tuple[str, float]],
    model_name: str,
    output_dir: Path,
    top_k: int = 20,
) -> None:
    """Plot top-k feature importance as horizontal bar chart."""
    top = importance[:top_k]
    names = [x[0] for x in reversed(top)]
    values = [float(x[1]) for x in reversed(top)]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names, values)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_k} Feature Importance — {model_name}")
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_feature_importance.png", dpi=150)
    plt.close(fig)
