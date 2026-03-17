"""Compare multiple models side-by-side with plots and tables."""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from src.training.metrics import compute_metrics


def compare_models(
    results: dict[str, dict],
    predictions: dict[str, np.ndarray],
    labels: np.ndarray,
    output_dir: str,
) -> dict:
    """Generate comparison table, overlay plots, and save results.

    Args:
        results: dict mapping model_name -> metrics dict.
        predictions: dict mapping model_name -> predicted probabilities.
        labels: true binary labels (same for all models).
        output_dir: directory to save comparison artifacts.

    Returns:
        Comparison summary dict.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build comparison table
    table = build_comparison_table(results)

    # Print table
    print_comparison_table(table)

    # Overlay ROC curves
    plot_roc_overlay(predictions, labels, output_dir)

    # AUC bar chart
    plot_auc_bar_chart(results, output_dir)

    # Save comparison JSON
    comparison = {
        "table": table,
        "model_results": {k: v for k, v in results.items()},
    }
    with open(output_dir / "comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    return comparison


def build_comparison_table(
    results: dict[str, dict],
) -> list[dict]:
    """Build a comparison table from model results.

    Args:
        results: dict mapping model_name -> metrics dict. Each metrics dict
            should include at least auc_roc, log_loss, accuracy.
            Optionally includes param_count and inference_ms.

    Returns:
        List of row dicts for the comparison table.
    """
    rows = []
    for name, metrics in results.items():
        row = {
            "model": name,
            "auc_roc": metrics.get("auc_roc", 0),
            "log_loss": metrics.get("log_loss", 0),
            "accuracy": metrics.get("accuracy", 0),
            "precision": metrics.get("precision", 0),
            "recall": metrics.get("recall", 0),
            "f1": metrics.get("f1", 0),
        }
        if "param_count" in metrics:
            row["params"] = metrics["param_count"]
        if "inference_ms" in metrics:
            row["inference_ms"] = metrics["inference_ms"]
        rows.append(row)

    # Sort by AUC descending
    rows.sort(key=lambda r: r["auc_roc"], reverse=True)
    return rows


def print_comparison_table(table: list[dict]) -> None:
    """Print a formatted comparison table to stdout."""
    # Header
    header = (
        f"{'Model':<25} {'AUC-ROC':>8} {'Log Loss':>9} "
        f"{'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for row in table:
        line = (
            f"{row['model']:<25} {row['auc_roc']:>8.4f} {row['log_loss']:>9.4f} "
            f"{row['accuracy']:>9.4f} {row['precision']:>10.4f} "
            f"{row['recall']:>8.4f} {row['f1']:>8.4f}"
        )
        print(line)

    print("-" * len(header))


def plot_roc_overlay(
    predictions: dict[str, np.ndarray],
    labels: np.ndarray,
    output_dir: Path,
) -> None:
    """Plot ROC curves for all models on one figure."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, preds in predictions.items():
        fpr, tpr, _ = roc_curve(labels, preds)
        auc_val = compute_metrics(preds, labels)["auc_roc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "roc_comparison.png", dpi=150)
    plt.close(fig)


def plot_auc_bar_chart(
    results: dict[str, dict],
    output_dir: Path,
) -> None:
    """Bar chart comparing AUC across models."""
    names = list(results.keys())
    aucs = [results[n]["auc_roc"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, aucs, color=["#4C72B0", "#55A868", "#C44E52"][:len(names)])

    # Add value labels on bars
    for bar, auc in zip(bars, aucs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.002,
            f"{auc:.4f}",
            ha="center",
            fontweight="bold",
        )

    ax.set_ylabel("AUC-ROC")
    ax.set_title("Model Comparison — AUC-ROC")
    ax.set_ylim(min(aucs) - 0.05, max(aucs) + 0.03)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(output_dir / "auc_comparison.png", dpi=150)
    plt.close(fig)


def measure_inference_latency(
    predict_fn,
    dense: np.ndarray,
    sparse: np.ndarray,
    n_runs: int = 100,
) -> dict[str, float]:
    """Measure inference latency for a model's predict function.

    Args:
        predict_fn: callable that takes (dense, sparse) and returns predictions.
        dense: sample dense features.
        sparse: sample sparse features.
        n_runs: number of runs for averaging.

    Returns:
        Dict with mean_ms, p50_ms, p99_ms.
    """
    latencies = []
    for _ in range(n_runs):
        start = time.perf_counter()
        predict_fn(dense, sparse)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        latencies.append(elapsed)

    latencies = np.array(latencies)
    return {
        "mean_ms": float(latencies.mean()),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p99_ms": float(np.percentile(latencies, 99)),
    }
