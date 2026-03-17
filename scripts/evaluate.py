"""CLI evaluation script: evaluate and compare all trained models."""

import argparse
import os

import numpy as np
import torch

from src.data.preprocess import load_sample_csv, DENSE_COLS, SPARSE_COLS, LABEL_COL
from src.evaluation.compare import compare_models, measure_inference_latency
from src.evaluation.evaluate import evaluate_model
from src.models.baseline_lr import LogisticRegressionBaseline
from src.models.baseline_xgb import XGBoostBaseline
from src.models.dlrm import DLRM
from src.training.metrics import compute_metrics


def load_test_data(data_dir: str) -> dict:
    """Load preprocessed test split."""
    path = os.path.join(data_dir, "test.npz")
    data = np.load(path)
    return {
        "dense": data["dense"],
        "sparse": data["sparse"],
        "labels": data["labels"],
    }


def evaluate_all(
    data_dir: str,
    model_dir: str,
    output_dir: str,
    dlrm_config: dict | None = None,
) -> None:
    """Evaluate all available models and generate comparison."""
    test = load_test_data(data_dir)
    all_results = {}
    all_predictions = {}

    # Logistic Regression
    lr_path = os.path.join(model_dir, "lr_model.joblib")
    if os.path.exists(lr_path):
        print("Evaluating Logistic Regression...")
        lr = LogisticRegressionBaseline.load(model_dir)
        lr_preds = lr.predict(test["dense"], test["sparse"])
        lr_metrics = evaluate_model(
            lr_preds, test["labels"], "logistic_regression", output_dir
        )
        latency = measure_inference_latency(
            lr.predict, test["dense"][:100], test["sparse"][:100]
        )
        lr_metrics["inference_ms"] = latency["mean_ms"]
        all_results["Logistic Regression"] = lr_metrics
        all_predictions["Logistic Regression"] = lr_preds

    # XGBoost
    xgb_path = os.path.join(model_dir, "xgb_model.json")
    if os.path.exists(xgb_path):
        print("Evaluating XGBoost...")
        xgb_model = XGBoostBaseline.load(model_dir)
        xgb_preds = xgb_model.predict(test["dense"], test["sparse"])
        fi = xgb_model.get_feature_importance(top_k=20)
        xgb_metrics = evaluate_model(
            xgb_preds, test["labels"], "xgboost", output_dir,
            feature_importance=fi,
        )
        latency = measure_inference_latency(
            xgb_model.predict, test["dense"][:100], test["sparse"][:100]
        )
        xgb_metrics["inference_ms"] = latency["mean_ms"]
        all_results["XGBoost"] = xgb_metrics
        all_predictions["XGBoost"] = xgb_preds

    # DLRM
    dlrm_path = os.path.join(model_dir, "best_model.pt")
    if os.path.exists(dlrm_path) and dlrm_config:
        print("Evaluating DLRM...")
        model = DLRM(
            dense_dim=dlrm_config.get("dense_dim", 13),
            embedding_table_sizes=dlrm_config["hash_bucket_sizes"],
            embedding_dim=dlrm_config["embedding_dim"],
            bottom_mlp_sizes=dlrm_config["bottom_mlp_sizes"],
            top_mlp_sizes=dlrm_config["top_mlp_sizes"],
        )
        ckpt = torch.load(dlrm_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        with torch.no_grad():
            dense_t = torch.from_numpy(test["dense"]).float()
            sparse_t = torch.from_numpy(test["sparse"]).long()
            dlrm_preds = model.predict(dense_t, sparse_t).squeeze(1).numpy()

        dlrm_metrics = evaluate_model(
            dlrm_preds, test["labels"], "dlrm", output_dir
        )
        param_counts = model.count_parameters()
        dlrm_metrics["param_count"] = param_counts["total"]
        all_results["DLRM"] = dlrm_metrics
        all_predictions["DLRM"] = dlrm_preds

    # Comparison
    if len(all_results) > 1:
        print("\nModel Comparison:")
        compare_models(
            all_results, all_predictions, test["labels"], output_dir
        )
    elif len(all_results) == 1:
        name = list(all_results.keys())[0]
        print(f"\nOnly one model found ({name}). Skipping comparison.")
        for k, v in all_results[name].items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument("--data", default="data/processed/",
                        help="Directory with test.npz")
    parser.add_argument("--models", default="checkpoints/",
                        help="Directory with saved models")
    parser.add_argument("--output", default="results/",
                        help="Directory to save evaluation results")
    args = parser.parse_args()

    evaluate_all(args.data, args.models, args.output)


if __name__ == "__main__":
    main()
