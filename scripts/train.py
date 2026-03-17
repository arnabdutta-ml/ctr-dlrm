"""CLI training script for all models (LR, XGBoost, DLRM)."""

import argparse
import os

import numpy as np
import torch
import yaml

from src.data.dataloader import get_dataloaders
from src.models.baseline_lr import LogisticRegressionBaseline
from src.models.baseline_xgb import XGBoostBaseline
from src.models.dlrm import DLRM
from src.training.early_stopping import EarlyStopping
from src.training.trainer import DLRMTrainer


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz_data(data_dir: str) -> dict:
    """Load preprocessed numpy data for baseline models."""
    splits = {}
    for name in ["train", "val", "test"]:
        path = os.path.join(data_dir, f"{name}.npz")
        if os.path.exists(path):
            data = np.load(path)
            splits[name] = {
                "dense": data["dense"],
                "sparse": data["sparse"],
                "labels": data["labels"],
            }
    return splits


def train_lr(data_dir: str, save_dir: str) -> None:
    data = load_npz_data(data_dir)
    model = LogisticRegressionBaseline(max_iter=100)
    results = model.train(
        data["train"]["dense"],
        data["train"]["sparse"],
        data["train"]["labels"],
        val_dense=data.get("val", {}).get("dense"),
        val_sparse=data.get("val", {}).get("sparse"),
        val_labels=data.get("val", {}).get("labels"),
    )
    model.save(save_dir)
    print(f"LR model saved to {save_dir}")

    if "test" in data:
        test_metrics = model.evaluate(
            data["test"]["dense"],
            data["test"]["sparse"],
            data["test"]["labels"],
        )
        print(f"Test AUC: {test_metrics['auc_roc']:.4f}")


def train_xgb(data_dir: str, save_dir: str) -> None:
    data = load_npz_data(data_dir)
    model = XGBoostBaseline(n_estimators=200, max_depth=8)
    results = model.train(
        data["train"]["dense"],
        data["train"]["sparse"],
        data["train"]["labels"],
        val_dense=data.get("val", {}).get("dense"),
        val_sparse=data.get("val", {}).get("sparse"),
        val_labels=data.get("val", {}).get("labels"),
    )
    model.save(save_dir)
    print(f"XGBoost model saved to {save_dir}")

    if "test" in data:
        test_metrics = model.evaluate(
            data["test"]["dense"],
            data["test"]["sparse"],
            data["test"]["labels"],
        )
        print(f"Test AUC: {test_metrics['auc_roc']:.4f}")


def train_dlrm(config_path: str, data_dir: str, save_dir: str,
               device: str, resume: str | None = None) -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    data_path = data_dir or config["data"]["path"]
    loaders = get_dataloaders(
        data_path,
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        pin_memory=config["data"].get("pin_memory", False),
    )

    model = DLRM(
        dense_dim=config["features"]["dense_dim"],
        embedding_table_sizes=config["features"]["hash_bucket_sizes"],
        embedding_dim=config["model"]["embedding_dim"],
        bottom_mlp_sizes=config["model"]["bottom_mlp_sizes"],
        top_mlp_sizes=config["model"]["top_mlp_sizes"],
        dropout=config["model"].get("dropout", 0.0),
    )

    param_counts = model.count_parameters()
    print(f"DLRM parameters: {param_counts}")

    early_stop = None
    es_config = config.get("early_stopping", {})
    if es_config.get("enabled", False):
        early_stop = EarlyStopping(
            patience=es_config.get("patience", 3),
            min_delta=es_config.get("min_delta", 0.0001),
        )

    trainer = DLRMTrainer(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders.get("val"),
        lr_dense=config["training"]["learning_rate_dense"],
        lr_sparse=config["training"]["learning_rate_sparse"],
        optimizer_type=config["training"].get("optimizer", "adagrad"),
        gradient_clip_norm=config["training"].get("gradient_clip_norm", 1.0),
        warmup_steps=config["training"].get("warmup_steps", 1000),
        device=device,
        save_dir=save_dir,
        log_every_n_steps=config["logging"].get("log_every_n_steps", 1000),
        eval_every_n_steps=config["training"].get("eval_every_n_steps", 5000),
    )

    if resume:
        trainer.load_checkpoint(resume)
        print(f"Resumed from {resume}")

    trainer.train(
        epochs=config["training"]["epochs"],
        early_stopping=early_stop,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CTR models")
    parser.add_argument(
        "--model", required=True, choices=["lr", "xgb", "dlrm"],
        help="Model to train",
    )
    parser.add_argument("--config", default="configs/default.yaml",
                        help="YAML config (DLRM only)")
    parser.add_argument("--data", default=None,
                        help="Data directory (overrides config)")
    parser.add_argument("--save-dir", default="checkpoints/",
                        help="Directory to save model")
    parser.add_argument("--device", default="cpu",
                        help="Device: 'cuda' or 'cpu'")
    parser.add_argument("--resume", default=None,
                        help="Checkpoint to resume from (DLRM only)")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)

    if args.model == "lr":
        data_dir = args.data or "data/processed/"
        train_lr(data_dir, args.save_dir)
    elif args.model == "xgb":
        data_dir = args.data or "data/processed/"
        train_xgb(data_dir, args.save_dir)
    elif args.model == "dlrm":
        train_dlrm(args.config, args.data, args.save_dir,
                    args.device, args.resume)


if __name__ == "__main__":
    main()
