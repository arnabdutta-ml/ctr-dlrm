"""Training loop for DLRM with dual optimizer, checkpointing, and logging."""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.early_stopping import EarlyStopping
from src.training.metrics import MetricsAccumulator


class DLRMTrainer:
    """Trains DLRM with dual learning rates, gradient clipping, and checkpointing.

    Key design choices from Meta's DLRM:
    - Separate optimizers for sparse (embedding) and dense (MLP) parameters,
      because embeddings need a higher learning rate for convergence.
    - Adagrad optimizer (not Adam) — works better for sparse embeddings.
    - Linear warmup then constant LR schedule.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        lr_dense: float = 0.01,
        lr_sparse: float = 0.1,
        optimizer_type: str = "adagrad",
        weight_decay: float = 0.0,
        gradient_clip_norm: float = 1.0,
        warmup_steps: int = 1000,
        device: str = "cpu",
        save_dir: str = "checkpoints/",
        save_best: bool = True,
        save_latest: bool = True,
        log_every_n_steps: int = 1000,
        eval_every_n_steps: int = 5000,
        use_amp: bool = False,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.gradient_clip_norm = gradient_clip_norm
        self.warmup_steps = warmup_steps
        self.save_dir = Path(save_dir)
        self.save_best = save_best
        self.save_latest = save_latest
        self.log_every_n_steps = log_every_n_steps
        self.eval_every_n_steps = eval_every_n_steps
        self.use_amp = use_amp and device != "cpu"

        # Loss function — numerically stable version (includes sigmoid)
        self.criterion = nn.BCEWithLogitsLoss()

        # Dual optimizer: separate LRs for embeddings vs MLPs
        sparse_params = list(model.sparse_embedding.parameters())
        dense_params = (
            list(model.bottom_mlp.parameters())
            + list(model.top_mlp.parameters())
            + list(model.interaction.parameters())
        )

        opt_cls = torch.optim.Adagrad if optimizer_type == "adagrad" else torch.optim.Adam
        self.optimizer_sparse = opt_cls(
            sparse_params, lr=lr_sparse, weight_decay=weight_decay
        )
        self.optimizer_dense = opt_cls(
            dense_params, lr=lr_dense, weight_decay=weight_decay
        )

        # AMP scaler
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)

        # Tracking
        self.global_step = 0
        self.best_val_auc = 0.0
        self.history: list[dict] = []

    def train_epoch(self, epoch: int) -> dict:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        metrics_acc = MetricsAccumulator()

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}",
            leave=True,
        )

        for batch in pbar:
            dense = batch["dense_features"].to(self.device)
            sparse = batch["sparse_features"].to(self.device)
            labels = batch["label"].to(self.device)

            # Forward pass
            autocast_device = "cuda" if "cuda" in self.device else "cpu"
            with torch.amp.autocast(
                device_type=autocast_device, enabled=self.use_amp
            ):
                logits = self.model(dense, sparse)
                loss = self.criterion(logits.squeeze(1), labels)

            # Backward pass
            self.optimizer_sparse.zero_grad()
            self.optimizer_dense.zero_grad()

            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer_dense)
            self.scaler.unscale_(self.optimizer_sparse)
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.gradient_clip_norm
            )

            self.scaler.step(self.optimizer_sparse)
            self.scaler.step(self.optimizer_dense)
            self.scaler.update()

            # Learning rate warmup
            self._apply_warmup()

            # Track metrics
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            with torch.no_grad():
                probs = torch.sigmoid(logits.squeeze(1))
                metrics_acc.update(
                    probs.cpu().numpy(), labels.cpu().numpy()
                )

            # Logging
            if self.global_step % self.log_every_n_steps == 0:
                avg_loss = total_loss / num_batches
                pbar.set_postfix(
                    loss=f"{avg_loss:.4f}", step=self.global_step
                )

            # Mid-epoch validation
            if (
                self.val_loader
                and self.eval_every_n_steps > 0
                and self.global_step % self.eval_every_n_steps == 0
            ):
                val_metrics = self.evaluate()
                self._maybe_save_best(val_metrics["auc_roc"])
                self.model.train()

        train_metrics = metrics_acc.compute()
        train_metrics["loss"] = total_loss / max(num_batches, 1)
        return train_metrics

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Evaluate the model on the validation set."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        metrics_acc = MetricsAccumulator()
        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            dense = batch["dense_features"].to(self.device)
            sparse = batch["sparse_features"].to(self.device)
            labels = batch["label"].to(self.device)

            logits = self.model(dense, sparse)
            loss = self.criterion(logits.squeeze(1), labels)

            total_loss += loss.item()
            num_batches += 1

            probs = torch.sigmoid(logits.squeeze(1))
            metrics_acc.update(probs.cpu().numpy(), labels.cpu().numpy())

        metrics = metrics_acc.compute()
        metrics["loss"] = total_loss / max(num_batches, 1)
        return metrics

    def train(
        self,
        epochs: int = 3,
        early_stopping: EarlyStopping | None = None,
    ) -> list[dict]:
        """Full training loop over multiple epochs.

        Args:
            epochs: number of epochs to train.
            early_stopping: optional EarlyStopping callback.

        Returns:
            List of per-epoch result dicts with train and val metrics.
        """
        self.save_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            start = time.time()

            train_metrics = self.train_epoch(epoch)
            val_metrics = self.evaluate()

            elapsed = time.time() - start

            result = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "time_seconds": elapsed,
                "global_step": self.global_step,
            }
            self.history.append(result)

            # Logging
            print(
                f"Epoch {epoch}/{epochs} "
                f"| train_loss={train_metrics['loss']:.4f} "
                f"| train_auc={train_metrics['auc_roc']:.4f} "
                f"| val_loss={val_metrics.get('loss', 0):.4f} "
                f"| val_auc={val_metrics.get('auc_roc', 0):.4f} "
                f"| {elapsed:.1f}s"
            )

            # Checkpointing
            if val_metrics:
                self._maybe_save_best(val_metrics["auc_roc"])
            if self.save_latest:
                self._save_checkpoint("latest.pt")

            # Early stopping
            if early_stopping and val_metrics:
                if early_stopping(val_metrics["auc_roc"]):
                    print(
                        f"Early stopping at epoch {epoch} "
                        f"(best val AUC: {early_stopping.best_value:.4f})"
                    )
                    break

        # Save training history
        with open(self.save_dir / "history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        return self.history

    def _apply_warmup(self) -> None:
        """Linear learning rate warmup for the first N steps."""
        if self.global_step <= self.warmup_steps:
            scale = self.global_step / max(self.warmup_steps, 1)
            for optimizer in [self.optimizer_sparse, self.optimizer_dense]:
                for pg in optimizer.param_groups:
                    if "initial_lr" not in pg:
                        pg["initial_lr"] = pg["lr"]
                    pg["lr"] = pg["initial_lr"] * scale

    def _maybe_save_best(self, val_auc: float) -> None:
        """Save checkpoint if validation AUC improved."""
        if self.save_best and val_auc > self.best_val_auc:
            self.best_val_auc = val_auc
            self._save_checkpoint("best_model.pt")

    def _save_checkpoint(self, filename: str) -> None:
        """Save model and optimizer state."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_sparse_state_dict": self.optimizer_sparse.state_dict(),
            "optimizer_dense_state_dict": self.optimizer_dense.state_dict(),
            "global_step": self.global_step,
            "best_val_auc": self.best_val_auc,
        }
        torch.save(checkpoint, self.save_dir / filename)

    def load_checkpoint(self, path: str) -> None:
        """Resume training from a checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer_sparse.load_state_dict(
            checkpoint["optimizer_sparse_state_dict"]
        )
        self.optimizer_dense.load_state_dict(
            checkpoint["optimizer_dense_state_dict"]
        )
        self.global_step = checkpoint["global_step"]
        self.best_val_auc = checkpoint["best_val_auc"]
