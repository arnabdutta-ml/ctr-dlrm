"""Tests for training loop, early stopping, and checkpointing."""

import os
import tempfile

import numpy as np
import torch
import pytest

from src.data.dataloader import get_dataloaders
from src.data.preprocess import preprocess_and_save
from src.models.dlrm import DLRM
from src.training.early_stopping import EarlyStopping
from src.training.trainer import DLRMTrainer


SAMPLE_PATH = "data/sample/train_sample.csv"


class TestEarlyStopping:
    def test_no_stop_when_improving(self):
        es = EarlyStopping(patience=3, min_delta=0.001, mode="max")
        assert es(0.5) is False
        assert es(0.6) is False
        assert es(0.7) is False
        assert not es.should_stop

    def test_stops_after_patience(self):
        es = EarlyStopping(patience=2, min_delta=0.001, mode="max")
        es(0.5)  # initial
        es(0.49)  # no improvement, counter=1
        result = es(0.48)  # no improvement, counter=2 -> stop
        assert result is True
        assert es.should_stop

    def test_resets_counter_on_improvement(self):
        es = EarlyStopping(patience=2, min_delta=0.001, mode="max")
        es(0.5)
        es(0.49)  # counter=1
        es(0.6)   # improvement -> counter=0
        assert es.counter == 0
        assert not es.should_stop

    def test_min_mode(self):
        es = EarlyStopping(patience=2, min_delta=0.001, mode="min")
        es(0.5)
        es(0.3)  # improvement (lower)
        assert es.best_value == 0.3

    def test_reset(self):
        es = EarlyStopping(patience=2)
        es(0.5)
        es(0.4)
        es.reset()
        assert es.best_value is None
        assert es.counter == 0
        assert not es.should_stop

    def test_min_delta(self):
        es = EarlyStopping(patience=2, min_delta=0.1, mode="max")
        es(0.5)
        # 0.55 is better but not by min_delta=0.1
        es(0.55)
        assert es.counter == 1


class TestTrainer:
    @pytest.fixture
    def setup(self):
        """Create processed data and model for training tests."""
        tmpdir = tempfile.mkdtemp()
        preprocess_and_save(
            input_path=SAMPLE_PATH,
            output_dir=tmpdir,
            missing_strategy="zero",
            hash_bucket_sizes=[100] * 26,
            is_sample=True,
        )
        loaders = get_dataloaders(
            tmpdir, batch_size=64, num_workers=0, pin_memory=False
        )
        model = DLRM(
            dense_dim=13,
            embedding_table_sizes=[100] * 26,
            embedding_dim=16,
            bottom_mlp_sizes=[32, 16],
            top_mlp_sizes=[64, 32, 1],
        )
        return model, loaders, tmpdir

    def test_one_step_reduces_loss(self, setup):
        """A single training step should reduce loss on the same batch."""
        model, loaders, tmpdir = setup
        trainer = DLRMTrainer(
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders.get("val"),
            device="cpu",
            save_dir=os.path.join(tmpdir, "ckpt"),
            warmup_steps=0,
            log_every_n_steps=9999,
            eval_every_n_steps=0,
        )

        # Get a batch
        batch = next(iter(loaders["train"]))
        dense = batch["dense_features"]
        sparse = batch["sparse_features"]
        labels = batch["label"]

        # Loss before training
        model.eval()
        with torch.no_grad():
            logits = model(dense, sparse)
            loss_before = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.squeeze(1), labels
            ).item()

        # Train one epoch
        model.train()
        trainer.train_epoch(1)

        # Loss after training
        model.eval()
        with torch.no_grad():
            logits = model(dense, sparse)
            loss_after = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.squeeze(1), labels
            ).item()

        # Loss should decrease (model is fitting the training data)
        assert loss_after < loss_before

    def test_evaluate_returns_metrics(self, setup):
        model, loaders, tmpdir = setup
        trainer = DLRMTrainer(
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders.get("val"),
            device="cpu",
            save_dir=os.path.join(tmpdir, "ckpt"),
            warmup_steps=0,
        )
        metrics = trainer.evaluate()
        assert "auc_roc" in metrics
        assert "loss" in metrics
        assert 0 <= metrics["auc_roc"] <= 1

    def test_checkpoint_save_load(self, setup):
        model, loaders, tmpdir = setup
        ckpt_dir = os.path.join(tmpdir, "ckpt")
        trainer = DLRMTrainer(
            model=model,
            train_loader=loaders["train"],
            device="cpu",
            save_dir=ckpt_dir,
            warmup_steps=0,
            log_every_n_steps=9999,
            eval_every_n_steps=0,
        )
        trainer.train_epoch(1)

        trainer._save_checkpoint("test_ckpt.pt")
        ckpt_path = os.path.join(ckpt_dir, "test_ckpt.pt")
        assert os.path.exists(ckpt_path)

        # Create new model and load checkpoint
        model2 = DLRM(
            dense_dim=13,
            embedding_table_sizes=[100] * 26,
            embedding_dim=16,
            bottom_mlp_sizes=[32, 16],
            top_mlp_sizes=[64, 32, 1],
        )
        trainer2 = DLRMTrainer(
            model=model2,
            train_loader=loaders["train"],
            device="cpu",
            save_dir=ckpt_dir,
        )
        trainer2.load_checkpoint(ckpt_path)

        # Weights should match
        batch = next(iter(loaders["train"]))
        model.eval()
        model2.eval()
        with torch.no_grad():
            out1 = model(batch["dense_features"], batch["sparse_features"])
            out2 = model2(batch["dense_features"], batch["sparse_features"])
        torch.testing.assert_close(out1, out2)

    def test_full_training_loop(self, setup):
        """Train for 2 epochs and verify history is recorded."""
        model, loaders, tmpdir = setup
        trainer = DLRMTrainer(
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders.get("val"),
            device="cpu",
            save_dir=os.path.join(tmpdir, "ckpt"),
            warmup_steps=0,
            log_every_n_steps=9999,
            eval_every_n_steps=0,
        )
        history = trainer.train(epochs=2)
        assert len(history) == 2
        assert "train" in history[0]
        assert "val" in history[0]

    def test_gradient_flow(self, setup):
        """Verify all model parameters receive gradients."""
        model, loaders, tmpdir = setup
        batch = next(iter(loaders["train"]))
        logits = model(batch["dense_features"], batch["sparse_features"])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits.squeeze(1), batch["label"]
        )
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                # At least some gradients should be non-zero
                assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"
