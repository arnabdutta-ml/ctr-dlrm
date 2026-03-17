"""Logistic Regression baseline for CTR prediction."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier

from src.training.metrics import compute_metrics


class LogisticRegressionBaseline:
    """Logistic Regression baseline using scikit-learn.

    For the Criteo dataset, dense features are log-transformed + normalized
    (reuse preprocessed dense features). Sparse features are used as integer
    indices directly (label-encoded), since feature hashing already maps them
    to a manageable index space.

    For large datasets that don't fit in memory, falls back to SGDClassifier
    with log loss for out-of-core training.
    """

    def __init__(
        self,
        solver: str = "lbfgs",
        max_iter: int = 100,
        C: float = 1.0,
        use_sgd: bool = False,
    ):
        self.use_sgd = use_sgd
        if use_sgd:
            self.model = SGDClassifier(
                loss="log_loss",
                alpha=1.0 / C,
                max_iter=max_iter,
                random_state=42,
            )
        else:
            self.model = LogisticRegression(
                solver=solver,
                max_iter=max_iter,
                C=C,
                random_state=42,
            )

    def _prepare_features(
        self, dense: np.ndarray, sparse: np.ndarray
    ) -> np.ndarray:
        """Concatenate dense and sparse features into a single matrix."""
        # Sparse indices are used as numerical features (label-encoded)
        return np.hstack([dense, sparse.astype(np.float32)])

    def train(
        self,
        train_dense: np.ndarray,
        train_sparse: np.ndarray,
        train_labels: np.ndarray,
        val_dense: np.ndarray | None = None,
        val_sparse: np.ndarray | None = None,
        val_labels: np.ndarray | None = None,
        max_samples: int | None = None,
    ) -> dict:
        """Train the logistic regression model.

        Args:
            train_dense: (n, 13) preprocessed dense features.
            train_sparse: (n, 26) hashed sparse feature indices.
            train_labels: (n,) binary labels.
            val_*: optional validation set for evaluation.
            max_samples: subsample training data if set.

        Returns:
            Dict with training and validation metrics.
        """
        X_train = self._prepare_features(train_dense, train_sparse)
        y_train = train_labels.ravel()

        if max_samples and len(y_train) > max_samples:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(y_train), max_samples, replace=False)
            X_train = X_train[idx]
            y_train = y_train[idx]

        print(f"Training LR on {len(y_train)} samples, {X_train.shape[1]} features...")
        self.model.fit(X_train, y_train)

        # Training metrics
        train_preds = self.model.predict_proba(X_train)[:, 1]
        results = {"train": compute_metrics(train_preds, y_train)}
        print(f"  Train AUC: {results['train']['auc_roc']:.4f}")

        # Validation metrics
        if val_dense is not None:
            X_val = self._prepare_features(val_dense, val_sparse)
            val_preds = self.model.predict_proba(X_val)[:, 1]
            results["val"] = compute_metrics(val_preds, val_labels.ravel())
            print(f"  Val AUC: {results['val']['auc_roc']:.4f}")

        return results

    def predict(self, dense: np.ndarray, sparse: np.ndarray) -> np.ndarray:
        """Predict click probabilities."""
        X = self._prepare_features(dense, sparse)
        return self.model.predict_proba(X)[:, 1]

    def evaluate(
        self, dense: np.ndarray, sparse: np.ndarray, labels: np.ndarray
    ) -> dict:
        """Evaluate on a test set."""
        preds = self.predict(dense, sparse)
        return compute_metrics(preds, labels.ravel())

    def save(self, path: str) -> None:
        """Save model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path / "lr_model.joblib")

    @classmethod
    def load(cls, path: str) -> "LogisticRegressionBaseline":
        """Load model from disk."""
        instance = cls.__new__(cls)
        instance.model = joblib.load(Path(path) / "lr_model.joblib")
        instance.use_sgd = isinstance(instance.model, SGDClassifier)
        return instance
