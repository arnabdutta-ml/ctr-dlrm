"""XGBoost baseline for CTR prediction."""

import json
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb

from src.training.metrics import compute_metrics


class XGBoostBaseline:
    """XGBoost gradient boosting baseline for CTR prediction.

    Dense features are log-transformed (no normalization needed for trees).
    Sparse features are used as label-encoded integer indices — tree models
    handle categoricals natively via splits on index values.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 8,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        early_stopping_rounds: int = 10,
    ):
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "eval_metric": "auc",
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1,
        }
        self.early_stopping_rounds = early_stopping_rounds
        self.model: xgb.XGBClassifier | None = None
        self.feature_importance_: np.ndarray | None = None

    def _prepare_features(
        self, dense: np.ndarray, sparse: np.ndarray
    ) -> np.ndarray:
        """Concatenate dense and sparse features."""
        return np.hstack([dense, sparse.astype(np.float32)])

    def _feature_names(self) -> list[str]:
        """Generate feature names for interpretability."""
        dense_names = [f"I{i}" for i in range(1, 14)]
        sparse_names = [f"C{i}" for i in range(1, 27)]
        return dense_names + sparse_names

    def train(
        self,
        train_dense: np.ndarray,
        train_sparse: np.ndarray,
        train_labels: np.ndarray,
        val_dense: np.ndarray | None = None,
        val_sparse: np.ndarray | None = None,
        val_labels: np.ndarray | None = None,
    ) -> dict:
        """Train the XGBoost model.

        Args:
            train_dense: (n, 13) preprocessed dense features.
            train_sparse: (n, 26) hashed sparse feature indices.
            train_labels: (n,) binary labels.
            val_*: optional validation set for early stopping.

        Returns:
            Dict with training and validation metrics.
        """
        X_train = self._prepare_features(train_dense, train_sparse)
        y_train = train_labels.ravel()

        self.model = xgb.XGBClassifier(**self.params)

        fit_params = {}
        eval_set = [(X_train, y_train)]
        if val_dense is not None:
            X_val = self._prepare_features(val_dense, val_sparse)
            y_val = val_labels.ravel()
            eval_set.append((X_val, y_val))

        print(f"Training XGBoost on {len(y_train)} samples, {X_train.shape[1]} features...")

        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            verbose=50,
        )

        # Store feature importance
        self.feature_importance_ = self.model.feature_importances_

        # Training metrics
        train_preds = self.model.predict_proba(X_train)[:, 1]
        results = {"train": compute_metrics(train_preds, y_train)}
        print(f"  Train AUC: {results['train']['auc_roc']:.4f}")

        # Validation metrics
        if val_dense is not None:
            val_preds = self.model.predict_proba(X_val)[:, 1]
            results["val"] = compute_metrics(val_preds, y_val)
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

    def get_feature_importance(self, top_k: int = 20) -> list[tuple[str, float]]:
        """Get top-k most important features."""
        if self.feature_importance_ is None:
            raise RuntimeError("Train the model first.")
        names = self._feature_names()
        importance = list(zip(names, self.feature_importance_))
        importance.sort(key=lambda x: x[1], reverse=True)
        return importance[:top_k]

    def save(self, path: str) -> None:
        """Save model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path / "xgb_model.json"))

    @classmethod
    def load(cls, path: str) -> "XGBoostBaseline":
        """Load model from disk."""
        instance = cls.__new__(cls)
        instance.model = xgb.XGBClassifier()
        instance.model.load_model(str(Path(path) / "xgb_model.json"))
        instance.feature_importance_ = instance.model.feature_importances_
        return instance
