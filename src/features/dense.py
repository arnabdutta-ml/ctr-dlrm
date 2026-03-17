"""Dense (numerical) feature processing for Criteo dataset."""

import json
from pathlib import Path

import numpy as np


class DenseFeatureProcessor:
    """Process the 13 dense (integer/count) features.

    Steps:
    1. Fill missing values (strategy: 'zero' or 'median')
    2. Log-transform: log(x + 1) — since these are count features
    3. Normalize: zero mean, unit variance
    """

    DENSE_COLS = [f"I{i}" for i in range(1, 14)]
    NUM_DENSE = 13

    def __init__(self, missing_strategy: str = "zero"):
        self.missing_strategy = missing_strategy
        self.medians: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None
        self._fitted = False

    def fit(self, data: np.ndarray) -> "DenseFeatureProcessor":
        """Learn statistics from training data.

        Args:
            data: array of shape (n_samples, 13) with possible NaNs.
        """
        if self.missing_strategy == "median":
            self.medians = np.nanmedian(data, axis=0)

        filled = self._fill_missing(data)
        log_transformed = np.log1p(np.clip(filled, 0, None))

        self.means = log_transformed.mean(axis=0)
        self.stds = log_transformed.std(axis=0)
        # Avoid division by zero for constant features
        self.stds[self.stds < 1e-7] = 1.0

        self._fitted = True
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Apply preprocessing to data.

        Args:
            data: array of shape (n_samples, 13) with possible NaNs.

        Returns:
            Processed array of shape (n_samples, 13).
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        filled = self._fill_missing(data)
        log_transformed = np.log1p(np.clip(filled, 0, None))
        normalized = (log_transformed - self.means) / self.stds
        return normalized.astype(np.float32)

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(data)
        return self.transform(data)

    def _fill_missing(self, data: np.ndarray) -> np.ndarray:
        """Fill NaN values based on configured strategy."""
        result = data.copy()
        mask = np.isnan(result)
        if self.missing_strategy == "zero":
            result[mask] = 0.0
        elif self.missing_strategy == "median":
            if self.medians is None:
                raise RuntimeError("Medians not computed. Call fit() first.")
            for col in range(result.shape[1]):
                col_mask = mask[:, col]
                result[col_mask, col] = self.medians[col]
        return result

    def save(self, path: str) -> None:
        """Save processor state to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        state = {
            "missing_strategy": self.missing_strategy,
            "medians": self.medians.tolist() if self.medians is not None else None,
            "means": self.means.tolist() if self.means is not None else None,
            "stds": self.stds.tolist() if self.stds is not None else None,
        }
        with open(path / "dense_processor.json", "w") as f:
            json.dump(state, f)

    @classmethod
    def load(cls, path: str) -> "DenseFeatureProcessor":
        """Load processor state from disk."""
        with open(Path(path) / "dense_processor.json") as f:
            state = json.load(f)
        processor = cls(missing_strategy=state["missing_strategy"])
        processor.medians = (
            np.array(state["medians"]) if state["medians"] is not None else None
        )
        processor.means = np.array(state["means"])
        processor.stds = np.array(state["stds"])
        processor._fitted = True
        return processor
