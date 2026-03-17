"""Sparse (categorical) feature processing for Criteo dataset."""

import json
from pathlib import Path

import mmh3
import numpy as np


class SparseFeatureProcessor:
    """Process the 26 sparse (categorical) features via feature hashing.

    Each categorical column has very high cardinality (some >10M unique values).
    We use MurmurHash3 to map hex strings to fixed-size embedding table indices.

    The transform is stateless — hashing is deterministic, so no fitting needed.
    """

    SPARSE_COLS = [f"C{i}" for i in range(1, 27)]
    NUM_SPARSE = 26
    MISSING_TOKEN = "__MISSING__"

    def __init__(self, hash_bucket_sizes: list[int] | None = None):
        if hash_bucket_sizes is None:
            self.hash_bucket_sizes = [1_000_000] * self.NUM_SPARSE
        else:
            if len(hash_bucket_sizes) != self.NUM_SPARSE:
                raise ValueError(
                    f"Expected {self.NUM_SPARSE} bucket sizes, "
                    f"got {len(hash_bucket_sizes)}"
                )
            self.hash_bucket_sizes = hash_bucket_sizes

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Hash sparse features to embedding table indices.

        Args:
            data: array of shape (n_samples, 26) with string values (object dtype).
                  Missing values should be empty strings or NaN-like.

        Returns:
            Integer array of shape (n_samples, 26) with hashed indices.
        """
        n_samples = data.shape[0]
        result = np.zeros((n_samples, self.NUM_SPARSE), dtype=np.int64)

        for col_idx in range(self.NUM_SPARSE):
            bucket_size = self.hash_bucket_sizes[col_idx]
            col_data = data[:, col_idx]
            # Vectorize: replace missing values, then hash column at once
            clean = np.where(
                (col_data == None) | (col_data == "") | (col_data == "nan"),
                self.MISSING_TOKEN,
                col_data,
            )
            hashes = np.array(
                [abs(mmh3.hash(str(v), seed=col_idx)) % bucket_size for v in clean],
                dtype=np.int64,
            )
            result[:, col_idx] = hashes

        return result

    def transform_batch(self, data: list[list[str]]) -> np.ndarray:
        """Transform a batch of sparse features (for serving).

        Args:
            data: list of lists, each inner list has 26 string values.

        Returns:
            Integer array of shape (batch_size, 26).
        """
        arr = np.array(data, dtype=object)
        return self.transform(arr)

    def get_embedding_table_sizes(self) -> list[int]:
        """Return the number of embeddings for each sparse feature."""
        return list(self.hash_bucket_sizes)

    def save_config(self, path: str) -> None:
        """Save hash configuration to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        config = {"hash_bucket_sizes": self.hash_bucket_sizes}
        with open(path / "sparse_processor.json", "w") as f:
            json.dump(config, f)

    @classmethod
    def load_config(cls, path: str) -> "SparseFeatureProcessor":
        """Load hash configuration from disk."""
        with open(Path(path) / "sparse_processor.json") as f:
            config = json.load(f)
        return cls(hash_bucket_sizes=config["hash_bucket_sizes"])
