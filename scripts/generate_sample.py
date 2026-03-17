"""Generate a synthetic sample dataset mimicking Criteo format."""

import os
import random
import string

import numpy as np
import pandas as pd


def generate_hex_string(length: int = 8) -> str:
    """Generate a random hex string."""
    return "".join(random.choices("0123456789abcdef", k=length))


def generate_sample(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic data mimicking the Criteo dataset.

    Produces a DataFrame with:
    - label: binary (0/1) with ~25% positive rate
    - I1..I13: integer count features (some with missing values)
    - C1..C26: hex string categorical features (some with missing values)
    """
    rng = np.random.RandomState(seed)
    random.seed(seed)

    data = {}

    # Label: ~25% positive rate
    data["label"] = rng.binomial(1, 0.25, size=n_rows)

    # Dense features I1-I13: integer counts with varying distributions
    for i in range(1, 14):
        # Different features have different scales
        scale = rng.choice([1, 10, 100, 1000])
        values = rng.exponential(scale=scale, size=n_rows).astype(float)
        values = np.round(values).astype(float)
        # Introduce ~10% missing values
        missing_mask = rng.random(n_rows) < 0.10
        values[missing_mask] = np.nan
        data[f"I{i}"] = values

    # Sparse features C1-C26: hex strings with varying cardinality
    for i in range(1, 27):
        cardinality = rng.choice([50, 200, 1000, 5000])
        vocab = [generate_hex_string() for _ in range(cardinality)]
        values = [random.choice(vocab) for _ in range(n_rows)]
        # Introduce ~5% missing values
        for j in range(n_rows):
            if rng.random() < 0.05:
                values[j] = ""
        data[f"C{i}"] = values

    return pd.DataFrame(data)


if __name__ == "__main__":
    df = generate_sample(n_rows=1000)
    os.makedirs("data/sample", exist_ok=True)
    df.to_csv("data/sample/train_sample.csv", index=False)
    print(f"Generated sample dataset: {len(df)} rows")
    print(f"  Positive rate: {df['label'].mean():.3f}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Saved to data/sample/train_sample.csv")
