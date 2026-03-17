"""Criteo dataset preprocessing pipeline."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.dense import DenseFeatureProcessor
from src.features.sparse import SparseFeatureProcessor

# Column names for the Criteo dataset
LABEL_COL = "label"
DENSE_COLS = [f"I{i}" for i in range(1, 14)]
SPARSE_COLS = [f"C{i}" for i in range(1, 27)]
ALL_COLS = [LABEL_COL] + DENSE_COLS + SPARSE_COLS


def load_criteo_tsv(path: str, nrows: int | None = None) -> pd.DataFrame:
    """Load Criteo TSV file (no header row).

    Args:
        path: path to the TSV file (train.txt or similar).
        nrows: optional limit on number of rows to read.

    Returns:
        DataFrame with named columns.
    """
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=ALL_COLS,
        nrows=nrows,
        na_values="",
        keep_default_na=False,
    )
    # Ensure label is integer
    df[LABEL_COL] = df[LABEL_COL].astype(int)
    # Dense cols as float (allows NaN)
    for col in DENSE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Sparse cols as string
    for col in SPARSE_COLS:
        df[col] = df[col].astype(str)
    return df


def load_sample_csv(path: str) -> pd.DataFrame:
    """Load the synthetic sample CSV (has header row)."""
    df = pd.read_csv(path)
    df[LABEL_COL] = df[LABEL_COL].astype(int)
    for col in DENSE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in SPARSE_COLS:
        df[col] = df[col].astype(str)
    return df


def time_based_split(
    df: pd.DataFrame, train_frac: float = 0.8, val_frac: float = 0.1
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data chronologically (no shuffling).

    Since Criteo data is temporally ordered, we preserve that ordering.
    """
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)

    return train_df, val_df, test_df


def preprocess_and_save(
    input_path: str,
    output_dir: str,
    missing_strategy: str = "zero",
    hash_bucket_sizes: list[int] | None = None,
    nrows: int | None = None,
    is_sample: bool = False,
) -> dict:
    """Run the full preprocessing pipeline and save results.

    Args:
        input_path: path to input data file.
        output_dir: directory to save processed data.
        missing_strategy: 'zero' or 'median' for dense features.
        hash_bucket_sizes: list of 26 bucket sizes for sparse hashing.
        nrows: optional row limit.
        is_sample: if True, load as CSV with header.

    Returns:
        dict with split sizes and processing info.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"Loading data from {input_path}...")
    if is_sample:
        df = load_sample_csv(input_path)
    else:
        df = load_criteo_tsv(input_path, nrows=nrows)
    print(f"  Loaded {len(df)} rows")

    # Split
    train_df, val_df, test_df = time_based_split(df)
    print(
        f"  Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    # Process dense features
    dense_processor = DenseFeatureProcessor(missing_strategy=missing_strategy)
    train_dense = dense_processor.fit_transform(
        train_df[DENSE_COLS].values.astype(np.float64)
    )
    val_dense = dense_processor.transform(
        val_df[DENSE_COLS].values.astype(np.float64)
    )
    test_dense = dense_processor.transform(
        test_df[DENSE_COLS].values.astype(np.float64)
    )
    dense_processor.save(str(output_dir))
    print("  Dense features processed")

    # Process sparse features
    sparse_processor = SparseFeatureProcessor(hash_bucket_sizes=hash_bucket_sizes)
    train_sparse = sparse_processor.transform(train_df[SPARSE_COLS].values)
    val_sparse = sparse_processor.transform(val_df[SPARSE_COLS].values)
    test_sparse = sparse_processor.transform(test_df[SPARSE_COLS].values)
    sparse_processor.save_config(str(output_dir))
    print("  Sparse features processed")

    # Extract labels
    train_labels = train_df[LABEL_COL].values.astype(np.float32)
    val_labels = val_df[LABEL_COL].values.astype(np.float32)
    test_labels = test_df[LABEL_COL].values.astype(np.float32)

    # Save as npz
    for split_name, dense, sparse, labels in [
        ("train", train_dense, train_sparse, train_labels),
        ("val", val_dense, val_sparse, val_labels),
        ("test", test_dense, test_sparse, test_labels),
    ]:
        np.savez(
            output_dir / f"{split_name}.npz",
            dense=dense,
            sparse=sparse,
            labels=labels,
        )
        print(f"  Saved {split_name}.npz ({len(labels)} samples)")

    info = {
        "train_size": len(train_labels),
        "val_size": len(val_labels),
        "test_size": len(test_labels),
        "positive_rate_train": float(train_labels.mean()),
        "missing_strategy": missing_strategy,
    }
    print(f"  Positive rate (train): {info['positive_rate_train']:.3f}")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Criteo dataset")
    parser.add_argument(
        "--input", required=True, help="Path to input data file"
    )
    parser.add_argument(
        "--output", default="data/processed/", help="Output directory"
    )
    parser.add_argument(
        "--missing-strategy",
        default="zero",
        choices=["zero", "median"],
        help="Missing value strategy for dense features",
    )
    parser.add_argument(
        "--nrows", type=int, default=None, help="Limit rows to read"
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Input is a sample CSV with header",
    )
    args = parser.parse_args()

    preprocess_and_save(
        input_path=args.input,
        output_dir=args.output,
        missing_strategy=args.missing_strategy,
        nrows=args.nrows,
        is_sample=args.sample,
    )
