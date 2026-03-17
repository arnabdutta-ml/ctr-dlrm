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


def preprocess_full_criteo(
    input_path: str,
    output_dir: str,
    missing_strategy: str = "zero",
    hash_bucket_sizes: list[int] | None = None,
    chunk_size: int = 1_000_000,
    nrows: int | None = None,
) -> dict:
    """Preprocess the full Criteo dataset using chunked reading.

    Reads the file in chunks to avoid memory issues with the full 45.8M-row dataset.
    First pass: fit the dense processor on training portion.
    Second pass: transform all data and save splits.

    Args:
        input_path: path to train.txt (TSV, no header).
        output_dir: directory to save processed data.
        missing_strategy: 'zero' or 'median' for dense features.
        hash_bucket_sizes: list of 26 bucket sizes for sparse hashing.
        chunk_size: rows per chunk for reading.
        nrows: optional total row limit.

    Returns:
        dict with split sizes and processing info.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sparse_processor = SparseFeatureProcessor(hash_bucket_sizes=hash_bucket_sizes)

    # Count total rows
    print(f"Counting rows in {input_path}...")
    if nrows:
        total_rows = nrows
    else:
        total_rows = sum(1 for _ in open(input_path))
    print(f"  Total rows: {total_rows:,}")

    train_end = int(total_rows * 0.8)
    val_end = int(total_rows * 0.9)
    print(f"  Split: train={train_end:,}, val={val_end - train_end:,}, test={total_rows - val_end:,}")

    # --- Pass 1: Fit dense processor on training data ---
    print("Pass 1: Fitting dense processor on training data...")
    dense_processor = DenseFeatureProcessor(missing_strategy=missing_strategy)
    train_dense_chunks = []
    rows_read = 0

    for chunk in pd.read_csv(
        input_path, sep="\t", header=None, names=ALL_COLS,
        na_values="", keep_default_na=False,
        chunksize=chunk_size, nrows=nrows,
    ):
        chunk_start = rows_read
        chunk_end = rows_read + len(chunk)
        # Only use training portion for fitting
        train_portion = chunk.iloc[: max(0, min(len(chunk), train_end - chunk_start))]
        if len(train_portion) > 0:
            for col in DENSE_COLS:
                train_portion[col] = pd.to_numeric(train_portion[col], errors="coerce")
            train_dense_chunks.append(train_portion[DENSE_COLS].values.astype(np.float64))
        rows_read = chunk_end
        if rows_read >= train_end:
            break
        print(f"  Read {rows_read:,}/{train_end:,} training rows...", end="\r")

    all_train_dense = np.vstack(train_dense_chunks)
    dense_processor.fit(all_train_dense)
    del train_dense_chunks, all_train_dense
    dense_processor.save(str(output_dir))
    sparse_processor.save_config(str(output_dir))
    print(f"\n  Dense processor fitted on {train_end:,} rows")

    # --- Pass 2: Transform and save each split ---
    print("Pass 2: Transforming and saving splits...")
    split_data = {"train": [], "val": [], "test": []}
    rows_read = 0

    for chunk in pd.read_csv(
        input_path, sep="\t", header=None, names=ALL_COLS,
        na_values="", keep_default_na=False,
        chunksize=chunk_size, nrows=nrows,
    ):
        chunk_start = rows_read
        chunk_end = rows_read + len(chunk)

        for col in DENSE_COLS:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        for col in SPARSE_COLS:
            chunk[col] = chunk[col].astype(str)
        chunk[LABEL_COL] = chunk[LABEL_COL].astype(int)

        # Determine which split each row belongs to
        for i, row_idx in enumerate(range(chunk_start, chunk_end)):
            pass  # We process by slicing below

        # Slice chunk into splits
        for split_name, split_start, split_end in [
            ("train", 0, train_end),
            ("val", train_end, val_end),
            ("test", val_end, total_rows),
        ]:
            # Find overlap between chunk and split
            overlap_start = max(chunk_start, split_start) - chunk_start
            overlap_end = min(chunk_end, split_end) - chunk_start
            if overlap_start < overlap_end:
                sub = chunk.iloc[overlap_start:overlap_end]
                dense = dense_processor.transform(sub[DENSE_COLS].values.astype(np.float64))
                sparse = sparse_processor.transform(sub[SPARSE_COLS].values)
                labels = sub[LABEL_COL].values.astype(np.float32)
                split_data[split_name].append((dense, sparse, labels))

        rows_read = chunk_end
        print(f"  Processed {rows_read:,}/{total_rows:,} rows...", end="\r")

    print()

    # Concatenate and save each split
    info = {}
    for split_name in ["train", "val", "test"]:
        if split_data[split_name]:
            all_dense = np.vstack([x[0] for x in split_data[split_name]])
            all_sparse = np.vstack([x[1] for x in split_data[split_name]])
            all_labels = np.concatenate([x[2] for x in split_data[split_name]])

            np.savez(
                output_dir / f"{split_name}.npz",
                dense=all_dense,
                sparse=all_sparse,
                labels=all_labels,
            )
            info[f"{split_name}_size"] = len(all_labels)
            print(f"  Saved {split_name}.npz ({len(all_labels):,} samples)")

            del all_dense, all_sparse, all_labels
        split_data[split_name] = []  # free memory

    info["positive_rate_train"] = float(
        np.load(output_dir / "train.npz")["labels"].mean()
    )
    info["missing_strategy"] = missing_strategy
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
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use chunked processing for full Criteo dataset",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=1_000_000,
        help="Chunk size for full dataset processing",
    )
    args = parser.parse_args()

    if args.full:
        preprocess_full_criteo(
            input_path=args.input,
            output_dir=args.output,
            missing_strategy=args.missing_strategy,
            nrows=args.nrows,
            chunk_size=args.chunk_size,
        )
    else:
        preprocess_and_save(
            input_path=args.input,
            output_dir=args.output,
            missing_strategy=args.missing_strategy,
            nrows=args.nrows,
            is_sample=args.sample,
        )
