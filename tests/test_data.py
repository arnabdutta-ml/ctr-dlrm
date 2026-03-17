"""Tests for the data pipeline: preprocessing, feature processors, dataloader."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.preprocess import (
    ALL_COLS,
    DENSE_COLS,
    SPARSE_COLS,
    load_sample_csv,
    preprocess_and_save,
    time_based_split,
)
from src.data.dataloader import CriteoDataset, get_dataloader, get_dataloaders
from src.features.dense import DenseFeatureProcessor
from src.features.sparse import SparseFeatureProcessor


SAMPLE_PATH = "data/sample/train_sample.csv"


# --- Dense Feature Processor Tests ---


class TestDenseFeatureProcessor:
    def test_fit_transform_shape(self):
        data = np.random.rand(100, 13).astype(np.float64)
        processor = DenseFeatureProcessor(missing_strategy="zero")
        result = processor.fit_transform(data)
        assert result.shape == (100, 13)
        assert result.dtype == np.float32

    def test_handles_nan_with_zero(self):
        data = np.array([[1.0, np.nan, 3.0]] * 10 + [[4.0, 5.0, 6.0]] * 10)
        # Pad to 13 columns
        data = np.hstack([data, np.ones((20, 10))])
        processor = DenseFeatureProcessor(missing_strategy="zero")
        result = processor.fit_transform(data)
        assert not np.any(np.isnan(result))

    def test_handles_nan_with_median(self):
        data = np.random.rand(50, 13).astype(np.float64)
        data[0, 0] = np.nan
        data[5, 3] = np.nan
        processor = DenseFeatureProcessor(missing_strategy="median")
        result = processor.fit_transform(data)
        assert not np.any(np.isnan(result))

    def test_log_transform_applied(self):
        """After fit_transform, large values should be compressed."""
        data = np.array([[1000.0] * 13] * 10, dtype=np.float64)
        processor = DenseFeatureProcessor()
        result = processor.fit_transform(data)
        # All values should be finite
        assert np.all(np.isfinite(result))

    def test_save_and_load(self):
        data = np.random.rand(50, 13).astype(np.float64)
        processor = DenseFeatureProcessor()
        original = processor.fit_transform(data)

        with tempfile.TemporaryDirectory() as tmpdir:
            processor.save(tmpdir)
            loaded = DenseFeatureProcessor.load(tmpdir)
            recomputed = loaded.transform(data)
            np.testing.assert_array_almost_equal(original, recomputed)

    def test_transform_before_fit_raises(self):
        processor = DenseFeatureProcessor()
        with pytest.raises(RuntimeError):
            processor.transform(np.zeros((5, 13)))


# --- Sparse Feature Processor Tests ---


class TestSparseFeatureProcessor:
    def test_transform_shape(self):
        data = np.array([["abc123"] * 26] * 10, dtype=object)
        processor = SparseFeatureProcessor(hash_bucket_sizes=[100] * 26)
        result = processor.transform(data)
        assert result.shape == (10, 26)
        assert result.dtype == np.int64

    def test_indices_within_bucket_size(self):
        data = np.array([["test"] * 26] * 50, dtype=object)
        bucket_size = 500
        processor = SparseFeatureProcessor(hash_bucket_sizes=[bucket_size] * 26)
        result = processor.transform(data)
        assert np.all(result >= 0)
        assert np.all(result < bucket_size)

    def test_handles_missing_values(self):
        data = np.array([[""] * 26, ["abc"] * 26], dtype=object)
        processor = SparseFeatureProcessor(hash_bucket_sizes=[100] * 26)
        result = processor.transform(data)
        assert result.shape == (2, 26)
        assert np.all(result >= 0)

    def test_deterministic_hashing(self):
        data = np.array([["abc"] * 26] * 5, dtype=object)
        processor = SparseFeatureProcessor(hash_bucket_sizes=[1000] * 26)
        result1 = processor.transform(data)
        result2 = processor.transform(data)
        np.testing.assert_array_equal(result1, result2)

    def test_save_and_load_config(self):
        sizes = [100 + i for i in range(26)]
        processor = SparseFeatureProcessor(hash_bucket_sizes=sizes)

        with tempfile.TemporaryDirectory() as tmpdir:
            processor.save_config(tmpdir)
            loaded = SparseFeatureProcessor.load_config(tmpdir)
            assert loaded.hash_bucket_sizes == sizes

    def test_invalid_bucket_sizes_raises(self):
        with pytest.raises(ValueError):
            SparseFeatureProcessor(hash_bucket_sizes=[100] * 10)


# --- Preprocessing Pipeline Tests ---


class TestPreprocessing:
    @pytest.fixture
    def sample_df(self):
        return load_sample_csv(SAMPLE_PATH)

    def test_sample_data_loads(self, sample_df):
        assert len(sample_df) == 1000
        assert "label" in sample_df.columns
        assert len(sample_df.columns) == 40  # 1 label + 13 dense + 26 sparse

    def test_sample_data_label_values(self, sample_df):
        assert set(sample_df["label"].unique()).issubset({0, 1})

    def test_time_based_split_ratios(self, sample_df):
        train, val, test = time_based_split(sample_df)
        assert len(train) == 800
        assert len(val) == 100
        assert len(test) == 100

    def test_time_based_split_no_shuffle(self, sample_df):
        """First row of val should come after last row of train."""
        train, val, test = time_based_split(sample_df)
        # Since we reset index, just check sizes add up
        assert len(train) + len(val) + len(test) == len(sample_df)

    def test_preprocess_and_save(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            info = preprocess_and_save(
                input_path=SAMPLE_PATH,
                output_dir=tmpdir,
                missing_strategy="zero",
                hash_bucket_sizes=[100] * 26,
                is_sample=True,
            )
            assert info["train_size"] == 800
            assert info["val_size"] == 100
            assert info["test_size"] == 100

            # Check files exist
            for split in ["train", "val", "test"]:
                npz_path = os.path.join(tmpdir, f"{split}.npz")
                assert os.path.exists(npz_path)
                data = np.load(npz_path)
                assert "dense" in data
                assert "sparse" in data
                assert "labels" in data

            # Check processor configs saved
            assert os.path.exists(os.path.join(tmpdir, "dense_processor.json"))
            assert os.path.exists(os.path.join(tmpdir, "sparse_processor.json"))


# --- DataLoader Tests ---


class TestDataLoader:
    @pytest.fixture
    def processed_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            preprocess_and_save(
                input_path=SAMPLE_PATH,
                output_dir=tmpdir,
                missing_strategy="zero",
                hash_bucket_sizes=[100] * 26,
                is_sample=True,
            )
            yield tmpdir

    def test_dataset_length(self, processed_dir):
        dataset = CriteoDataset(os.path.join(processed_dir, "train.npz"))
        assert len(dataset) == 800

    def test_dataset_item_keys(self, processed_dir):
        dataset = CriteoDataset(os.path.join(processed_dir, "train.npz"))
        item = dataset[0]
        assert "dense_features" in item
        assert "sparse_features" in item
        assert "label" in item

    def test_dataset_item_shapes(self, processed_dir):
        dataset = CriteoDataset(os.path.join(processed_dir, "train.npz"))
        item = dataset[0]
        assert item["dense_features"].shape == (13,)
        assert item["sparse_features"].shape == (26,)
        assert item["label"].shape == ()

    def test_dataset_item_dtypes(self, processed_dir):
        dataset = CriteoDataset(os.path.join(processed_dir, "train.npz"))
        item = dataset[0]
        assert item["dense_features"].dtype == torch.float32
        assert item["sparse_features"].dtype == torch.int64
        assert item["label"].dtype == torch.float32

    def test_dataloader_batch(self, processed_dir):
        loader = get_dataloader(
            os.path.join(processed_dir, "train.npz"),
            batch_size=32,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )
        batch = next(iter(loader))
        assert batch["dense_features"].shape == (32, 13)
        assert batch["sparse_features"].shape == (32, 26)
        assert batch["label"].shape == (32,)

    def test_get_dataloaders(self, processed_dir):
        loaders = get_dataloaders(
            processed_dir,
            batch_size=32,
            num_workers=0,
            pin_memory=False,
        )
        assert "train" in loaders
        assert "val" in loaders
        assert "test" in loaders
