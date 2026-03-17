"""PyTorch DataLoader for preprocessed Criteo data."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class CriteoDataset(Dataset):
    """PyTorch Dataset for preprocessed Criteo data.

    Loads .npz files produced by the preprocessing pipeline.
    Returns dense features, sparse feature indices, and labels.
    """

    def __init__(self, data_path: str):
        """Load preprocessed data from an npz file.

        Args:
            data_path: path to a .npz file with 'dense', 'sparse', 'labels' arrays.
        """
        data = np.load(data_path)
        self.dense = data["dense"].astype(np.float32)
        self.sparse = data["sparse"].astype(np.int64)
        self.labels = data["labels"].astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "dense_features": torch.from_numpy(self.dense[idx]),
            "sparse_features": torch.from_numpy(self.sparse[idx]),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


def get_dataloader(
    data_path: str,
    batch_size: int = 2048,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a DataLoader for a preprocessed split.

    Args:
        data_path: path to the .npz file.
        batch_size: batch size.
        shuffle: whether to shuffle (True for train, False for val/test).
        num_workers: number of data loading workers.
        pin_memory: pin memory for GPU transfer.

    Returns:
        PyTorch DataLoader.
    """
    dataset = CriteoDataset(data_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def get_dataloaders(
    data_dir: str,
    batch_size: int = 2048,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> dict[str, DataLoader]:
    """Create DataLoaders for all splits (train, val, test).

    Args:
        data_dir: directory containing train.npz, val.npz, test.npz.
        batch_size: batch size.
        num_workers: number of data loading workers.
        pin_memory: pin memory for GPU transfer.

    Returns:
        Dict with keys 'train', 'val', 'test' mapping to DataLoaders.
    """
    data_dir = Path(data_dir)
    loaders = {}
    for split in ["train", "val", "test"]:
        path = data_dir / f"{split}.npz"
        if path.exists():
            loaders[split] = get_dataloader(
                str(path),
                batch_size=batch_size,
                shuffle=(split == "train"),
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
    return loaders
