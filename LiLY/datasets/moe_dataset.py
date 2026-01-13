"""
MoE-CRL Dataset Classes

PyTorch Dataset classes for MoE-CRL data with mechanism weight ground truth.

Causal order: weights -> z -> x
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, List, Tuple


class MoEDomainDataset(Dataset):
    """
    PyTorch Dataset for single-domain data (used for training individual experts)

    Each expert is trained on data from ONE specific domain.
    Data is generated separately per domain with domain_id labels.
    """

    def __init__(
        self,
        directory: str,
        dataset_name: str = "moe_data",
        split: str = "train",
        domain_id: int = 0
    ):
        """
        Args:
            directory: Root data directory
            dataset_name: Name of the dataset folder
            split: Data split ("train", "val", "test")
            domain_id: Which domain's data to load
        """
        super().__init__()
        self.domain_id = domain_id

        # Try domain-specific file first, then filter from combined file
        domain_path = os.path.join(directory, dataset_name, f"{split}_domain{domain_id}.npz")
        combined_path = os.path.join(directory, dataset_name, f"{split}.npz")

        if os.path.exists(domain_path):
            # Load domain-specific file directly
            self.npz = np.load(domain_path)
            self.x = self.npz["x"]
            self.z = self.npz["z"]
            self.indices = list(range(len(self.x)))
        elif os.path.exists(combined_path):
            # Load combined file and filter by domain
            self.npz = np.load(combined_path)
            self.x = self.npz["x"]
            self.z = self.npz["z"]

            if "domain_id" in self.npz:
                # Filter by domain_id
                domain_ids = self.npz["domain_id"]
                self.indices = np.where(domain_ids == domain_id)[0].tolist()
            elif "weights" in self.npz:
                # Infer domain from dominant weight
                weights = self.npz["weights"]
                # Use average weight across time to determine domain
                avg_weights = weights.mean(axis=1)  # [N, K]
                dominant_domain = avg_weights.argmax(axis=1)  # [N]
                self.indices = np.where(dominant_domain == domain_id)[0].tolist()
            else:
                # No domain info, use all data (fallback)
                self.indices = list(range(len(self.x)))
        else:
            raise FileNotFoundError(f"Data not found at {domain_path} or {combined_path}")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        real_idx = self.indices[idx]
        x = torch.from_numpy(self.x[real_idx].astype('float32'))
        z = torch.from_numpy(self.z[real_idx].astype('float32'))

        return {
            "x": x,          # [T, x_dim]
            "z": z,          # [T, z_dim]
            "domain_id": self.domain_id
        }


class MoEDataset(Dataset):
    """
    PyTorch Dataset for MoE-CRL data

    Data structure:
        - x: [T, x_dim] observations
        - z: [T, z_dim] latent states (ground truth)
        - weights: [T, K] mechanism weights (ground truth)
    """

    def __init__(
        self,
        directory: str,
        dataset_name: str = "moe_data",
        split: str = "train"
    ):
        """
        Args:
            directory: Root data directory
            dataset_name: Name of the dataset folder
            split: Data split ("train", "val", "test")
        """
        super().__init__()
        self.path = os.path.join(directory, dataset_name, f"{split}.npz")
        self.npz = np.load(self.path)
        self.data = {}

        # Load all keys
        for key in ["x", "z", "weights"]:
            if key in self.npz:
                self.data[key] = self.npz[key]

    def __len__(self) -> int:
        return len(self.data["x"])

    def __getitem__(self, idx: int) -> dict:
        x = torch.from_numpy(self.data["x"][idx].astype('float32'))
        z = torch.from_numpy(self.data["z"][idx].astype('float32'))
        weights = torch.from_numpy(self.data["weights"][idx].astype('float32'))

        return {
            "x": x,          # [T, x_dim]
            "z": z,          # [T, z_dim]
            "weights": weights  # [T, K]
        }


class MoESequenceDataset(Dataset):
    """
    MoE Dataset that returns subsequences for training

    Useful for models that process fixed-length windows.
    """

    def __init__(
        self,
        directory: str,
        dataset_name: str = "moe_data",
        split: str = "train",
        window_size: int = 50,
        stride: int = 1
    ):
        """
        Args:
            directory: Root data directory
            dataset_name: Name of the dataset folder
            split: Data split
            window_size: Length of subsequences to return
            stride: Stride for sliding window
        """
        super().__init__()
        self.path = os.path.join(directory, dataset_name, f"{split}.npz")
        self.npz = np.load(self.path)
        self.window_size = window_size
        self.stride = stride

        # Load data
        self.x = self.npz["x"]  # [N, T, x_dim]
        self.z = self.npz["z"]  # [N, T, z_dim]
        self.weights = self.npz["weights"]  # [N, T, K]

        # Precompute valid indices
        self.indices = self._compute_indices()

    def _compute_indices(self) -> List[Tuple[int, int]]:
        """Compute (sequence_idx, start_idx) pairs for all valid windows"""
        indices = []
        N, T = self.x.shape[:2]

        for seq_idx in range(N):
            for start in range(0, T - self.window_size + 1, self.stride):
                indices.append((seq_idx, start))

        return indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        seq_idx, start = self.indices[idx]
        end = start + self.window_size

        x = torch.from_numpy(self.x[seq_idx, start:end].astype('float32'))
        z = torch.from_numpy(self.z[seq_idx, start:end].astype('float32'))
        weights = torch.from_numpy(self.weights[seq_idx, start:end].astype('float32'))

        return {
            "x": x,          # [window_size, x_dim]
            "z": z,          # [window_size, z_dim]
            "weights": weights,  # [window_size, K]
            "seq_idx": seq_idx,
            "start_idx": start
        }


class MoEPairDataset(Dataset):
    """
    MoE Dataset that returns pairs of consecutive windows

    Useful for contrastive learning approaches.
    """

    def __init__(
        self,
        directory: str,
        dataset_name: str = "moe_data",
        split: str = "train",
        lag: int = 1
    ):
        """
        Args:
            directory: Root data directory
            dataset_name: Name of the dataset folder
            split: Data split
            lag: Number of time steps as lag
        """
        super().__init__()
        self.path = os.path.join(directory, dataset_name, f"{split}.npz")
        self.npz = np.load(self.path)
        self.lag = lag

        self.x = self.npz["x"]
        self.z = self.npz["z"]
        self.weights = self.npz["weights"]

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> dict:
        x = torch.from_numpy(self.x[idx].astype('float32'))
        z = torch.from_numpy(self.z[idx].astype('float32'))
        weights = torch.from_numpy(self.weights[idx].astype('float32'))

        # Split into history and current
        # x: [T, x_dim] -> x_history: [T-lag, lag, x_dim], x_current: [T-lag, x_dim]
        T = x.shape[0]
        L = self.lag

        # Use unfold to create sliding windows
        x_unfolded = x.unfold(0, L + 1, 1)  # [T-L, x_dim, L+1]
        x_unfolded = x_unfolded.permute(0, 2, 1)  # [T-L, L+1, x_dim]
        x_current = x_unfolded[:, -1, :]  # [T-L, x_dim]
        x_history = x_unfolded[:, :-1, :]  # [T-L, L, x_dim]

        z_unfolded = z.unfold(0, L + 1, 1).permute(0, 2, 1)
        z_current = z_unfolded[:, -1, :]
        z_history = z_unfolded[:, :-1, :]

        # Weights at current time step
        weights_current = weights[L:]  # [T-L, K]

        return {
            "x": x,
            "z": z,
            "weights": weights,
            "x_current": x_current,
            "x_history": x_history,
            "z_current": z_current,
            "z_history": z_history,
            "weights_current": weights_current
        }


class MoEContrastiveDataset(Dataset):
    """
    MoE Dataset for contrastive learning with positive/negative pairs

    Positive pairs: (x_t, x_history) from same sequence
    Negative pairs: (x_t, x_history) from different sequences
    """

    def __init__(
        self,
        directory: str,
        dataset_name: str = "moe_data",
        split: str = "train",
        lag: int = 2
    ):
        super().__init__()
        self.path = os.path.join(directory, dataset_name, f"{split}.npz")
        self.npz = np.load(self.path)
        self.lag = lag

        self.x = self.npz["x"]
        self.z = self.npz["z"]
        self.weights = self.npz["weights"]

        self.n_sequences = len(self.x)

    def __len__(self) -> int:
        return self.n_sequences

    def __getitem__(self, idx: int) -> dict:
        x = self.x[idx]
        z = self.z[idx]
        weights = self.weights[idx]

        T = x.shape[0]
        L = self.lag

        # Create pairs from current sequence
        x_pairs = self._create_pairs(x, L)
        z_pairs = self._create_pairs(z, L)

        # Get random negative sample from different sequence
        neg_idx = np.random.randint(0, self.n_sequences)
        while neg_idx == idx:
            neg_idx = np.random.randint(0, self.n_sequences)

        x_neg = self.x[neg_idx]
        x_neg_pairs = self._create_pairs(x_neg, L)

        return {
            "x": torch.from_numpy(x.astype('float32')),
            "z": torch.from_numpy(z.astype('float32')),
            "weights": torch.from_numpy(weights.astype('float32')),
            "pos_current": torch.from_numpy(x_pairs["current"].astype('float32')),
            "pos_history": torch.from_numpy(x_pairs["history"].astype('float32')),
            "neg_history": torch.from_numpy(x_neg_pairs["history"].astype('float32'))
        }

    def _create_pairs(self, x: np.ndarray, L: int) -> dict:
        """Create current/history pairs from sequence"""
        T = x.shape[0]

        # [T-L, L+1, dim]
        pairs = np.lib.stride_tricks.sliding_window_view(x, (L + 1, x.shape[-1]))
        pairs = pairs.squeeze(1)  # [T-L, L+1, dim]

        return {
            "current": pairs[:, -1, :],   # [T-L, dim]
            "history": pairs[:, :-1, :]   # [T-L, L, dim]
        }


def create_moe_dataloaders(
    directory: str,
    dataset_name: str = "moe_data",
    batch_size: int = 32,
    num_workers: int = 4,
    dataset_class: type = MoEDataset,
    **dataset_kwargs
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train/val/test dataloaders

    Args:
        directory: Root data directory
        dataset_name: Dataset folder name
        batch_size: Batch size
        num_workers: Number of data loading workers
        dataset_class: Dataset class to use
        **dataset_kwargs: Additional arguments for dataset class

    Returns:
        train_loader, val_loader, test_loader
    """
    from torch.utils.data import DataLoader

    train_dataset = dataset_class(
        directory, dataset_name, split="train", **dataset_kwargs
    )
    val_dataset = dataset_class(
        directory, dataset_name, split="val", **dataset_kwargs
    )
    test_dataset = dataset_class(
        directory, dataset_name, split="test", **dataset_kwargs
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
