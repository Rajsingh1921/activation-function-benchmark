"""Fashion-MNIST loading as in-memory tensors.

The whole dataset (~200 MB as float32) is held in memory and batched by
indexing, which is several times faster than a DataLoader for a small MLP.
"""
from __future__ import annotations

from typing import Iterator, NamedTuple

import torch
from torchvision import datasets


class Split(NamedTuple):
    x: torch.Tensor  # (N, 784) float32, standardized
    y: torch.Tensor  # (N,) int64


class FashionMNIST(NamedTuple):
    train: Split
    val: Split
    test: Split


def load_fashion_mnist(root: str = "data", val_size: int = 5000,
                       split_seed: int = 1234, device: str = "cpu") -> FashionMNIST:
    """60k official train images -> (60k - val_size) train + val_size validation.

    The train/val split uses a fixed seed so it is the same for every run;
    the per-run seed only controls weight init and batch order.
    """
    train_raw = datasets.FashionMNIST(root, train=True, download=True)
    test_raw = datasets.FashionMNIST(root, train=False, download=True)

    x = train_raw.data.float().div_(255.0).view(-1, 28 * 28)
    y = train_raw.targets.long()
    x_test = test_raw.data.float().div_(255.0).view(-1, 28 * 28)
    y_test = test_raw.targets.long()

    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(split_seed))
    val_idx, train_idx = perm[:val_size], perm[val_size:]

    # Standardize with statistics from the training portion only.
    mean, std = x[train_idx].mean(), x[train_idx].std()

    def make(xs: torch.Tensor, ys: torch.Tensor) -> Split:
        return Split(((xs - mean) / std).to(device), ys.to(device))

    return FashionMNIST(
        train=make(x[train_idx], y[train_idx]),
        val=make(x[val_idx], y[val_idx]),
        test=make(x_test, y_test),
    )


def iterate_minibatches(split: Split, batch_size: int,
                        generator: torch.Generator) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """One shuffled pass over `split`. `generator` makes the order reproducible."""
    perm = torch.randperm(len(split.y), generator=generator).to(split.x.device)
    for i in range(0, len(perm), batch_size):
        idx = perm[i:i + batch_size]
        yield split.x[idx], split.y[idx]
