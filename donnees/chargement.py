"""MNIST : 50 000 images train, 10 000 validation, 10 000 test officiel."""

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torchvision.datasets import MNIST

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
INPUT_DIM = 28 * 28
DATASET = "mnist"


def load_splits(root=DATA_ROOT, download=True, validation_size=10000, split_seed=42):
    """Retourne train/val/test : x float32 (N, 784) / 255, y int64.

    Seul le train officiel est partagé (stratification, graine fixe).
    Le test officiel reste intact. Le téléchargement est mis en cache dans root.
    Les tenseurs retournés sont indépendants à chaque appel.
    """
    train = MNIST(root=root, train=True, download=download)
    test = MNIST(root=root, train=False, download=download)
    train_idx, val_idx = train_test_split(
        np.arange(len(train.targets)), test_size=validation_size,
        random_state=split_seed, stratify=train.targets.numpy(),
    )

    def tensors(images, labels):
        return images.reshape(-1, INPUT_DIM).float().div_(255), labels.long().clone()

    return {
        "train": tensors(train.data[train_idx], train.targets[train_idx]),
        "val": tensors(train.data[val_idx], train.targets[val_idx]),
        "test": tensors(test.data, test.targets),
    }
