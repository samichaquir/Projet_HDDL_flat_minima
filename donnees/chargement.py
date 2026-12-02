"""Chargement commun du jeu de données digits (séparation 60 / 20 / 20)."""

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_splits():
    """Charge digits en trois ensembles stratifiés identiques à experiment.load_data.

    Retourne un dictionnaire {"train": (x, y), "val": (x, y), "test": (x, y)}
    avec x en float32 de forme (N, 64) dans [0, 1] et y en int64 de forme (N,).
    """
    digits = load_digits()
    # Les niveaux de gris de digits sont des entiers entre 0 et 16.
    x = digits.data.astype(np.float32) / 16.0
    y = digits.target

    # Séparation stratifiée reproductible : 20 % pour le test, puis 25 % du reste
    # (soit 20 % du total) pour la validation -> 60 % / 20 % / 20 %.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=0.25, random_state=42, stratify=y_train
    )

    return {
        "train": (torch.tensor(x_train), torch.tensor(y_train, dtype=torch.long)),
        "val": (torch.tensor(x_val), torch.tensor(y_val, dtype=torch.long)),
        "test": (torch.tensor(x_test), torch.tensor(y_test, dtype=torch.long)),
    }
