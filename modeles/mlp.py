"""MLP MNIST commun aux expériences E1, E2 et E3."""

from torch import nn

INPUT_DIM = 784
HIDDEN_DIM = 64
ARCHITECTURE = "784-ReLU-64-10"


def build_mlp():
    return nn.Sequential(nn.Linear(INPUT_DIM, HIDDEN_DIM), nn.ReLU(), nn.Linear(HIDDEN_DIM, 10))
