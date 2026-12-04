"""Évaluation par lots, y compris pour les mesures en float64."""

import math
import torch
from torch.nn.functional import cross_entropy


@torch.no_grad()
def evaluate(model, data, batch_size=1024):
    model.eval()
    x, y = data
    if len(x) == 0 or len(x) != len(y) or batch_size < 1:
        raise ValueError("Données vides, tailles incompatibles ou batch_size invalide")
    losses, correct = [], 0
    for start in range(0, len(x), batch_size):
        targets = y[start:start + batch_size]
        logits = model(x[start:start + batch_size])
        losses.append(cross_entropy(logits, targets, reduction="sum").item())
        correct += (logits.argmax(dim=1) == targets).sum().item()
    return math.fsum(losses) / len(x), correct / len(x)
