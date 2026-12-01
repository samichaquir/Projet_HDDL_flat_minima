"""Coupe 1D de la loss d'un modèle entraîné, sans modifier ce modèle."""

import copy
import numpy as np
import torch
from torch import nn


@torch.no_grad()
def loss_slice(model, data, alphas=None, seed=0):
    """Retourne alpha et loss le long de w + alpha * abs(w) * z.

    Une direction gaussienne fixe est utilisée sur toute la coupe.
    Le calcul se fait sur une copie : paramètres, buffers et modes sont préservés.
    """
    if alphas is None:
        alphas = np.linspace(-0.2, 0.2, 81)
    if not np.isfinite(alphas).all():
        raise ValueError("Les abscisses doivent être finies")
    probe = copy.deepcopy(model).eval()
    parameters = list(probe.parameters())
    original = [p.clone() for p in parameters]
    generator = torch.Generator().manual_seed(seed)
    directions = [p.abs() * torch.randn(p.shape, dtype=p.dtype, generator=generator).to(p.device)
                  for p in original]
    x, y = data
    rows = []
    for alpha in alphas:
        for p, w, direction in zip(parameters, original, directions):
            p.copy_(w + float(alpha) * direction)
        loss = nn.functional.cross_entropy(probe(x), y).item()
        if not np.isfinite(loss):
            raise ValueError("Loss non finie sur la coupe")
        rows.append(dict(alpha=float(alpha), loss=loss))
    return rows
