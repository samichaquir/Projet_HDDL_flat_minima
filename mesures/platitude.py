"""Mesures de l'issue #19, sur la cross-entropy moyenne du train."""

import math

import torch
from torch import nn


@torch.no_grad()
def sharpness(model, data, r=0.05, K=20, seed=0, mode="element"):
    """Moyenne des hausses symétrisées, sans modifier le modèle ni le RNG global.

    data est (x, y). Mode element : delta = r * abs(w) * N(0, I).
    Mode tenseur : norme(delta) = r * norme(w), comme le prototype.
    Les poids nuls ne bougent pas en mode element. Aucun écrêtage du résultat.
    Les mêmes seed, ordre et formes des paramètres donnent les mêmes bruits.
    """
    if mode not in {"element", "tenseur"}:
        raise ValueError("mode doit être 'element' ou 'tenseur'")
    if not math.isfinite(r) or r < 0:
        raise ValueError("r doit être fini et positif ou nul")
    if isinstance(K, bool) or not isinstance(K, int) or K < 1:
        raise ValueError("K doit être un entier strictement positif")
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("Le modèle doit avoir des paramètres")
    x, y = data
    if len(x) == 0 or len(x) != len(y):
        raise ValueError("Données vides ou tailles incompatibles")
    original = [p.detach().clone() for p in parameters]
    buffers = [(b, b.clone()) for b in model.buffers()]
    training = [(m, m.training) for m in model.modules()]
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def loss():
        value = nn.functional.cross_entropy(model(x), y).item()
        if not math.isfinite(value):
            raise ValueError("Loss non finie pendant la mesure")
        return value

    try:
        model.eval()
        baseline = loss()
        deltas = []
        for _ in range(K):
            directions = []
            for p in original:
                z = torch.randn(p.shape, dtype=p.dtype, generator=generator).to(p.device)
                if mode == "element":
                    direction = p.abs() * z
                else:
                    direction = z * (p.norm() / z.norm().clamp_min(torch.finfo(p.dtype).tiny))
                directions.append(r * direction)
            values = []
            for sign in (-1, 1):
                for p, initial, direction in zip(parameters, original, directions):
                    p.copy_(initial + sign * direction)
                values.append(loss())
            deltas.append(0.5 * (values[0] + values[1]) - baseline)
        return math.fsum(deltas) / K
    finally:
        for p, initial in zip(parameters, original):
            p.copy_(initial)
        for buffer, initial in buffers:
            buffer.copy_(initial)
        for module, state in training:
            module.training = state
