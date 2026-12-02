"""Lecture des poids de la campagne Sami pour les évaluations communes E1/E2."""

from pathlib import Path

import torch
from modeles.mlp import build_mlp


def load_mlp(checkpoint):
    """Retourne le MLP MNIST 784-ReLU-64-10 sur CPU, en mode évaluation (float32).

    checkpoint : chemin du state_dict sauvegardé par campagne_sami.
    La construction ne change pas le générateur aléatoire global.
    """
    with torch.random.fork_rng(devices=[]):
        model = build_mlp().float()
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if state["0.weight"].shape[1] != 784:
        raise ValueError("Checkpoint incompatible : les anciens poids Digits doivent être réentraînés sur MNIST")
    model.load_state_dict(state, strict=True)
    return model.eval()
