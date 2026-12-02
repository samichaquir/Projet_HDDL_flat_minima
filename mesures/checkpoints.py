"""Lecture des poids de la campagne Sami pour les évaluations communes E1/E2."""

from pathlib import Path

import torch
from torch import nn


def load_mlp(checkpoint):
    """Retourne le MLP 64-ReLU-64-10 sur CPU, en mode évaluation (float32).

    checkpoint : chemin du state_dict sauvegardé par campagne_sami.
    La construction ne change pas le générateur aléatoire global.
    """
    with torch.random.fork_rng(devices=[]):
        model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)).float()
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
