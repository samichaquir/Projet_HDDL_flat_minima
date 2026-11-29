"""Transformations d'images (covariate shifts) pour l'expérience E2."""

import json
from pathlib import Path

import torch

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "shifts.json"
KINDS = ("bruit", "translation", "contraste")


def _load_param(kind, severity, config_path):
    """Lit la valeur du paramètre de shift dans le fichier JSON de configuration."""
    path = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    return config["shifts"][kind]["severites"][str(severity)]["valeur"]


def apply_shift_param(x, kind, param, seed):
    """Applique un shift avec un paramètre numérique explicite (utilisé par la calibration)."""
    if kind not in KINDS:
        raise ValueError(f"Shift inconnu : {kind!r} (attendu parmi {KINDS})")

    # Copie en float32 pour garantir l'absence de modification sur place.
    images = x.to(dtype=torch.float32).clone().reshape(-1, 8, 8)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if kind == "bruit":
        noise = torch.randn(images.shape, dtype=torch.float32, generator=gen)
        shifted = (images + float(param) * noise).clamp(0.0, 1.0)
    elif kind == "translation":
        d = float(param)
        if d == 0.0:
            shifted = images
        else:
            # Décalage d'1 pixel (zero-padding) dans une direction tirée par image :
            # 0=haut, 1=bas, 2=gauche, 3=droite, puis interpolation linéaire (1 - d)*x + d*T1(x).
            t1 = torch.zeros_like(images)
            dirs = torch.randint(0, 4, (len(images),), generator=gen)
            t1[dirs == 0, :-1, :] = images[dirs == 0, 1:, :]
            t1[dirs == 1, 1:, :] = images[dirs == 1, :-1, :]
            t1[dirs == 2, :, :-1] = images[dirs == 2, :, 1:]
            t1[dirs == 3, :, 1:] = images[dirs == 3, :, :-1]
            shifted = ((1.0 - d) * images + d * t1).clamp(0.0, 1.0)
    else:  # contraste
        mean = images.mean(dim=(1, 2), keepdim=True)
        shifted = (mean + float(param) * (images - mean)).clamp(0.0, 1.0)

    return shifted.reshape(x.shape)


def apply_shift(x, kind, severity, seed, config_path=None):
    """Applique un shift calibré (severity dans {0, 1, 2, 3}) sans modifier x ni le RNG global.

    Les paramètres numériques sont lus dans configs/shifts.json (ou config_path).
    severity=0 renvoie une copie inchangée de x.
    """
    if kind not in KINDS:
        raise ValueError(f"Shift inconnu : {kind!r} (attendu parmi {KINDS})")
    if severity not in (0, 1, 2, 3):
        raise ValueError(f"Sévérité invalide : {severity!r} (attendu dans {{0, 1, 2, 3}})")
    if severity == 0:
        return x.to(dtype=torch.float32).clone()

    param = _load_param(kind, severity, config_path)
    return apply_shift_param(x, kind, param, seed)
