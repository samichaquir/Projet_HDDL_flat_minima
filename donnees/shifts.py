"""Transformations d'images (covariate shifts) pour l'expérience E2."""

import json
import math
from pathlib import Path

import torch

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "shifts.json"
KINDS = ("bruit", "translation", "contraste")


def _load_param(kind, severity, config_path):
    """Lit la valeur du paramètre de shift dans le fichier JSON de configuration."""
    path = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if config.get("dataset") != "mnist" or config.get("status") != "calibrated":
        raise ValueError("Calibration MNIST requise : python -m donnees.calibration")
    return config["shifts"][kind]["severites"][str(severity)]["valeur"]


def apply_shift_param(x, kind, param, seed):
    """Applique un shift avec un paramètre numérique explicite (utilisé par la calibration)."""
    if kind not in KINDS:
        raise ValueError(f"Shift inconnu : {kind!r} (attendu parmi {KINDS})")

    # Copie en float32 pour garantir l'absence de modification sur place.
    if x.ndim != 2 or x.shape[1] != 784 or x.device.type != "cpu":
        raise ValueError("Les shifts attendent un tenseur CPU (N, 784) MNIST")
    param = float(param)
    if not math.isfinite(param) or param < 0 or (kind == "contraste" and param > 1):
        raise ValueError("Paramètre invalide : amplitude positive, contraste dans [0, 1]")
    images = x.to(dtype=torch.float32).clone().reshape(-1, 28, 28)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if kind == "bruit":
        noise = torch.randn(images.shape, dtype=torch.float32, generator=gen)
        shifted = (images + float(param) * noise).clamp(0.0, 1.0)
    elif kind == "translation":
        d = float(param)
        if d == 0.0:
            shifted = images
        else:
            # Interpolation entre deux translations entières, sans bouclage.
            # L'amplitude en pixels peut dépasser 1 sur MNIST.
            dirs = torch.randint(0, 4, (len(images),), generator=gen)

            def translate(pixels):
                if pixels == 0:
                    return images
                out = torch.zeros_like(images)
                if pixels >= 28:
                    return out
                out[dirs == 0, :-pixels, :] = images[dirs == 0, pixels:, :]
                out[dirs == 1, pixels:, :] = images[dirs == 1, :-pixels, :]
                out[dirs == 2, :, :-pixels] = images[dirs == 2, :, pixels:]
                out[dirs == 3, :, pixels:] = images[dirs == 3, :, :-pixels]
                return out

            whole = math.floor(d)
            fraction = d - whole
            shifted = (1 - fraction) * translate(whole) + fraction * translate(whole + 1)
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
