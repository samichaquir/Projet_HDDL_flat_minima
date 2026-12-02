"""Génère la figure en grille illustrant les trois shifts sur la validation.

Commande depuis la racine du dépôt :
    python -m donnees.figure_shifts
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from donnees.chargement import load_splits
from donnees.shifts import DEFAULT_CONFIG_PATH, apply_shift

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "figures"

# Deux chiffres distincts issus de la validation, côte à côte dans chaque cellule.
CLASSES_AFFICHEES = (3, 8)
SEED_FIGURE = 0

LABELS_SHIFTS = {
    "bruit": ("Bruit", "σ"),
    "translation": ("Translation", "d"),
    "contraste": ("Contraste", "c"),
}


def _select_validation_examples(x_val, y_val, classes):
    """Sélectionne le premier exemple de validation pour chacune des classes demandées."""
    indices = [int((y_val == c).nonzero(as_tuple=True)[0][0].item()) for c in classes]
    return x_val[indices]


def _compose_pair(x_pair):
    """Assemble deux images 28x28 côte à côte avec un séparateur fin d'un pixel."""
    img1 = x_pair[0].reshape(28, 28).numpy()
    img2 = x_pair[1].reshape(28, 28).numpy()
    sep = np.full((28, 1), np.nan, dtype=np.float32)
    return np.concatenate([img1, sep, img2], axis=1)


def generate_figure(config_path=DEFAULT_CONFIG_PATH):
    """Construit et enregistre figures/shifts_grille.pdf et figures/shifts_grille.png."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        config = json.load(f)

    # Uniquement la validation : jamais le jeu de test.
    x_val, y_val = load_splits()["val"]
    x_pair = _select_validation_examples(x_val, y_val, CLASSES_AFFICHEES)

    cmap = plt.get_cmap("gray_r").copy()
    cmap.set_bad(color="white")

    fig, axes = plt.subplots(3, 4, figsize=(5.8, 3.8), constrained_layout=True)
    fig.suptitle("MNIST — shifts calibrés sur la validation", fontsize=10)

    for row_idx, kind in enumerate(("bruit", "translation", "contraste")):
        nom_shift, symbole = LABELS_SHIFTS[kind]
        sevs = config["shifts"][kind]["severites"]

        for col_idx, severity in enumerate((0, 1, 2, 3)):
            ax = axes[row_idx, col_idx]
            x_s = apply_shift(x_pair, kind, severity, seed=SEED_FIGURE, config_path=config_path)
            ax.imshow(_compose_pair(x_s), cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
                spine.set_color("#888888")

            if col_idx == 0:
                ax.set_ylabel(nom_shift, fontsize=9, fontweight="bold")
                if row_idx == 0:
                    ax.set_title("Original\n(0 pt)", fontsize=8)
            else:
                info = sevs[str(severity)]
                val = info["valeur"]
                baisse = info["baisse_val_pts"]
                val_str = f"{val:.2f} px" if kind == "translation" else f"{val:.2f}"
                ax.set_title(f"{symbole}={val_str}\n(-{baisse:.1f} pts)", fontsize=8)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES_DIR / "shifts_grille.pdf"
    png_path = FIGURES_DIR / "shifts_grille.png"
    fig.savefig(pdf_path, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Figures enregistrées : {pdf_path.relative_to(ROOT)} et {png_path.relative_to(ROOT)}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    generate_figure()
