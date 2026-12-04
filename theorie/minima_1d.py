"""Figures pédagogiques de l'issue #1 : minima plats et pointus en 1D."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "figures",
        help="Dossier des figures PNG et PDF.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    theta = np.linspace(-1, 1, 501)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for a, color, label in [
        (0.1, "#0072B2", "Plat : a = 0,1"),
        (10.0, "#D55E00", "Pointu : a = 10"),
    ]:
        axes[0].plot(theta, a * theta**2, color=color, label=label, linewidth=2)
        axes[1].plot(theta, 2 * a * theta, color=color, linewidth=2)
        axes[2].plot(theta, np.full_like(theta, 2 * a), color=color, linewidth=2)
        axes[0].scatter([0], [0], color=color, s=25)

    titles = ["Perte : L(θ) = aθ²", "Pente : L′(θ) = 2aθ", "Courbure : L″(θ) = 2a"]
    for ax, title, ylabel in zip(axes, titles, ["L(θ)", "L′(θ)", "L″(θ)"]):
        ax.set(title=title, xlabel="Paramètre θ", ylabel=ylabel, xlim=(-1, 1))
        ax.axvline(0, color="grey", linewidth=0.7, linestyle=":")
        ax.axhline(0, color="grey", linewidth=0.7, linestyle=":")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper center")
    axes[0].set_ylim(-0.4, 10.5)
    axes[2].set_ylim(-0.8, 21)
    fig.suptitle("Même minimum et même pente nulle, mais courbures différentes", fontsize=13)
    for extension in ("png", "pdf"):
        path = args.output / f"minima_1d.{extension}"
        fig.savefig(path, dpi=180)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
