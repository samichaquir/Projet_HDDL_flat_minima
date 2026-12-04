"""Fonctions des exemples 1D, dans le même esprit que utils_courbure_2d.py."""

import numpy as np
import matplotlib.pyplot as plt


def loss(theta, a=0.1):
    """Calcule L(theta) = a * theta² pour un nombre ou un tableau."""
    return a * np.asarray(theta)**2


def gradient(theta, a=0.1):
    """Calcule la pente L'(theta) = 2 * a * theta."""
    return 2 * a * np.asarray(theta)


def curvature(theta, a=0.1):
    """Calcule la courbure L''(theta) = 2 * a."""
    return np.full_like(np.asarray(theta, dtype=float), 2 * a)


def plot_comparison(function, title, ylabel):
    """Compare les deux quadratiques sur les mêmes axes et retourne la figure."""
    theta = np.linspace(-1, 1, 501)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for a, label in ((0.1, "Plat : a = 0,1"), (10, "Pointu : a = 10")):
        ax.plot(theta, function(theta, a), label=label)
    ax.set(title=title, xlabel="Paramètre θ", ylabel=ylabel)
    ax.axvline(0, color="grey", linestyle=":")
    ax.grid(alpha=0.2)
    ax.legend()
    return fig
