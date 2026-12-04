"""Génération des figures E2 (MNIST) : e2_tau et e2_scatter en PNG et PDF reproductibles."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from donnees.analyse_e2 import aggregate_by_model, load_e2_joined


SHIFT_LABELS = {
    "bruit": "Bruit",
    "translation": "Trans.",
    "contraste": "Contr.",
}
LR_COLORS = {
    0.02: "#1b4f72",
    0.05: "#2874a6",
    0.1: "#d68910",
    0.2: "#c0392b",
}
BATCH_MARKERS = {
    16: "o",
    64: "s",
    256: "^",
}


def _save_both(fig, output_dir, stem):
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path, metadata={"CreationDate": None})
    return png_path, pdf_path


def plot_e2_tau(stats, output_dir):
    """Figure e2_tau : tau(sharpness, baisse) et tau(sharpness, acc. sous shift) sur les 9 conditions."""
    conditions = stats["conditions"]
    labels = [f"{SHIFT_LABELS[c['kind']]}\nS{c['severity']}" for c in conditions]
    x = np.arange(len(conditions), dtype=float)

    drop_vals, drop_lo, drop_hi = [], [], []
    shift_vals, shift_lo, shift_hi = [], [], []
    for cond in conditions:
        g_drop = next(a for a in cond["accuracy_drop"]["associations"] if a["group"] == "global")
        g_shift = next(a for a in cond["shifted_accuracy"]["associations"] if a["group"] == "global")
        drop_vals.append(g_drop["tau"])
        drop_lo.append(g_drop["tau"] - g_drop["ci95"][0])
        drop_hi.append(g_drop["ci95"][1] - g_drop["tau"])
        shift_vals.append(g_shift["tau"])
        shift_lo.append(g_shift["tau"] - g_shift["ci95"][0])
        shift_hi.append(g_shift["ci95"][1] - g_shift["tau"])

    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
    for sep in (2.5, 5.5):
        ax.axvline(sep, color="#dddddd", linestyle=":", linewidth=1.0, zorder=1)

    offset = 0.14
    ax.errorbar(
        x - offset,
        drop_vals,
        yerr=[drop_lo, drop_hi],
        fmt="o",
        color="#1f5a8a",
        ecolor="#1f5a8a",
        elinewidth=1.3,
        capsize=3,
        markersize=5.5,
        label=r"$\tau(S_r,\ \mathrm{baisse\ d'acc.})$",
        zorder=3,
    )
    ax.errorbar(
        x + offset,
        shift_vals,
        yerr=[shift_lo, shift_hi],
        fmt="s",
        color="#c0392b",
        ecolor="#c0392b",
        elinewidth=1.3,
        capsize=3,
        markersize=5.0,
        alpha=0.9,
        label=r"$\tau(S_r,\ \mathrm{acc.\ sous\ shift})$",
        zorder=3,
    )

    p_drop = stats["primary"]["accuracy_drop"]
    g_tau = p_drop["global_tau"]["tau"]
    g_ci = p_drop["global_tau"]["ci95"]
    s_tau = p_drop["stratified"]["stratified_tau"]
    s_ci = p_drop["stratified"]["stratified_ci95"]

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(-1.0, 1.0)
    ax.set_ylabel("Kendall $\\tau_b$ (IC 95 % bootstrap)", fontsize=9)
    ax.set_title(
        "E2 — Association sharpness / robustesse par condition (60 MLP, MNIST)\n"
        f"Moyenne 9 cond. : global {g_tau:+.3f} [{g_ci[0]:+.3f} ; {g_ci[1]:+.3f}] · "
        f"stratifié {s_tau:+.3f} [{s_ci[0]:+.3f} ; {s_ci[1]:+.3f}]",
        fontsize=8.5,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="center right", fontsize=8, frameon=True, framealpha=0.92)

    paths = _save_both(fig, output_dir, "e2_tau")
    plt.close(fig)
    return paths


def plot_e2_scatter(models, stats, output_dir):
    """Figure e2_scatter : sharpness contre baisse moyenne en points, couleur=lr, marqueur=batch."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")

    lrs = sorted({m["lr"] for m in models})
    batches = sorted({m["batch_size"] for m in models})

    for lr in lrs:
        for batch in batches:
            group = [m for m in models if m["lr"] == lr and m["batch_size"] == batch]
            if not group:
                continue
            ax.scatter(
                [1e3 * m["sharpness"] for m in group],
                [100.0 * m["accuracy_drop"] for m in group],
                color=LR_COLORS.get(lr, "#333333"),
                marker=BATCH_MARKERS.get(batch, "o"),
                s=44,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )

    p_drop = stats["primary"]["accuracy_drop"]
    g_tau = p_drop["global_tau"]["tau"]
    g_ci = p_drop["global_tau"]["ci95"]
    s_tau = p_drop["stratified"]["stratified_tau"]
    s_ci = p_drop["stratified"]["stratified_ci95"]
    gap_pts = 100.0 * p_drop["effect_size"]["tertile_gap"]

    ax.set_xlabel(r"Sharpness élémentaire $S_r$ ($\times 10^{-3}$)", fontsize=9)
    ax.set_ylabel("Baisse moyenne sur les 9 conditions (pts)", fontsize=9)
    ax.set_title(
        f"E2 — Baisse moyenne vs sharpness : global $\\tau = {g_tau:+.3f}$ "
        f"[{g_ci[0]:+.3f} ; {g_ci[1]:+.3f}]\n"
        f"Stratifié à $(\\eta, B)$ fixés : $\\tau_{{\\mathrm{{strat}}}} = {s_tau:+.3f}$ "
        f"[{s_ci[0]:+.3f} ; {s_ci[1]:+.3f}] · écart tertiles {gap_pts:+.2f} pts",
        fontsize=8.5,
    )
    ax.grid(alpha=0.25)

    lr_handles = [
        Line2D([0], [0], marker="o", linestyle="None", color=LR_COLORS[lr],
               markersize=6, label=f"$\\eta = {lr:g}$")
        for lr in lrs
    ]
    batch_handles = [
        Line2D([0], [0], marker=BATCH_MARKERS[b], linestyle="None", color="#444444",
               markersize=6, label=f"$B = {b}$")
        for b in batches
    ]
    leg_lr = ax.legend(handles=lr_handles, title="Learning rate", loc="upper left",
                       fontsize=8, title_fontsize=8, frameon=True, framealpha=0.92)
    ax.add_artist(leg_lr)
    ax.legend(handles=batch_handles, title="Batch size", loc="lower right",
              fontsize=8, title_fontsize=8, frameon=True, framealpha=0.92)

    paths = _save_both(fig, output_dir, "e2_scatter")
    plt.close(fig)
    return paths


def plot_e2_scatter_es(models, output_dir):
    """Variante compacte pour l'executive summary (3,4 x 2,5 po, polices >= 7 pt à taille réelle)."""
    fig, ax = plt.subplots(figsize=(3.4, 2.5), layout="constrained")

    lrs = sorted({m["lr"] for m in models})
    batches = sorted({m["batch_size"] for m in models})

    for lr in lrs:
        for batch in batches:
            group = [m for m in models if m["lr"] == lr and m["batch_size"] == batch]
            if not group:
                continue
            ax.scatter(
                [1e3 * m["sharpness"] for m in group],
                [100.0 * m["accuracy_drop"] for m in group],
                color=LR_COLORS.get(lr, "#333333"),
                marker=BATCH_MARKERS.get(batch, "o"),
                s=22,
                alpha=0.90,
                edgecolors="white",
                linewidths=0.35,
                zorder=3,
            )

    ax.set_xlabel(r"$S_r$ ($\times 10^{-3}$)", fontsize=8)
    ax.set_ylabel("Baisse moyenne (pts)", fontsize=8)
    ax.tick_params(axis="both", labelsize=7.5)
    ax.grid(alpha=0.25, linewidth=0.5)

    lr_handles = [
        Line2D(
            [0], [0], color=LR_COLORS[lr], linewidth=2.6,
            label=rf"$\eta={str(f'{lr:g}').replace('.', '{,}')}$",
        )
        for lr in lrs
    ]
    batch_handles = [
        Line2D(
            [0], [0], marker=BATCH_MARKERS[b], linestyle="None", color="#444444",
            markersize=4.5, label=rf"$B={b}$",
        )
        for b in batches
    ]
    ax.legend(
        handles=lr_handles + batch_handles,
        loc="upper left",
        ncol=2,
        fontsize=7.2,
        frameon=True,
        framealpha=0.92,
        edgecolor="#cccccc",
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.8,
        labelspacing=0.25,
        borderpad=0.35,
    )

    paths = _save_both(fig, output_dir, "e2_scatter_es")
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=Path("resultats/mnist/e2/e2_runs.csv"))
    parser.add_argument("--e1", type=Path, default=Path("resultats/mnist/campagne_sami/e1_runs.csv"))
    parser.add_argument("--stats", type=Path, default=Path("resultats/mnist/e2/e2_statistics.json"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    models = aggregate_by_model([r for r in load_e2_joined(args.e2, args.e1) if r["converged"]])

    p_tau = plot_e2_tau(stats, args.output)
    p_scatter = plot_e2_scatter(models, stats, args.output)
    p_scatter_es = plot_e2_scatter_es(models, args.output)
    print(
        f"Figures générées : {p_tau[0]}, {p_tau[1]}, {p_scatter[0]}, {p_scatter[1]}, "
        f"{p_scatter_es[0]}, {p_scatter_es[1]}"
    )


if __name__ == "__main__":
    main()
