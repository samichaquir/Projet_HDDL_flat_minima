"""Génère les figures E2 (panneau A seul et paradoxe de Simpson A + B) pour la soutenance.

Lit uniquement les données livrées dans le dépôt et exporte deux PDF vectoriels
dimensionnés pour une frame Beamer 4:3 (largeur utile ≈ 118 mm) avec polices >= 9 pt
à la taille finale :
  - slides/saad/figures/simpson_e2_A.pdf : panneau A seul (brut, sans tau stratifié) pour la slide 2
  - slides/saad/figures/simpson_e2.pdf   : panneaux A (brut) et B (centré par cellule (η, B)) pour la slide 3

Copie également figures/shifts_grille.pdf et figures/e2_tau.pdf vers slides/saad/figures/.
"""

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[2]
RUNS_CSV = ROOT / "resultats/mnist/e2/e2_runs.csv"
STATS_JSON = ROOT / "resultats/mnist/e2/e2_statistics.json"
OUT_DIR = Path(__file__).resolve().parent / "figures"

FRAME_WIDTH_IN = 118.0 / 25.4  # ≈ 4,646 pouces (largeur utile Beamer 4:3)
MARKERS = {16: "o", 64: "s", 256: "^"}


def fmt_fr(value, decimals=1, signed=False):
    fmt = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
    return fmt.replace("-", "−").replace(".", ",")


def fmt_fr_math(value, decimals=3, signed=False):
    fmt = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
    return fmt.replace(".", "{,}")


def load_data():
    with RUNS_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_ckpt = defaultdict(list)
    for row in rows:
        by_ckpt[row["checkpoint"]].append(row)

    models = []
    for ckpt, grp in sorted(by_ckpt.items()):
        assert len(grp) == 9, f"Attendu 9 conditions pour {ckpt}, trouvé {len(grp)}"
        lr = float(grp[0]["lr"])
        batch = int(grp[0]["batch_size"])
        sharp_milli = float(grp[0]["sharpness"]) * 1000.0
        mean_drop_pts = 100.0 * float(np.mean([float(r["accuracy_drop"]) for r in grp]))
        models.append(
            {
                "checkpoint": ckpt,
                "seed": int(grp[0]["seed"]),
                "lr": lr,
                "batch_size": batch,
                "ratio": lr / batch,
                "x": sharp_milli,
                "y": mean_drop_pts,
            }
        )
    assert len(models) == 60

    # Centrage par cellule (lr, batch_size)
    by_cell = defaultdict(list)
    for m in models:
        by_cell[(m["lr"], m["batch_size"])].append(m)

    for grp in by_cell.values():
        mx = float(np.mean([g["x"] for g in grp]))
        my = float(np.mean([g["y"] for g in grp]))
        for g in grp:
            g["dx"] = g["x"] - mx
            g["dy"] = g["y"] - my

    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    primary = stats["primary"]["accuracy_drop"]
    tau_global = float(primary["global_tau"]["tau"])
    tau_strat = float(primary["stratified"]["stratified_tau"])
    return models, tau_global, tau_strat


def apply_style():
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
        }
    )


def plot_trend(ax, xs, ys, color="#222222"):
    slope, intercept = np.polyfit(xs, ys, 1)
    x_line = np.linspace(float(np.min(xs)), float(np.max(xs)), 100)
    ax.plot(
        x_line,
        slope * x_line + intercept,
        linestyle="--",
        linewidth=1.25,
        color=color,
        alpha=0.85,
        zorder=2,
    )


def scatter_by_batch(ax, models, x_key, y_key, cmap, norm, size=24):
    sc = None
    for batch, marker in MARKERS.items():
        grp = [m for m in models if m["batch_size"] == batch]
        sc = ax.scatter(
            [m[x_key] for m in grp],
            [m[y_key] for m in grp],
            c=[m["ratio"] for m in grp],
            cmap=cmap,
            norm=norm,
            marker=marker,
            s=size,
            alpha=0.92,
            edgecolors="#222222",
            linewidths=0.35,
            zorder=3,
        )
    return sc


def add_batch_legend(ax, loc="lower right"):
    handles = [
        Line2D(
            [0],
            [0],
            marker=m,
            color="none",
            markerfacecolor="#555555",
            markeredgecolor="#222222",
            markeredgewidth=0.35,
            markersize=4.8,
            label=f"$B = {b}$",
        )
        for b, m in MARKERS.items()
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        frameon=True,
        framealpha=0.92,
        edgecolor="#cccccc",
        handletextpad=0.25,
        borderpad=0.28,
        labelspacing=0.18,
    )


def make_panel_a_only(models, tau_global, out_path):
    apply_style()
    fig, ax = plt.subplots(figsize=(FRAME_WIDTH_IN, 2.35), constrained_layout=True)

    ratios = [m["ratio"] for m in models]
    norm = LogNorm(vmin=min(ratios), vmax=max(ratios))
    cmap = plt.get_cmap("viridis")

    sc = scatter_by_batch(ax, models, "x", "y", cmap, norm, size=28)
    plot_trend(ax, [m["x"] for m in models], [m["y"] for m in models])

    ax.set_xlabel(r"Sharpness élémentaire $\widehat{S}_r\;(\times 10^{-3})$")
    ax.set_ylabel("Baisse moyenne (pts)")
    ax.set_ylim(11.2, 27.0)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_fr(v, 1)))
    ax.yaxis.set_major_locator(MultipleLocator(4))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
    ax.grid(alpha=0.22, linewidth=0.5, zorder=0)

    add_batch_legend(ax, loc="lower right")

    box = dict(
        boxstyle="round,pad=0.25",
        facecolor="white",
        edgecolor="#cccccc",
        alpha=0.93,
        linewidth=0.6,
    )
    ax.text(
        0.03,
        0.95,
        f"Global $\\tau_b = {fmt_fr_math(tau_global, 3, signed=True)}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        bbox=box,
        zorder=4,
    )

    cbar = fig.colorbar(sc, ax=ax, pad=0.02, aspect=18, shrink=0.96)
    cbar.set_label(r"Régime $\eta / B$ (échelle log)", fontsize=9.0)
    cbar.ax.tick_params(labelsize=9.0)

    fig.savefig(out_path)
    plt.close(fig)


def make_simpson_ab(models, tau_global, tau_strat, out_path):
    apply_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(FRAME_WIDTH_IN, 2.38), constrained_layout=True
    )

    ratios = [m["ratio"] for m in models]
    norm = LogNorm(vmin=min(ratios), vmax=max(ratios))
    cmap = plt.get_cmap("viridis")

    box = dict(
        boxstyle="round,pad=0.22",
        facecolor="white",
        edgecolor="#cccccc",
        alpha=0.93,
        linewidth=0.6,
    )

    # Panneau A : données brutes
    ax_a = axes[0]
    sc = scatter_by_batch(ax_a, models, "x", "y", cmap, norm, size=22)
    plot_trend(ax_a, [m["x"] for m in models], [m["y"] for m in models])
    ax_a.set_title("A · Global (brut)", pad=4)
    ax_a.set_xlabel(r"$\widehat{S}_r\;(\times 10^{-3})$")
    ax_a.set_ylabel("Baisse moy. (pts)")
    ax_a.set_ylim(11.0, 27.2)
    ax_a.xaxis.set_major_locator(MultipleLocator(0.5))
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_fr(v, 1)))
    ax_a.yaxis.set_major_locator(MultipleLocator(4))
    ax_a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
    ax_a.grid(alpha=0.22, linewidth=0.5, zorder=0)
    ax_a.text(
        0.04,
        0.96,
        f"$\\tau_b = {fmt_fr_math(tau_global, 3, signed=True)}$",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        bbox=box,
        zorder=4,
    )

    # Panneau B : résidus centrés par cellule (η, B)
    ax_b = axes[1]
    ax_b.axhline(0.0, color="#888888", linestyle=":", linewidth=0.7, zorder=1)
    ax_b.axvline(0.0, color="#888888", linestyle=":", linewidth=0.7, zorder=1)
    scatter_by_batch(ax_b, models, "dx", "dy", cmap, norm, size=22)
    plot_trend(ax_b, [m["dx"] for m in models], [m["dy"] for m in models], color="#B0305C")
    ax_b.set_title(r"B · Centré par $(\eta, B)$", pad=4)
    ax_b.set_xlabel(r"$\Delta\widehat{S}_r\;(\times 10^{-3})$")
    ax_b.set_ylabel(r"$\Delta$ baisse (pts)")
    ax_b.set_ylim(-6.3, 4.6)
    ax_b.xaxis.set_major_locator(MultipleLocator(0.2))
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_fr(v, 1)))
    ax_b.yaxis.set_major_locator(MultipleLocator(2))
    ax_b.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: fmt_fr(v, 0) if v != 0 else "0")
    )
    ax_b.grid(alpha=0.22, linewidth=0.5, zorder=0)
    ax_b.text(
        0.04,
        0.06,
        f"$\\tau_{{\\mathrm{{strat}}}} = {fmt_fr_math(tau_strat, 3, signed=True)}$",
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        color="#B0305C",
        bbox=box,
        zorder=4,
    )

    # Colorbar horizontale en bas pour préserver la largeur des deux panneaux
    cbar = fig.colorbar(
        sc,
        ax=axes,
        location="bottom",
        pad=0.06,
        aspect=32,
        shrink=0.72,
    )
    cbar.set_label(
        r"Régime $\eta / B$ (échelle log)  ·  ● $B=16$, ■ $B=64$, ▲ $B=256$",
        fontsize=9.0,
    )
    cbar.ax.tick_params(labelsize=9.0)

    fig.savefig(out_path)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models, tau_global, tau_strat = load_data()

    # Contrôle du signe du tau de Kendall sur les résidus centrés
    tau_resid, p_resid = kendalltau(
        [m["dx"] for m in models], [m["dy"] for m in models]
    )
    assert np.sign(tau_resid) == np.sign(tau_strat), (
        f"Signes divergents : tau_resid={tau_resid:+.4f}, tau_strat={tau_strat:+.4f}"
    )

    out_a = OUT_DIR / "simpson_e2_A.pdf"
    out_ab = OUT_DIR / "simpson_e2.pdf"
    make_panel_a_only(models, tau_global, out_a)
    make_simpson_ab(models, tau_global, tau_strat, out_ab)

    for name in ("shifts_grille.pdf", "e2_tau.pdf"):
        src = ROOT / "figures" / name
        dst = OUT_DIR / name
        shutil.copy2(src, dst)
        print(f"Copié : {dst.relative_to(ROOT)}")

    print(f"tau_global (e2_statistics.json)  = {tau_global:+.4f}")
    print(f"tau_strat  (e2_statistics.json)  = {tau_strat:+.4f}")
    print(f"tau_resid  (contrôle centré)     = {tau_resid:+.4f} (p = {p_resid:.4g})")
    print(f"Même signe vérifié : {np.sign(tau_resid) == np.sign(tau_strat)}")
    print(f"Exporté : {out_a.relative_to(ROOT)}")
    print(f"Exporté : {out_ab.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
