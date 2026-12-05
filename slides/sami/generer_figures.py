"""Figures de l'oral de Sami, extraites des résultats MNIST versionnés."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
ACCENT = "#B0305C"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#222222", "xtick.color": "#444444", "ytick.color": "#444444",
        "axes.edgecolor": "#BBBBBB", "pdf.fonttype": 42,
    })
    base = ROOT / "resultats/mnist"
    with (base / "campagne_sami/e1_runs.csv").open(encoding="utf-8", newline="") as handle:
        runs = list(csv.DictReader(handle))
    stats = json.loads((base / "analyse_e1/e1_statistics.json").read_text(encoding="utf-8"))
    controls = json.loads((base / "analyse_e1/controls.json").read_text(encoding="utf-8"))
    global_stat = next(a for a in stats["associations"]
                       if a["group"] == "global" and a["predictor"] == "sharpness")

    fig, ax = plt.subplots(figsize=(7.1, 3.65), layout="constrained")
    for batch, color, marker in [(16, ACCENT, "o"), (64, "#777777", "s"), (256, "#292929", "^")]:
        rows = [r for r in runs if int(r["batch_size"]) == batch]
        ax.scatter([float(r["sharpness"]) * 1000 for r in rows],
                   [float(r["test_accuracy"]) * 100 for r in rows],
                   c=color, marker=marker, s=37, linewidths=0.4, edgecolors="white",
                   alpha=0.9, label=f"B = {batch}", zorder=3)
    ax.set_xlabel("Sensibilité des poids  $\\widehat S_r$  (× 10⁻³)")
    ax.set_ylabel("Accuracy test (%)")
    ax.set_ylim(97.25, 97.85)
    ax.set_yticks([97.3, 97.5, 97.7])
    ax.set_xticks([0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper right", frameon=False, ncol=3, fontsize=10, handletextpad=0.3,
              columnspacing=0.7)
    fig.savefig(OUT / "e1_nuage.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1, 2.8), layout="constrained")
    for y, tau, ci, color in [(1, global_stat["tau"], global_stat["ci95"], "#777777"),
                              (0, controls["stratified_tau"], controls["stratified_ci95"], ACCENT)]:
        ax.errorbar(tau, y, xerr=[[tau - ci[0]], [ci[1] - tau]], fmt="o",
                    color=color, markersize=8, elinewidth=2.3, capsize=6, capthick=1.5)
        ax.text(tau, y + 0.18, f"τ = {tau:.3f}".replace(".", ","), ha="center", color=color,
                fontsize=12, weight="bold")
    ax.axvline(0, color="#444444", linewidth=1, linestyle=(0, (3, 3)), zorder=0)
    ax.set_yticks([1, 0], ["Global", "Même η et même B"])
    ax.set_xlim(-0.85, 0.15)
    ax.set_ylim(-0.42, 1.5)
    ax.set_xticks([-0.8, -0.6, -0.4, -0.2, 0])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")))
    ax.set_xlabel("Association avec l’accuracy test (Kendall τ)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "e1_controle.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
