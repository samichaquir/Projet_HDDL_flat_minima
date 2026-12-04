"""Analyse E1 de Sami, sans entraînement : python -m mesures.analyse_e1 --help."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import kendalltau


PREDICTORS = ("sharpness", "weight_norm", "lr_over_batch", "updates")
REQUIRED = {"seed", "lr", "batch_size", "train_loss", "test_accuracy",
            "sharpness", "weight_norm", "updates", "converged", "commit"}


def load_runs(path, eps=0.01):
    """Contrat CSV explicite, une ligne par (graine, lr, batch)."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV vide")
    seen = set()
    for row in rows:
        for key in ("seed", "batch_size", "updates"):
            row[key] = int(row[key])
        for key in ("lr", "train_loss", "test_accuracy"):
            row[key] = float(row[key])
            if not np.isfinite(row[key]):
                raise ValueError(f"Valeur non finie : {key}")
        flag = row["converged"].strip().lower()
        if flag not in {"true", "false", "1", "0"}:
            raise ValueError("converged doit valoir true/false ou 1/0")
        row["converged"] = flag in {"true", "1"}
        if row["converged"] != (row["train_loss"] <= eps):
            raise ValueError("converged incompatible avec train_loss et eps")
        if (row["lr"] <= 0 or row["batch_size"] <= 0 or row["updates"] < 0
                or row["train_loss"] < 0 or not 0 <= row["test_accuracy"] <= 1
                or not row["commit"].strip()):
            raise ValueError("Hyperparamètres, métriques ou commit invalides")
        for key in ("sharpness", "weight_norm"):
            row[key] = float(row[key]) if row[key].strip() else float("nan")
            if row["converged"] and not np.isfinite(row[key]):
                raise ValueError(f"Run convergé sans {key} finie")
        if np.isfinite(row["weight_norm"]) and row["weight_norm"] < 0:
            raise ValueError("weight_norm doit être positive ou nulle")
        row["lr_over_batch"] = row["lr"] / row["batch_size"]
        identity = (row["seed"], row["lr"], row["batch_size"])
        if identity in seen:
            raise ValueError(f"Run dupliqué : {identity}")
        seen.add(identity)
    return rows


def tau(rows, predictor):
    if len(rows) < 2:
        return float("nan")
    return float(kendalltau([r[predictor] for r in rows],
                           [r["test_accuracy"] for r in rows], variant="b").statistic)


def sample_clusters(rows, rng):
    """Rééchantillonne les graines, avec toutes leurs configurations disponibles."""
    seeds = sorted({r["seed"] for r in rows})
    return [r for seed in rng.choice(seeds, len(seeds), replace=True)
            for r in rows if r["seed"] == seed]


def association(rows, predictor, repeats=2000, seed=0):
    value = tau(rows, predictor)
    n_seeds = len({r["seed"] for r in rows})
    draws = []
    if np.isfinite(value) and n_seeds >= 2:
        rng = np.random.default_rng(seed)
        draws = [tau(sample_clusters(rows, rng), predictor) for _ in range(repeats)]
    finite = [v for v in draws if np.isfinite(v)]
    # Un IC conditionné à trop de tirages non dégénérés serait trompeur.
    interval = (np.quantile(finite, [0.025, 0.975]).tolist()
                if len(finite) >= 0.95 * repeats else None)
    return dict(predictor=predictor, n=len(rows), n_seeds=n_seeds,
                tau=value if np.isfinite(value) else None,
                ci95=interval, bootstrap_valid=len(finite), bootstrap_total=repeats)


def analyse(rows, repeats=2000, seed=0):
    if repeats < 1:
        raise ValueError("repeats doit être positif")
    usable = [r for r in rows if r["converged"]]
    groups = [("global", usable)]
    for key in ("lr", "batch_size"):
        groups.extend((f"{key}={value:g}", [r for r in usable if r[key] == value])
                      for value in sorted({r[key] for r in rows}))
    stats = [dict(group=name, **association(group, p, repeats, seed))
             for name, group in groups for p in PREDICTORS]
    failures = [dict(lr=lr, batch_size=batch,
                     total=sum(r["lr"] == lr and r["batch_size"] == batch for r in rows),
                     failed=sum(r["lr"] == lr and r["batch_size"] == batch
                                and not r["converged"] for r in rows))
                for lr, batch in sorted({(r["lr"], r["batch_size"]) for r in rows})]
    return dict(total=len(rows), converged=len(usable), failures=failures, associations=stats,
                seeds=sorted({r["seed"] for r in rows}),
                commits=sorted({r["commit"] for r in rows}),
                caveat="IC exploratoires par graines sur test fixe ; cinq graines restent fragiles. "
                       "Baselines descriptives, sans preuve d'apport prédictif supplémentaire.")


def plot(rows, output):
    usable = [r for r in rows if r["converged"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for batch in sorted({r["batch_size"] for r in usable}):
        group = [r for r in usable if r["batch_size"] == batch]
        for ax, key in zip(axes, ("sharpness", "train_loss")):
            ax.scatter([r[key] for r in group], [100*r["test_accuracy"] for r in group],
                       label=f"Batch {batch}", alpha=0.8)
    for ax, label in zip(axes, ("Sharpness élémentaire", "Loss train finale")):
        ax.set(xlabel=label, ylabel="Accuracy test (%)")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        ax.grid(alpha=0.2)
        if usable:
            ax.legend()
    fig.suptitle(f"E1 — {len(usable)}/{len(rows)} runs convergés")
    fig.savefig(output / "e1.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/mnist/campagne_sami/e1_runs.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist/analyse_e1"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eps", type=float, default=0.01)
    args = parser.parse_args()
    if args.bootstrap < 1 or not np.isfinite(args.eps) or args.eps <= 0:
        parser.error("bootstrap et eps doivent être positifs et finis")
    rows = load_runs(args.input, args.eps)
    result = analyse(rows, args.bootstrap, args.seed)
    result.update(input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                  eps=args.eps, bootstrap_seed=args.seed, bootstrap_repeats=args.bootstrap)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "e1_statistics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    plot(rows, args.output)
    print(f"{result['converged']}/{result['total']} runs converges ; sorties : {args.output}")


if __name__ == "__main__":
    main()
