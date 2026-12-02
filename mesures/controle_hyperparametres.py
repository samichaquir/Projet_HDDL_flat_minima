"""Contrôles E1 supplémentaires, préspécifiés avant l'analyse de la campagne MNIST.

Association au sein de chaque couple (lr, batch), et prédiction hors graine.
Le petit nombre de graines interdit d'interpréter ces contrôles comme une preuve causale.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mesures.analyse_e1 import load_runs, sample_clusters


def stratified_tau(rows):
    """Kendall-b regroupant uniquement les paires de même lr ET même batch."""
    x = np.asarray([r["sharpness"] for r in rows])
    y = np.asarray([r["test_accuracy"] for r in rows])
    lr = np.asarray([r["lr"] for r in rows])
    batch = np.asarray([r["batch_size"] for r in rows])
    i, j = np.triu_indices(len(rows), k=1)
    keep = (lr[i] == lr[j]) & (batch[i] == batch[j])
    dx, dy = np.sign(x[i[keep]] - x[j[keep]]), np.sign(y[i[keep]] - y[j[keep]])
    denominator = np.sqrt(np.count_nonzero(dx) * np.count_nonzero(dy))
    return float(np.sum(dx * dy) / denominator) if denominator else None


def predictive_comparison(rows):
    """Deux régressions Ridge fixes, normalisées sur train, testées sur une graine laissée de côté.

    Baseline : log(lr), log(batch), interaction. Extension : + sharpness.
    alpha=1 fixé a priori ; aucune sélection par l'accuracy test. Le terme
    'test' désigne ici les modèles hors graine, pas un nouveau jeu d'images.
    """
    seeds = np.asarray([r["seed"] for r in rows])
    a = np.log([r["lr"] for r in rows])
    b = np.log([r["batch_size"] for r in rows])
    baseline = np.column_stack((a, b, a * b))
    expanded = np.column_stack((baseline, [r["sharpness"] for r in rows]))
    y = np.asarray([r["test_accuracy"] for r in rows])
    predictions = {"baseline": np.full(len(rows), np.nan), "with_sharpness": np.full(len(rows), np.nan)}
    folds = []
    for seed in sorted(set(seeds)):
        train, test = seeds != seed, seeds == seed
        if not train.any():
            raise ValueError("Au moins deux graines sont nécessaires")
        fold = dict(seed=int(seed), n_test=int(test.sum()))
        for name, features in (("baseline", baseline), ("with_sharpness", expanded)):
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            estimator.fit(features[train], y[train])
            predictions[name][test] = estimator.predict(features[test])
            fold[f"{name}_mse"] = float(np.mean((predictions[name][test] - y[test]) ** 2))
        fold["mse_gain"] = fold["baseline_mse"] - fold["with_sharpness_mse"]
        folds.append(fold)
    metrics = {name + "_mse": float(np.mean((values - y) ** 2)) for name, values in predictions.items()}
    return dict(**metrics, mse_gain=metrics["baseline_mse"] - metrics["with_sharpness_mse"], folds=folds,
                alpha=1.0, baseline_features=["log_lr", "log_batch", "log_lr*log_batch"],
                added_feature="sharpness", caveat="Exploratoire : cinq folds dépendants, même test d'images ; pas de preuve causale.")


def analyse_controls(rows, repeats=2000):
    rows = [r for r in rows if r["converged"]]
    rng = np.random.default_rng(0)
    draws = [stratified_tau(sample_clusters(rows, rng)) for _ in range(repeats)]
    finite = [v for v in draws if v is not None]
    return dict(dataset="mnist", n=len(rows), stratified_tau=stratified_tau(rows),
                stratified_ci95=np.quantile(finite, [.025, .975]).tolist() if len(finite) >= .95 * repeats else None,
                bootstrap_repeats=repeats, bootstrap_valid=len(finite),
                predictive_comparison=predictive_comparison(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("resultats/mnist/campagne_sami/e1_runs.csv"))
    parser.add_argument("--output", type=Path, default=Path("resultats/mnist/analyse_e1/controls.json"))
    args = parser.parse_args()
    result = analyse_controls(load_runs(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
