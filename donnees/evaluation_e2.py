"""Point d'entrée E2 pour Saad : mêmes modèles et mêmes images décalées, sans entraînement."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from donnees.chargement import load_splits
from donnees.shifts import apply_shift, DEFAULT_CONFIG_PATH, KINDS
from mesures.checkpoints import load_mlp
from mesures.campagne_sami import save_csv
from modeles.evaluation import evaluate


def summarize(clean_accuracy, accuracies):
    values = np.asarray(accuracies, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Les accuracies doivent être finies et non vides")
    return dict(clean_accuracy=clean_accuracy, shifted_accuracy=float(values.mean()),
                shifted_accuracy_std=float(values.std()),
                accuracy_drop=clean_accuracy - float(values.mean()), shift_repeats=len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=Path("resultats/mnist/campagne_sami"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist/e2"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--shift-seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--max-models", type=int, help="Test d'intégration partiel, signalé dans la configuration")
    args = parser.parse_args()
    if len(set(args.shift_seeds)) != len(args.shift_seeds) or min(args.shift_seeds) < 0:
        parser.error("Les graines doivent être distinctes et positives ou nulles")
    if args.max_models is not None and args.max_models < 1:
        parser.error("max-models doit être positif")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.campaign / "e1_runs.csv").open(encoding="utf-8", newline="") as handle:
        campaign = list(csv.DictReader(handle))
    campaign = campaign[:args.max_models]
    if not campaign:
        raise ValueError("Campagne vide")
    x, y = load_splits()["test"]
    models, clean = [], []
    for row in campaign:
        path = args.campaign / row["checkpoint"]
        if row.get("dataset") != "mnist" or hashlib.sha256(path.read_bytes()).hexdigest() != row["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint incompatible ou altéré : {path}")
        model = load_mlp(path)
        accuracy = evaluate(model, (x, y))[1]
        if abs(accuracy - float(row["test_accuracy"])) > 1e-7:
            raise ValueError(f"Accuracy propre différente de E1 : {path}")
        models.append(model)
        clean.append(accuracy)
    rows, draws = [], []
    for kind in KINDS:
        for severity in (1, 2, 3):
            accuracies = [[] for _ in models]
            for shift_seed in args.shift_seeds:
                # Une seule transformation par condition : images strictement identiques entre modèles.
                shifted = apply_shift(x, kind, severity, shift_seed, args.config)
                for i, (model, run) in enumerate(zip(models, campaign)):
                    accuracy = evaluate(model, (shifted, y))[1]
                    accuracies[i].append(accuracy)
                    draws.append(dict(checkpoint=run["checkpoint"], kind=kind, severity=severity,
                                      shift_seed=shift_seed, accuracy=accuracy))
            for i, run in enumerate(campaign):
                rows.append(dict(seed=int(run["seed"]), lr=float(run["lr"]),
                                 batch_size=int(run["batch_size"]), checkpoint=run["checkpoint"],
                                 converged=run["converged"], sharpness=float(run["sharpness"]),
                                 kind=kind, severity=severity, **summarize(clean[i], accuracies[i])))
            save_csv(args.output / "e2_runs.csv", rows)
            save_csv(args.output / "e2_draws.csv", draws)
            print(f"{kind} S{severity} : {len(models)} modèles évalués", flush=True)
    metadata = dict(dataset="mnist", models=len(models), complete_campaign=len(models) == 60,
                    shift_seeds=args.shift_seeds, severities=[1, 2, 3], units="proportions, pas pourcentages",
                    campaign_sha256=hashlib.sha256((args.campaign / "e1_runs.csv").read_bytes()).hexdigest(),
                    shifts_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest())
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
