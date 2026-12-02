"""Assembler et vérifier les 60 checkpoints MNIST destinés à E2."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil

import torch

from donnees.chargement import load_splits
from mesures.checkpoints import load_mlp
from mesures.campagne_sami import save_csv
from modeles.evaluation import evaluate


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assemble(source, output):
    output.mkdir(parents=True, exist_ok=True)
    rows, configs = [], []
    for seed in range(5):
        folder = source / f"worker_seed{seed}"
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if config["dataset"] != "mnist" or config["seeds"] != [seed]:
            raise ValueError(f"Configuration inattendue : {folder}")
        configs.append(config)
        for lr in config["lrs"]:
            for batch in config["batches"]:
                name = f"seed{seed}_lr{lr}_batch{batch}"
                row = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                if (row["seed"], row["lr"], row["batch_size"], row["dataset"]) != (seed, lr, batch, "mnist"):
                    raise ValueError(f"Identité incorrecte : {name}")
                for suffix, key in ((".pt", "checkpoint_sha256"), ("_history.csv", "history_sha256")):
                    file = folder / f"{name}{suffix}"
                    if sha256(file) != row[key]:
                        raise ValueError(f"Empreinte incorrecte : {file}")
                    shutil.copy2(file, output / file.name)
                shutil.copy2(folder / f"{name}.json", output / f"{name}.json")
                rows.append(row)
    for config in configs[1:]:
        for key in configs[0]:
            if key not in {"seeds", "dirty"} and config[key] != configs[0][key]:
                raise ValueError(f"Les configurations diffèrent : {key}")
    if len(rows) != 60:
        raise ValueError("La livraison doit contenir exactement 60 modèles")
    combined = dict(configs[0], seeds=list(range(5)), dirty=any(c["dirty"] for c in configs),
                    worker_configs=configs, split_sizes={"train": 50000, "val": 10000, "test": 10000})
    (output / "config.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    save_csv(output / "e1_runs.csv", rows)
    for name in ("coupe_loss.csv", "coupe_loss.png"):
        shutil.copy2(source / "worker_seed0" / name, output / name)
    return rows


def verify(output, write_report=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not write_report:
        manifest = json.loads((output / "manifest_sha256.json").read_text(encoding="utf-8"))
        for name, expected in manifest.items():
            if sha256(output / name) != expected:
                raise ValueError(f"Livrable altéré : {name}")
    with (output / "e1_runs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(seed, lr, batch) for seed in range(5)
                for lr in (.02, .05, .1, .2) for batch in (16, 64, 256)}
    identities = [(int(r["seed"]), float(r["lr"]), int(r["batch_size"])) for r in rows]
    if len(rows) != 60 or set(identities) != expected:
        raise ValueError("Grille incomplète ou dupliquée")
    splits = load_splits()
    checks = []
    for row in rows:
        checkpoint = output / row["checkpoint"]
        if sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint altéré : {checkpoint}")
        model = load_mlp(checkpoint)
        errors = []
        for split in ("train", "val", "test"):
            loss, accuracy = evaluate(model, splits[split])
            errors.extend((abs(loss - float(row[f"{split}_loss"])),
                           abs(accuracy - float(row[f"{split}_accuracy"]))))
        if max(errors) > 1e-7:
            raise ValueError(f"Métriques non reproduites : {checkpoint}, {errors}")
        checks.append(dict(checkpoint=checkpoint.name, max_metric_error=max(errors)))
        print(f"Vérifié {len(checks)}/60 : {checkpoint.name}", flush=True)
    report = dict(dataset="mnist", checkpoints_verified=len(checks), tolerance=1e-7,
                  split_sha256={name: {"x": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                                      "y": hashlib.sha256(y.numpy().tobytes()).hexdigest()}
                                for name, (x, y) in splits.items()},
                  checks=checks, python=platform.python_version(),
                  packages={name: importlib.metadata.version(name) for name in
                            ("torch", "torchvision", "numpy", "scikit-learn", "scipy", "matplotlib")})
    if write_report:
        (output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        manifest = {p.name: sha256(p) for p in sorted(output.iterdir())
                    if p.is_file() and p.name != "manifest_sha256.json"}
        (output / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/mnist"))
    parser.add_argument("--output", type=Path, default=Path("resultats/mnist/campagne_sami"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        assemble(args.source, args.output)
    verify(args.output, write_report=not args.verify_only)


if __name__ == "__main__":
    main()
