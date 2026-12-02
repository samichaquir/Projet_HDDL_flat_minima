"""Campagne MLP autonome de Sami, réutilisant l'entraînement E3 existant."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from experiment import evaluate, load_data
from modeles.mlp import ARCHITECTURE
from mesures.e3 import train_mlp
from mesures.platitude import sharpness
from mesures.coupe_loss import loss_slice


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mnist/campagne_sami"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--max-epochs", type=int, default=3000)
    parser.add_argument("--resume", action="store_true", help="Reprendre les runs complets vérifiés")
    args = parser.parse_args()
    if args.max_epochs < 1:
        parser.error("max-epochs doit être positif")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Les graines doivent être distinctes et positives ou nulles")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = dict(lrs=[0.02, 0.05, 0.1, 0.2], batches=[16, 64, 256], seeds=args.seeds,
                  eps=0.01, max_epochs=args.max_epochs, dataset="mnist", split_seed=42, r=0.05, K=20, measurement_seed=0,
                  architecture=ARCHITECTURE, torch_version=torch.__version__,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()))
    config["source_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [Path(__file__), Path("mesures/e3.py"),
                                         Path("mesures/platitude.py"), Path("experiment.py"),
                                         Path("mesures/coupe_loss.py"), Path("donnees/chargement.py"),
                                         Path("modeles/mlp.py"), Path("modeles/evaluation.py")]}
    config_path = args.output / "config.json"
    if config_path.exists():
        if not args.resume:
            parser.error("Dossier déjà utilisé : fournir --resume ou un nouveau --output")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        for key in ("lrs", "batches", "seeds", "eps", "max_epochs", "r", "K",
                    "measurement_seed", "dataset", "split_seed", "architecture",
                    "torch_version", "source_sha256"):
            if previous.get(key) != config[key]:
                parser.error(f"Reprise incompatible : {key}")
        config = previous
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    splits = load_data()
    rows = []
    for seed in config["seeds"]:
        for lr in config["lrs"]:
            for batch in config["batches"]:
                name = f"seed{seed}_lr{lr}_batch{batch}"
                record = args.output / f"{name}.json"
                checkpoint = args.output / f"{name}.pt"
                if args.resume and record.exists():
                    row = json.loads(record.read_text(encoding="utf-8"))
                    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != row["checkpoint_sha256"]:
                        raise ValueError(f"Checkpoint altéré : {checkpoint}")
                    if hashlib.sha256((args.output / f"{name}_history.csv").read_bytes()).hexdigest() != row["history_sha256"]:
                        raise ValueError(f"Historique altéré : {name}")
                    rows.append(row)
                    save_csv(args.output / "e1_runs.csv", rows)
                    print(f"Reprise : {name} déjà complet", flush=True)
                    continue
                started = time.monotonic()
                print(f"Début {name}", flush=True)
                model, history, splits = train_mlp(seed, lr, batch, max_epochs=args.max_epochs, splits=splits)
                train_loss, train_accuracy = evaluate(model, splits[0])
                val_loss, val_accuracy = evaluate(model, splits[1])
                test_loss, test_accuracy = evaluate(model, splits[2])
                torch.save(model.state_dict(), args.output / f"{name}.pt")
                save_csv(args.output / f"{name}_history.csv", history)
                model = model.double()
                data = (splits[0][0].double(), splits[0][1])
                row = dict(seed=seed, lr=lr, batch_size=batch, train_loss=train_loss,
                           train_accuracy=train_accuracy, val_loss=val_loss, val_accuracy=val_accuracy,
                           test_loss=test_loss, test_accuracy=test_accuracy,
                           sharpness=sharpness(model, data, seed=0),
                           weight_norm=sum(p.square().sum().item() for p in model.parameters())**0.5,
                           updates=history[-1]["updates"], epochs=history[-1]["epoch"],
                           converged=train_loss <= 0.01, commit=config["commit"], checkpoint=f"{name}.pt",
                           dataset="mnist", checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                           history_sha256=hashlib.sha256((args.output / f"{name}_history.csv").read_bytes()).hexdigest())
                if seed == 0 and lr == 0.1 and batch == 16:
                    curve = loss_slice(model, data)
                    save_csv(args.output / "coupe_loss.csv", curve)
                    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
                    ax.plot([v["alpha"] for v in curve], [v["loss"] for v in curve])
                    ax.axvline(0, color="grey", linestyle=":")
                    ax.set(xlabel="Amplitude dans une direction fixe", ylabel="Loss train",
                           title="Coupe 1D autour du MLP entraîné")
                    ax.grid(alpha=0.2)
                    fig.savefig(args.output / "coupe_loss.png", dpi=180)
                    plt.close(fig)
                row["seconds"] = round(time.monotonic() - started, 3)
                record.write_text(json.dumps(row, indent=2), encoding="utf-8")
                rows.append(row)
                save_csv(args.output / "e1_runs.csv", rows)
                print(f"{len(rows)}/{12*len(args.seeds)} {name}: epochs={row['epochs']}, loss={train_loss:.5f}, test={test_accuracy:.4f}, seconds={row['seconds']}", flush=True)


if __name__ == "__main__":
    main()
