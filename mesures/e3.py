"""Contrôle E3 reproductible : python -m mesures.e3."""

import argparse
import copy
import csv
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from experiment import load_data
from modeles.mlp import build_mlp, ARCHITECTURE
from modeles.evaluation import evaluate
from mesures.platitude import sharpness


def reparameterize(model, scales):
    """Copie d'un Linear/ReLU/Linear avec échelles positives par neurone."""
    if not (isinstance(model, nn.Sequential) and len(model) == 3
            and isinstance(model[0], nn.Linear) and isinstance(model[1], nn.ReLU)
            and isinstance(model[2], nn.Linear)):
        raise ValueError("E3 attend un MLP Linear/ReLU/Linear")
    scales = torch.as_tensor(scales, dtype=model[0].weight.dtype,
                             device=model[0].weight.device)
    if (scales.shape != (model[0].out_features,)
            or not torch.isfinite(scales).all() or not (scales > 0).all()):
        raise ValueError("Une échelle finie strictement positive par neurone est requise")
    transformed = copy.deepcopy(model)
    with torch.no_grad():
        transformed[0].weight.mul_(scales[:, None])
        if transformed[0].bias is not None:
            transformed[0].bias.mul_(scales)
        transformed[2].weight.div_(scales[None, :])
    return transformed


def train_mlp(seed=0, lr=0.1, batch_size=16, eps=0.01, max_epochs=3000, splits=None):
    """Entraîne le MLP autonome de Sami et retourne modèle, historique et splits."""
    torch.manual_seed(seed)
    splits = load_data() if splits is None else splits
    x, y = splits[0]
    model = build_mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    history = []
    updates = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for indices in torch.randperm(len(x), generator=generator).split(batch_size):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x[indices]), y[indices]).backward()
            optimizer.step()
            updates += 1
        with torch.no_grad():
            train_loss = evaluate(model, (x, y))[0]
        if not torch.isfinite(torch.tensor(train_loss)):
            raise ValueError("Loss non finie pendant l'entraînement")
        history.append(dict(epoch=epoch, updates=updates, train_loss=train_loss))
        if train_loss <= eps:
            break
    return model, history, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mnist/e3"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=3000)
    parser.add_argument("--eps", type=float, default=0.01)
    parser.add_argument("--K", type=int, default=20)
    args = parser.parse_args()
    if args.max_epochs < 1 or not 0 < args.eps < float("inf") or args.K < 1:
        parser.error("max-epochs, eps et K doivent être positifs et finis")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Petit entraînement autonome pour E3 ; le runner commun reste à Mathys.
    model, history, splits = train_mlp(args.seed, eps=args.eps, max_epochs=args.max_epochs)
    train = splits[0]
    x, y = train
    epoch = history[-1]["epoch"]
    train_loss = history[-1]["train_loss"]

    # Float64 réduit l'annulation numérique dans la différence de losses.
    model = model.double().eval()
    data = (x.double(), y)
    with torch.no_grad():
        logits = model(data[0])
    rows = []
    for span in (0, 1, 2):
        scales = torch.logspace(-span, span, model[0].out_features, dtype=torch.float64)
        transformed = reparameterize(model, scales)
        with torch.no_grad():
            difference = (transformed(data[0]) - logits).abs().max().item()
        if difference > 1e-10:
            raise AssertionError(f"La fonction a changé : {difference}")
        for mode in ("element", "tenseur"):
            value = sharpness(transformed, data, r=0.05, K=args.K,
                              seed=args.seed, mode=mode)
            rows.append(dict(span=span, scale_min=scales.min().item(),
                             scale_max=scales.max().item(), mode=mode,
                             sharpness=value, max_logit_error=difference))
    for mode in ("element", "tenseur"):
        reference = next(row["sharpness"] for row in rows if row["mode"] == mode)
        for row in rows:
            if row["mode"] == mode:
                row["ratio"] = row["sharpness"] / reference if reference != 0 else None
                if mode == "element" and abs(row["sharpness"] - reference) > 1e-10:
                    raise AssertionError("La sharpness élémentaire n'est pas invariante")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "e3.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(dataset="mnist", architecture=ARCHITECTURE, split_seed=42, seed=args.seed, epochs=epoch, train_loss=train_loss,
                    converged=train_loss <= args.eps, eps=args.eps,
                    max_epochs=args.max_epochs, K=args.K, r=0.05, lr=0.1,
                    batch_size=16, measurement_dtype="float64", torch_version=torch.__version__,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()))
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for mode in ("element", "tenseur"):
        group = [row for row in rows if row["mode"] == mode]
        ax.plot([row["span"] for row in group], [row["sharpness"] for row in group],
                marker="o", label=mode)
    ax.set(xlabel="Amplitude q des échelles [10^(-q), 10^q]", ylabel="Hausse moyenne de loss",
           title="E3 : même fonction, paramètres rééchelonnés", xticks=[0, 1, 2])
    if all(row["sharpness"] > 0 for row in rows):
        ax.set_yscale("log")
    else:
        ax.set_yscale("symlog", linthresh=1e-4)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(args.output / "e3.png", dpi=180)
    plt.close(fig)
    print(json.dumps(metadata, indent=2))
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
