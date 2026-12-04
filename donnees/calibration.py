"""Calibration des sévérités des shifts sur le jeu de validation uniquement.

Commande depuis la racine du dépôt :
    python -m donnees.calibration
"""

import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn
from modeles.mlp import build_mlp, ARCHITECTURE
from modeles.evaluation import evaluate

from donnees.chargement import load_splits
from donnees.shifts import apply_shift_param

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "shifts.json"
CSV_PATH = ROOT / "resultats" / "calibration_shifts.csv"

# Protocole issu de l'issue #19.
REF_LR = 0.1
REF_BATCH_SIZE = 64
REF_SEED = 0
REF_EPS = 0.01
REF_MAX_EPOCHS = 3000

CIBLES_BAISSE_PTS = [5.0, 15.0, 30.0]
GRAINES_CALIBRATION = list(range(10))

# Grilles de recherche : bruit (sigma croissant), translation sous-pixel (d dans [0.1, 6]), contraste (c décroissant).
GRILLES = {
    "bruit": ("sigma", [round(0.01 * i, 2) for i in range(1, 61)], True),
    "translation": ("d", [round(0.1 * i, 2) for i in range(1, 61)], True),
    "contraste": ("c", [round(1.0 - 0.01 * i, 2) for i in range(1, 99)], False),
}


def train_reference_model(train_data, lr=REF_LR, batch_size=REF_BATCH_SIZE,
                          eps=REF_EPS, max_epochs=REF_MAX_EPOCHS, seed=REF_SEED):
    """Entraîne le MLP de référence 784-64-10 jusqu'à train_loss <= eps.

    Boucle locale provisoire, à remplacer par train_until (modeles/entrainement.py)
    dès qu'il sera disponible sur main.
    """
    torch.manual_seed(seed)
    model = build_mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    x, y = train_data

    final_loss, final_acc, epoch = float("inf"), 0.0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        indices = torch.randperm(len(x), generator=generator)
        for batch in indices.split(batch_size):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        final_loss, final_acc = evaluate(model, train_data)
        if epoch % 10 == 0:
            print(f"Référence MNIST : epoch={epoch}, loss={final_loss:.5f}", flush=True)
        if final_loss <= eps:
            break

    return model, {"epochs": epoch, "train_loss": final_loss, "train_acc": final_acc}


def select_monotonic_triple(rows, cibles, croissant):
    """Choisit 3 entrées strictement monotones minimisant l'écart total aux cibles."""
    # Ordonne les candidats dans le sens de sévérité croissante (sigma/d croissants, c décroissant).
    ordered = sorted(rows, key=lambda r: r["valeur"], reverse=not croissant)
    best_cost = float("inf")
    best_triple = None
    n = len(ordered)
    for i in range(n - 2):
        c1 = abs(ordered[i]["baisse_val_pts"] - cibles[0])
        for j in range(i + 1, n - 1):
            c2 = c1 + abs(ordered[j]["baisse_val_pts"] - cibles[1])
            if c2 >= best_cost:
                continue
            for k in range(j + 1, n):
                cost = c2 + abs(ordered[k]["baisse_val_pts"] - cibles[2])
                if cost < best_cost:
                    best_cost = cost
                    best_triple = (ordered[i], ordered[j], ordered[k])
    return best_triple


def calibrate():
    """Exécute la calibration sur la validation uniquement et écrit JSON + CSV."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    # Le jeu de test n'est jamais accédé lors de la calibration.
    splits = load_splits()
    train_data = splits["train"]
    x_val, y_val = splits["val"]

    model, train_info = train_reference_model(train_data)
    if train_info["train_loss"] > REF_EPS:
        raise RuntimeError("Le modèle de référence n'a pas convergé ; calibration non publiée")
    val_loss, val_acc_ref = evaluate(model, (x_val, y_val))
    print(
        f"Modèle de référence : {train_info['epochs']} époques, "
        f"train_loss={train_info['train_loss']:.4f}, "
        f"val_acc={100 * val_acc_ref:.2f} %"
    )

    all_rows = []
    shifts_config = {}

    for kind, (param_name, values, croissant) in GRILLES.items():
        # Dédoublonne en conservant l'ordre.
        unique_values = list(dict.fromkeys(values))
        kind_rows = []
        for val in unique_values:
            accs = []
            for seed in GRAINES_CALIBRATION:
                x_shifted = apply_shift_param(x_val, kind, val, seed=seed)
                _, acc = evaluate(model, (x_shifted, y_val))
                accs.append(acc)
            mean_acc = float(np.mean(accs))
            std_acc = float(np.std(accs))
            drop_pts = 100.0 * (val_acc_ref - mean_acc)
            row = {
                "shift": kind,
                "parametre": param_name,
                "valeur": val,
                "val_acc_moyenne": round(mean_acc, 6),
                "val_acc_ecart_type": round(std_acc, 6),
                "baisse_val_pts": round(drop_pts, 2),
                "baisse_std_pts": round(100.0 * std_acc, 2),
            }
            kind_rows.append(row)
            all_rows.append(row)

        print(f"Grille {kind} terminée", flush=True)
        selected = select_monotonic_triple(kind_rows, CIBLES_BAISSE_PTS, croissant)
        severites = {}
        print(f"\nShift '{kind}' ({param_name}) :")
        for sev_idx, (entry, cible) in enumerate(zip(selected, CIBLES_BAISSE_PTS), start=1):
            ecart = round(entry["baisse_val_pts"] - cible, 2)
            severites[str(sev_idx)] = {
                "valeur": entry["valeur"],
                "cible_baisse_pts": cible,
                "baisse_val_pts": entry["baisse_val_pts"],
                "baisse_std_pts": entry["baisse_std_pts"],
                "ecart_cible_pts": ecart,
            }
            print(
                f"  S{sev_idx} : {param_name}={entry['valeur']} -> "
                f"baisse={entry['baisse_val_pts']:.2f} ± {entry['baisse_std_pts']:.2f} pts "
                f"(cible {cible:.0f}, écart {ecart:+.2f})"
            )

        shifts_config[kind] = {"parametre": param_name, "severites": severites}

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    config_data = {
        "date": date.today().isoformat(),
        "dataset": "mnist",
        "status": "calibrated",
        "split_seed": 42,
        "split_sizes": {key: len(value[1]) for key, value in splits.items()},
        "modele_ref": {
            "architecture": ARCHITECTURE,
            "lr": REF_LR,
            "batch_size": REF_BATCH_SIZE,
            "seed": REF_SEED,
            "eps": REF_EPS,
            "max_epochs": REF_MAX_EPOCHS,
            "epochs_effectives": train_info["epochs"],
            "train_loss_finale": round(train_info["train_loss"], 6),
            "val_acc_ref": round(val_acc_ref, 6),
            "val_loss_ref": round(val_loss, 6),
        },
        "cibles_baisse_pts": CIBLES_BAISSE_PTS,
        "graines_calibration": GRAINES_CALIBRATION,
        "shifts": shifts_config,
    }
    CONFIG_PATH.write_text(json.dumps(config_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nConfiguration écrite dans {CONFIG_PATH.relative_to(ROOT)}")
    print(f"Grille complète écrite dans {CSV_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    calibrate()
