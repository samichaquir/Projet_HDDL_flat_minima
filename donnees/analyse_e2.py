"""Analyse statistique E2 (MNIST) réutilisant la méthode statistique E1 de Sami."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from donnees.shifts import KINDS
from mesures.analyse_e1 import PREDICTORS, association, sample_clusters
from mesures.controle_hyperparametres import stratified_tau


PRIMARY_CRITERION = (
    "Critère principal pré-spécifié : tau(sharpness, baisse moyenne d'accuracy sur les 9 conditions), "
    "évalué en global et stratifié à (lr, batch_size) fixés. Les 9 conditions séparées, les tau "
    "conditionnels (par lr ou par batch_size) et les baselines sont secondaires et descriptifs."
)
CAVEAT = (
    "IC exploratoires par bootstrap sur 5 graines d'entraînement (test fixe). "
    "Les 9 conditions séparées, les tau conditionnels et les baselines constituent des comparaisons "
    "multiples descriptives : quelques IC excluant 0 peuvent résulter du hasard. "
    "Corrélation sur un seul jeu de données (MNIST) et une seule architecture (MLP), sans preuve causale."
)


def _parse_bool(value):
    flag = str(value).strip().lower()
    if flag not in {"true", "false", "1", "0"}:
        raise ValueError(f"Valeur booléenne invalide : {value}")
    return flag in {"true", "1"}


def load_e2_joined(e2_path, e1_path):
    """Charge e2_runs.csv et joint weight_norm et updates depuis e1_runs.csv sur la clé checkpoint."""
    e1_by_ckpt = {}
    with Path(e1_path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            ckpt = row["checkpoint"].strip()
            if ckpt in e1_by_ckpt:
                raise ValueError(f"Checkpoint dupliqué dans E1 : {ckpt}")
            e1_by_ckpt[ckpt] = dict(
                seed=int(row["seed"]),
                lr=float(row["lr"]),
                batch_size=int(row["batch_size"]),
                sharpness=float(row["sharpness"]),
                weight_norm=float(row["weight_norm"]),
                updates=int(row["updates"]),
            )

    rows = []
    seen = set()
    with Path(e2_path).open(encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            ckpt = raw["checkpoint"].strip()
            if ckpt not in e1_by_ckpt:
                raise ValueError(f"Checkpoint absent de E1 : {ckpt}")
            e1 = e1_by_ckpt[ckpt]
            row = dict(
                seed=int(raw["seed"]),
                lr=float(raw["lr"]),
                batch_size=int(raw["batch_size"]),
                checkpoint=ckpt,
                converged=_parse_bool(raw["converged"]),
                sharpness=float(raw["sharpness"]),
                kind=raw["kind"].strip(),
                severity=int(raw["severity"]),
                clean_accuracy=float(raw["clean_accuracy"]),
                shifted_accuracy=float(raw["shifted_accuracy"]),
                shifted_accuracy_std=float(raw["shifted_accuracy_std"]),
                accuracy_drop=float(raw["accuracy_drop"]),
                shift_repeats=int(raw["shift_repeats"]),
                weight_norm=e1["weight_norm"],
                updates=e1["updates"],
            )
            if (
                row["seed"] != e1["seed"]
                or abs(row["lr"] - e1["lr"]) > 1e-12
                or row["batch_size"] != e1["batch_size"]
                or abs(row["sharpness"] - e1["sharpness"]) > 1e-12
            ):
                raise ValueError(f"Métadonnées incohérentes entre E1 et E2 pour {ckpt}")
            row["lr_over_batch"] = row["lr"] / row["batch_size"]
            key = (ckpt, row["kind"], row["severity"])
            if key in seen:
                raise ValueError(f"Condition dupliquée dans E2 : {key}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError("Fichier e2_runs.csv vide")
    return rows


def aggregate_by_model(rows):
    """Agrège les 9 conditions par modèle (moyenne des baisses et accuracies sous shift, en proportions)."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["checkpoint"]].append(row)
    models = []
    for ckpt in sorted(grouped):
        group = grouped[ckpt]
        first = group[0]
        models.append(dict(
            seed=first["seed"],
            lr=first["lr"],
            batch_size=first["batch_size"],
            checkpoint=ckpt,
            converged=first["converged"],
            sharpness=first["sharpness"],
            weight_norm=first["weight_norm"],
            updates=first["updates"],
            lr_over_batch=first["lr_over_batch"],
            clean_accuracy=first["clean_accuracy"],
            accuracy_drop=float(np.mean([r["accuracy_drop"] for r in group])),
            shifted_accuracy=float(np.mean([r["shifted_accuracy"] for r in group])),
            n_conditions=len(group),
        ))
    return models


def _adapt_target(rows, target):
    """Vue légère mappant `target` vers `test_accuracy` sans modifier les dictionnaires d'origine."""
    return [{**row, "test_accuracy": row[target]} for row in rows]


def association_for_target(rows, predictor, target, repeats=2000, seed=0):
    """Réutilise directement mesures.analyse_e1.association sur la cible demandée."""
    result = association(_adapt_target(rows, target), predictor, repeats=repeats, seed=seed)
    result["target"] = target
    return result


def stratified_association_for_target(rows, target, repeats=2000, seed=0):
    """Réutilise mesures.controle_hyperparametres.stratified_tau et sample_clusters."""
    adapted = _adapt_target(rows, target)
    value = stratified_tau(adapted)
    n_seeds = len({r["seed"] for r in adapted})
    draws = []
    if value is not None and n_seeds >= 2:
        rng = np.random.default_rng(seed)
        draws = [stratified_tau(sample_clusters(adapted, rng)) for _ in range(repeats)]
    finite = [v for v in draws if v is not None and np.isfinite(v)]
    interval = (
        np.quantile(finite, [0.025, 0.975]).tolist()
        if len(finite) >= 0.95 * repeats
        else None
    )
    return dict(
        target=target,
        n=len(adapted),
        n_seeds=n_seeds,
        stratified_tau=value,
        stratified_ci95=interval,
        bootstrap_valid=len(finite),
        bootstrap_total=repeats,
    )


def effect_size_summary(rows):
    """Calcule la taille d'effet (en proportions) : min/médiane/max et écart tiers pointu - tiers plat."""
    drops = np.asarray([r["accuracy_drop"] for r in rows], dtype=float)
    by_sharpness = sorted(rows, key=lambda r: r["sharpness"])
    k = len(by_sharpness) // 3
    if k < 1:
        raise ValueError("Au moins 3 modèles sont nécessaires pour calculer les tertiles")
    flattest = float(np.mean([r["accuracy_drop"] for r in by_sharpness[:k]]))
    sharpest = float(np.mean([r["accuracy_drop"] for r in by_sharpness[-k:]]))
    return dict(
        n=len(rows),
        tertile_size=k,
        min_drop=float(np.min(drops)),
        median_drop=float(np.median(drops)),
        max_drop=float(np.max(drops)),
        mean_drop=float(np.mean(drops)),
        flattest_third_mean_drop=flattest,
        sharpest_third_mean_drop=sharpest,
        tertile_gap=sharpest - flattest,
    )


def _group_associations(rows, predictors, target, repeats, seed):
    groups = [("global", rows)]
    for key in ("lr", "batch_size"):
        for value in sorted({r[key] for r in rows}):
            groups.append((f"{key}={value:g}", [r for r in rows if r[key] == value]))
    return [
        dict(group=name, **association_for_target(group, pred, target, repeats, seed))
        for name, group in groups
        for pred in predictors
    ]


def analyse_e2(rows, repeats=2000, seed=0):
    """Produit l'analyse statistique complète E2 (critère principal, 9 conditions, baselines, taille d'effet)."""
    if repeats < 1:
        raise ValueError("repeats doit être positif")
    usable = [r for r in rows if r["converged"]]
    mean_models = aggregate_by_model(usable)

    primary = dict(
        criterion=PRIMARY_CRITERION,
        accuracy_drop=dict(
            global_tau=association_for_target(mean_models, "sharpness", "accuracy_drop", repeats, seed),
            stratified=stratified_association_for_target(mean_models, "accuracy_drop", repeats, seed),
            effect_size=effect_size_summary(mean_models),
        ),
        shifted_accuracy_control=dict(
            global_tau=association_for_target(mean_models, "sharpness", "shifted_accuracy", repeats, seed),
            stratified=stratified_association_for_target(mean_models, "shifted_accuracy", repeats, seed),
        ),
    )

    mean_9_conditions = dict(
        accuracy_drop=dict(
            associations=_group_associations(mean_models, PREDICTORS, "accuracy_drop", repeats, seed),
            stratified=primary["accuracy_drop"]["stratified"],
            effect_size=primary["accuracy_drop"]["effect_size"],
        ),
        shifted_accuracy=dict(
            associations=_group_associations(mean_models, PREDICTORS, "shifted_accuracy", repeats, seed),
            stratified=primary["shifted_accuracy_control"]["stratified"],
        ),
    )

    conditions = []
    for kind in KINDS:
        for severity in (1, 2, 3):
            subset = [r for r in usable if r["kind"] == kind and r["severity"] == severity]
            if not subset:
                continue
            conditions.append(dict(
                kind=kind,
                severity=severity,
                effect_size=effect_size_summary(subset),
                accuracy_drop=dict(
                    associations=_group_associations(subset, ("sharpness",), "accuracy_drop", repeats, seed),
                    stratified=stratified_association_for_target(subset, "accuracy_drop", repeats, seed),
                ),
                shifted_accuracy=dict(
                    associations=_group_associations(subset, ("sharpness",), "shifted_accuracy", repeats, seed),
                    stratified=stratified_association_for_target(subset, "shifted_accuracy", repeats, seed),
                ),
            ))

    clean_accs = [r["clean_accuracy"] for r in mean_models]
    return dict(
        dataset="mnist",
        units="proportions, pas pourcentages",
        n_models=len(mean_models),
        n_rows=len(usable),
        seeds=sorted({r["seed"] for r in mean_models}),
        clean_accuracy_range=[float(min(clean_accs)), float(max(clean_accs))],
        primary=primary,
        mean_9_conditions=mean_9_conditions,
        conditions=conditions,
        bootstrap_seed=seed,
        bootstrap_repeats=repeats,
        caveat=CAVEAT,
    )


def _fmt_tau(stat):
    val = stat["tau"] if "tau" in stat else stat["stratified_tau"]
    ci = stat["ci95"] if "ci95" in stat else stat["stratified_ci95"]
    if val is None:
        return "   n/a"
    if ci is None:
        return f"{val:+.3f} [IC indisponible]"
    return f"{val:+.3f} [{ci[0]:+.3f} ; {ci[1]:+.3f}]"


def print_summary(result):
    """Affichage console lisible : baisses converties en points (x 100) uniquement ici."""
    p_drop = result["primary"]["accuracy_drop"]
    p_shift = result["primary"]["shifted_accuracy_control"]
    eff = p_drop["effect_size"]
    clean_min, clean_max = result["clean_accuracy_range"]

    print(f"=== Analyse E2 (MNIST, {result['n_models']} modèles, bootstrap={result['bootstrap_repeats']}) ===")
    print(f"Accuracy propre (E1) : {100*clean_min:.2f}% à {100*clean_max:.2f}% (écart {100*(clean_max-clean_min):.2f} pts)")
    print()
    print("--- Critère principal (baisse moyenne sur les 9 conditions) ---")
    print(f"  Global    tau(sharpness, baisse)      = {_fmt_tau(p_drop['global_tau'])}")
    print(f"  Stratifié tau(sharpness, baisse)      = {_fmt_tau(p_drop['stratified'])}")
    print(f"  Contrôle  tau(sharpness, acc shiftée) = {_fmt_tau(p_shift['global_tau'])}")
    print(f"  Stratifié tau(sharpness, acc shiftée) = {_fmt_tau(p_shift['stratified'])}")
    print(
        f"  Taille d'effet (pts) : min={100*eff['min_drop']:.2f}, méd={100*eff['median_drop']:.2f}, "
        f"max={100*eff['max_drop']:.2f} | tiers plat={100*eff['flattest_third_mean_drop']:.2f}, "
        f"tiers pointu={100*eff['sharpest_third_mean_drop']:.2f}, écart={100*eff['tertile_gap']:+.2f} pts"
    )
    print()
    print("--- 9 conditions (secondaires, descriptifs) ---")
    header = f"{'Condition':<15} {'tau(drop) [IC95]':<27} {'tau_strat(drop)':<27} {'tau(shifted) [IC95]':<27} {'Baisse min/méd/max (pts)':<24} {'Écart T3-T1'}"
    print(header)
    for cond in result["conditions"]:
        label = f"{cond['kind']} S{cond['severity']}"
        g_drop = next(a for a in cond["accuracy_drop"]["associations"] if a["group"] == "global")
        g_shift = next(a for a in cond["shifted_accuracy"]["associations"] if a["group"] == "global")
        es = cond["effect_size"]
        rng_txt = f"{100*es['min_drop']:.2f}/{100*es['median_drop']:.2f}/{100*es['max_drop']:.2f}"
        print(
            f"{label:<15} {_fmt_tau(g_drop):<27} {_fmt_tau(cond['accuracy_drop']['stratified']):<27} "
            f"{_fmt_tau(g_shift):<27} {rng_txt:<24} {100*es['tertile_gap']:+.2f} pts"
        )
    print()
    print("--- Conditionnels (baisse moyenne, sharpness) ---")
    for a in result["mean_9_conditions"]["accuracy_drop"]["associations"]:
        if a["predictor"] == "sharpness" and a["group"] != "global":
            print(f"  {a['group']:<15} tau = {_fmt_tau(a)} (n={a['n']})")
    print()
    print("--- Baselines globales (baisse moyenne vs accuracy shiftée moyenne) ---")
    for pred in PREDICTORS:
        a_drop = next(
            a for a in result["mean_9_conditions"]["accuracy_drop"]["associations"]
            if a["group"] == "global" and a["predictor"] == pred
        )
        a_shift = next(
            a for a in result["mean_9_conditions"]["shifted_accuracy"]["associations"]
            if a["group"] == "global" and a["predictor"] == pred
        )
        print(f"  {pred:<15} drop: {_fmt_tau(a_drop):<27} | shifted: {_fmt_tau(a_shift)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=Path("resultats/mnist/e2/e2_runs.csv"))
    parser.add_argument("--e1", type=Path, default=Path("resultats/mnist/campagne_sami/e1_runs.csv"))
    parser.add_argument("--output", type=Path, default=Path("resultats/mnist/e2/e2_statistics.json"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("bootstrap doit être positif")

    rows = load_e2_joined(args.e2, args.e1)
    result = analyse_e2(rows, repeats=args.bootstrap, seed=args.seed)
    result.update(
        e2_input_sha256=hashlib.sha256(args.e2.read_bytes()).hexdigest(),
        e1_input_sha256=hashlib.sha256(args.e1.read_bytes()).hexdigest(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print_summary(result)
    print(f"\nSortie écrite : {args.output}")


if __name__ == "__main__":
    main()
