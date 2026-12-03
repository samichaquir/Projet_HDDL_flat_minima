"""Tests unitaires de donnees.analyse_e2 (au plus 3 tests)."""

import csv
import tempfile
import unittest
from pathlib import Path

from donnees.analyse_e2 import (
    aggregate_by_model,
    association_for_target,
    load_e2_joined,
    stratified_association_for_target,
)
from mesures.analyse_e1 import association
from mesures.controle_hyperparametres import stratified_tau


def _write_csv(path, fieldnames, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class AnalyseE2Tests(unittest.TestCase):
    def test_join_and_mean_aggregation(self):
        """Garantit la jointure sur checkpoint et la moyenne signée en proportions sur les conditions."""
        with tempfile.TemporaryDirectory() as tmp:
            e1_path = Path(tmp) / "e1.csv"
            e2_path = Path(tmp) / "e2.csv"
            _write_csv(
                e1_path,
                ["seed", "lr", "batch_size", "sharpness", "weight_norm", "updates", "checkpoint"],
                [dict(seed=0, lr=0.1, batch_size=64, sharpness=0.002, weight_norm=20.5, updates=1000, checkpoint="m0.pt")],
            )
            _write_csv(
                e2_path,
                [
                    "seed", "lr", "batch_size", "checkpoint", "converged", "sharpness",
                    "kind", "severity", "clean_accuracy", "shifted_accuracy",
                    "shifted_accuracy_std", "accuracy_drop", "shift_repeats",
                ],
                [
                    dict(seed=0, lr=0.1, batch_size=64, checkpoint="m0.pt", converged="True", sharpness=0.002,
                         kind="bruit", severity=1, clean_accuracy=0.95, shifted_accuracy=0.90,
                         shifted_accuracy_std=0.01, accuracy_drop=0.05, shift_repeats=5),
                    dict(seed=0, lr=0.1, batch_size=64, checkpoint="m0.pt", converged="True", sharpness=0.002,
                         kind="bruit", severity=2, clean_accuracy=0.95, shifted_accuracy=0.97,
                         shifted_accuracy_std=0.01, accuracy_drop=-0.02, shift_repeats=5),
                ],
            )
            joined = load_e2_joined(e2_path, e1_path)
            self.assertEqual(joined[0]["weight_norm"], 20.5)
            self.assertEqual(joined[0]["updates"], 1000)
            self.assertAlmostEqual(joined[0]["lr_over_batch"], 0.1 / 64)
            agg = aggregate_by_model(joined)
            self.assertEqual(len(agg), 1)
            self.assertAlmostEqual(agg[0]["accuracy_drop"], 0.015)
            self.assertAlmostEqual(agg[0]["shifted_accuracy"], 0.935)

    def test_adapter_matches_sami_statistics(self):
        """Garantit l'identité exacte avec association et stratified_tau de Sami sans muter les lignes."""
        rows = [
            dict(seed=0, lr=0.1, batch_size=64, sharpness=0.1, accuracy_drop=0.05, shifted_accuracy=0.90),
            dict(seed=1, lr=0.1, batch_size=64, sharpness=0.2, accuracy_drop=0.10, shifted_accuracy=0.85),
            dict(seed=2, lr=0.1, batch_size=64, sharpness=0.3, accuracy_drop=0.15, shifted_accuracy=0.80),
            dict(seed=0, lr=0.2, batch_size=64, sharpness=0.4, accuracy_drop=0.20, shifted_accuracy=0.75),
            dict(seed=1, lr=0.2, batch_size=64, sharpness=0.5, accuracy_drop=0.25, shifted_accuracy=0.70),
            dict(seed=2, lr=0.2, batch_size=64, sharpness=0.6, accuracy_drop=0.30, shifted_accuracy=0.65),
        ]
        snapshot = [dict(r) for r in rows]
        got = association_for_target(rows, "sharpness", "accuracy_drop", repeats=200, seed=0)
        ref = association([{**r, "test_accuracy": r["accuracy_drop"]} for r in rows], "sharpness", repeats=200, seed=0)
        self.assertEqual(got["tau"], ref["tau"])
        self.assertEqual(got["ci95"], ref["ci95"])
        strat = stratified_association_for_target(rows, "accuracy_drop", repeats=200, seed=0)
        ref_strat = stratified_tau([{**r, "test_accuracy": r["accuracy_drop"]} for r in rows])
        self.assertEqual(strat["stratified_tau"], ref_strat)
        self.assertEqual(rows, snapshot)

    def test_missing_or_mismatched_checkpoint_raises(self):
        """Garantit qu'un checkpoint absent d'E1 ou incohérent en sharpness lève ValueError."""
        with tempfile.TemporaryDirectory() as tmp:
            e1_path = Path(tmp) / "e1.csv"
            e2_path = Path(tmp) / "e2.csv"
            _write_csv(
                e1_path,
                ["seed", "lr", "batch_size", "sharpness", "weight_norm", "updates", "checkpoint"],
                [dict(seed=0, lr=0.1, batch_size=64, sharpness=0.002, weight_norm=20.0, updates=100, checkpoint="m0.pt")],
            )
            _write_csv(
                e2_path,
                [
                    "seed", "lr", "batch_size", "checkpoint", "converged", "sharpness",
                    "kind", "severity", "clean_accuracy", "shifted_accuracy",
                    "shifted_accuracy_std", "accuracy_drop", "shift_repeats",
                ],
                [
                    dict(seed=0, lr=0.1, batch_size=64, checkpoint="inconnu.pt", converged="True", sharpness=0.002,
                         kind="bruit", severity=1, clean_accuracy=0.95, shifted_accuracy=0.90,
                         shifted_accuracy_std=0.01, accuracy_drop=0.05, shift_repeats=5),
                ],
            )
            with self.assertRaises(ValueError):
                load_e2_joined(e2_path, e1_path)
            _write_csv(
                e2_path,
                [
                    "seed", "lr", "batch_size", "checkpoint", "converged", "sharpness",
                    "kind", "severity", "clean_accuracy", "shifted_accuracy",
                    "shifted_accuracy_std", "accuracy_drop", "shift_repeats",
                ],
                [
                    dict(seed=0, lr=0.1, batch_size=64, checkpoint="m0.pt", converged="True", sharpness=0.999,
                         kind="bruit", severity=1, clean_accuracy=0.95, shifted_accuracy=0.90,
                         shifted_accuracy_std=0.01, accuracy_drop=0.05, shift_repeats=5),
                ],
            )
            with self.assertRaises(ValueError):
                load_e2_joined(e2_path, e1_path)
