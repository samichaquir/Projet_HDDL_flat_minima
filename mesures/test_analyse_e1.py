import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mesures.analyse_e1 import analyse, association, load_runs, sample_clusters, tau


def fixture():
    return [dict(seed=s, lr=lr, batch_size=16, train_loss=0.009,
                 test_accuracy=0.95 - (s + i) * 0.01, sharpness=s + i,
                 weight_norm=2 + s, updates=100 + s, converged=True, commit="synthetic",
                 lr_over_batch=lr/16)
            for s in range(5) for i, lr in enumerate((0.05, 0.1))]


class AnalysisTests(unittest.TestCase):
    def test_ties_and_constant(self):
        rows = fixture()
        self.assertAlmostEqual(tau(rows, "sharpness"), -1)
        for r in rows:
            r["sharpness"] = 1
        self.assertIsNone(association(rows, "sharpness", 20)["tau"])
        self.assertIsNone(association(rows, "sharpness", 20)["ci95"])

    def test_cluster_pairing_and_reproducibility(self):
        rows = fixture()
        drawn = sample_clusters(rows, np.random.default_rng(42))
        for seed in range(5):
            a = sum(r["seed"] == seed and r["lr"] == 0.05 for r in drawn)
            b = sum(r["seed"] == seed and r["lr"] == 0.1 for r in drawn)
            self.assertEqual(a, b)
        self.assertEqual(analyse(rows, 20), analyse(rows, 20))

    def test_failures_kept_in_report(self):
        rows = fixture()
        rows[0].update(converged=False, train_loss=0.2)
        result = analyse(rows, 20)
        self.assertEqual(result["total"], 10)
        self.assertEqual(result["converged"], 9)
        self.assertEqual(sum(r["failed"] for r in result["failures"]), 1)
        self.assertEqual(analyse([], 20)["converged"], 0)

    def test_csv_validation(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runs.csv"
            def save():
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            save()
            self.assertEqual(len(load_runs(path)), 10)
            rows.append(rows[0].copy())
            save()
            with self.assertRaisesRegex(ValueError, "dupliqué"):
                load_runs(path)
            rows.pop()
            rows[0]["train_loss"] = 0.1
            save()
            with self.assertRaisesRegex(ValueError, "incompatible"):
                load_runs(path)


if __name__ == "__main__":
    unittest.main()
