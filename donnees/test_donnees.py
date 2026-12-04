"""Tests unitaires pour le chargement des données et les shifts (E2)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from donnees.chargement import load_splits
from donnees.shifts import KINDS, apply_shift, apply_shift_param
from experiment import load_data

# Configuration temporaire fixe pour que les tests ne dépendent pas de la calibration.
TEST_CONFIG = {
    "dataset": "mnist", "status": "calibrated",
    "shifts": {
        "bruit": {
            "parametre": "sigma",
            "severites": {"1": {"valeur": 0.1}, "2": {"valeur": 0.25}, "3": {"valeur": 0.5}},
        },
        "translation": {
            "parametre": "d",
            "severites": {"1": {"valeur": 0.25}, "2": {"valeur": 0.5}, "3": {"valeur": 0.8}},
        },
        "contraste": {
            "parametre": "c",
            "severites": {"1": {"valeur": 0.7}, "2": {"valeur": 0.4}, "3": {"valeur": 0.1}},
        },
    }
}


class DonneesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = load_splits()
        cls.x_val = cls.splits["val"][0][:128]
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.config_path = Path(cls._tmpdir.name) / "shifts_test.json"
        cls.config_path.write_text(json.dumps(TEST_CONFIG), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_splits_identiques_a_experiment(self):
        """Garantit une séparation 50000/10000/10000 stratifiée et identique à experiment.load_data."""
        ref_train, ref_val, ref_test = load_data()
        attendus = [("train", ref_train, 50000), ("val", ref_val, 10000), ("test", ref_test, 10000)]

        for nom, (ref_x, ref_y), taille in attendus:
            x, y = self.splits[nom]
            self.assertEqual(tuple(x.shape), (taille, 784))
            self.assertEqual(tuple(y.shape), (taille,))
            self.assertTrue(torch.equal(x, ref_x))
            self.assertTrue(torch.equal(y, ref_y))
            effectifs = torch.bincount(y, minlength=10)
            self.assertTrue(torch.all(effectifs >= taille // 13))

    def test_test_officiel_preserve(self):
        from donnees.chargement import DATA_ROOT, MNIST
        official = MNIST(DATA_ROOT, train=False, download=False)
        x, y = self.splits["test"]
        self.assertTrue(torch.equal(y, official.targets))
        self.assertTrue(torch.equal(x, official.data.reshape(-1, 784).float() / 255))

    def test_translation_pixels_et_bords(self):
        x = torch.zeros(16, 28, 28)
        x[:, 14, 14] = 1
        out = apply_shift_param(x.reshape(16, 784), "translation", 3, 0).reshape(16, 28, 28)
        positions = out.nonzero()
        self.assertTrue(torch.all((positions[:, 1:] - 14).abs().sum(dim=1) == 3))
        self.assertTrue(torch.equal(out.sum(dim=(1, 2)), torch.ones(16)))
        self.assertEqual(apply_shift_param(x.reshape(16, 784), "translation", 28, 0).sum(), 0)
        half = apply_shift_param(x.reshape(16, 784), "translation", 0.5, 0)
        self.assertTrue(torch.allclose(half.sum(dim=1), torch.ones(16)))
        self.assertEqual((half[0] == 0.5).sum(), 2)

    def test_rejet_configuration_digits(self):
        with self.assertRaisesRegex(ValueError, "Calibration MNIST"):
            apply_shift(self.x_val, "bruit", 1, 0, Path(__file__).resolve().parents[1] / "configs/shifts_digits.json")

    def test_plage_valeurs(self):
        """Garantit des images float32 de forme (N, 784) dans [0, 1] avant et après chaque shift."""
        for x, y in self.splits.values():
            self.assertEqual(x.dtype, torch.float32)
            self.assertEqual(y.dtype, torch.long)
            self.assertGreaterEqual(x.min().item(), 0.0)
            self.assertLessEqual(x.max().item(), 1.0)

        for kind in KINDS:
            for severity in (1, 2, 3):
                out = apply_shift(self.x_val, kind, severity, seed=0, config_path=self.config_path)
                self.assertEqual(out.shape, self.x_val.shape)
                self.assertEqual(out.dtype, torch.float32)
                self.assertGreaterEqual(out.min().item(), 0.0)
                self.assertLessEqual(out.max().item(), 1.0)

    def test_determinisme(self):
        """Garantit qu'un même appel (x, kind, severity, seed) produit exactement le même tenseur."""
        for kind in KINDS:
            a = apply_shift(self.x_val, kind, 2, seed=123, config_path=self.config_path)
            b = apply_shift(self.x_val, kind, 2, seed=123, config_path=self.config_path)
            self.assertTrue(torch.equal(a, b))

    def test_rng_global_intact(self):
        """Garantit que apply_shift ne modifie pas les générateurs aléatoires globaux de torch et numpy."""
        torch_state = torch.get_rng_state().clone()
        np_state = np.random.get_state()

        for kind in KINDS:
            apply_shift(self.x_val, kind, 2, seed=42, config_path=self.config_path)

        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        np_after = np.random.get_state()
        self.assertEqual(np_state[0], np_after[0])
        self.assertTrue(np.array_equal(np_state[1], np_after[1]))
        self.assertEqual(np_state[2:], np_after[2:])

    def test_severite_zero_identite(self):
        """Garantit que la sévérité 0 renvoie une copie identique à l'entrée."""
        for kind in KINDS:
            out = apply_shift(self.x_val, kind, 0, seed=0, config_path=self.config_path)
            self.assertTrue(torch.equal(out, self.x_val))
            self.assertIsNot(out, self.x_val)

    def test_severite_croissante_ecart_croissant(self):
        """Garantit qu'une sévérité plus forte éloigne davantage les images de l'original."""
        for kind in KINDS:
            distances = []
            for severity in (1, 2, 3):
                out = apply_shift(self.x_val, kind, severity, seed=7, config_path=self.config_path)
                dist = (out - self.x_val).norm(dim=1).mean().item()
                distances.append(dist)
            self.assertGreater(distances[0], 0.0)
            self.assertLess(distances[0], distances[1])
            self.assertLess(distances[1], distances[2])

    def test_entree_non_modifiee(self):
        """Garantit que apply_shift ne modifie jamais le tenseur d'entrée sur place."""
        x_copie = self.x_val.clone()
        avant = x_copie.clone()
        for kind in KINDS:
            apply_shift(x_copie, kind, 3, seed=9, config_path=self.config_path)
        self.assertTrue(torch.equal(x_copie, avant))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
