"""Tests unitaires pour le chargement des données et les shifts (E2)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from donnees.chargement import load_splits
from donnees.shifts import KINDS, apply_shift
from experiment import load_data

# Configuration temporaire fixe pour que les tests ne dépendent pas de la calibration.
TEST_CONFIG = {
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
        cls.x_val = cls.splits["val"][0]
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.config_path = Path(cls._tmpdir.name) / "shifts_test.json"
        cls.config_path.write_text(json.dumps(TEST_CONFIG), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_splits_identiques_a_experiment(self):
        """Garantit une séparation 1077/360/360 stratifiée et identique à experiment.load_data."""
        ref_train, ref_val, ref_test = load_data()
        attendus = [("train", ref_train, 1077), ("val", ref_val, 360), ("test", ref_test, 360)]

        for nom, (ref_x, ref_y), taille in attendus:
            x, y = self.splits[nom]
            self.assertEqual(tuple(x.shape), (taille, 64))
            self.assertEqual(tuple(y.shape), (taille,))
            self.assertTrue(torch.equal(x, ref_x))
            self.assertTrue(torch.equal(y, ref_y))
            effectifs = torch.bincount(y, minlength=10)
            self.assertTrue(torch.all(effectifs >= taille // 11))

    def test_plage_valeurs(self):
        """Garantit des images float32 de forme (N, 64) dans [0, 1] avant et après chaque shift."""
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
