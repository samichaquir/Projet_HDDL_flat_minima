"""Tests unitaires pour le chargement des données et les shifts (E2)."""

import unittest

import torch

from donnees.chargement import load_splits
from experiment import load_data


class DonneesTests(unittest.TestCase):
    def test_splits_identiques_a_experiment(self):
        """Garantit une séparation 1077/360/360 stratifiée et identique à experiment.load_data."""
        splits = load_splits()
        ref_train, ref_val, ref_test = load_data()
        attendus = [("train", ref_train, 1077), ("val", ref_val, 360), ("test", ref_test, 360)]

        for nom, (ref_x, ref_y), taille in attendus:
            x, y = splits[nom]
            self.assertEqual(tuple(x.shape), (taille, 64))
            self.assertEqual(tuple(y.shape), (taille,))
            self.assertTrue(torch.equal(x, ref_x))
            self.assertTrue(torch.equal(y, ref_y))
            # Vérifie que les 10 classes sont bien représentées de façon équilibrée (stratification).
            effectifs = torch.bincount(y, minlength=10)
            self.assertTrue(torch.all(effectifs >= taille // 11))

    def test_plage_valeurs(self):
        """Garantit des entrées float32 dans [0, 1] et des étiquettes long."""
        for x, y in load_splits().values():
            self.assertEqual(x.dtype, torch.float32)
            self.assertEqual(y.dtype, torch.long)
            self.assertGreaterEqual(x.min().item(), 0.0)
            self.assertLessEqual(x.max().item(), 1.0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
