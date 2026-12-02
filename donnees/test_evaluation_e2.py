"""Contrat des statistiques E2 : proportions et baisse signée."""

import unittest

from donnees.evaluation_e2 import summarize


class E2Tests(unittest.TestCase):
    def test_paired_drop_and_population_std(self):
        result = summarize(.95, [.8, .9])
        self.assertAlmostEqual(result["accuracy_drop"], .1)
        self.assertAlmostEqual(result["shifted_accuracy_std"], .05)
        self.assertEqual(result["shift_repeats"], 2)

    def test_improvement_is_not_clipped(self):
        self.assertAlmostEqual(summarize(.8, [.9])["accuracy_drop"], -.1)

    def test_empty_or_nonfinite(self):
        for values in ([], [float("nan")]):
            with self.assertRaises(ValueError):
                summarize(.9, values)
