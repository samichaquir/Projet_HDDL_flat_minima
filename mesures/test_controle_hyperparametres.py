import unittest

from mesures.controle_hyperparametres import stratified_tau, predictive_comparison


class ControlsTests(unittest.TestCase):
    def test_only_within_configuration_pairs(self):
        rows = [dict(seed=s, lr=lr, batch_size=16, sharpness=lr * 100 + s,
                     test_accuracy=lr + .01 * (4 - s))
                for lr in (.01, .1) for s in range(5)]
        self.assertAlmostEqual(stratified_tau(rows), -1)

    def test_ties_and_constant(self):
        rows = [dict(lr=.1, batch_size=16, sharpness=1, test_accuracy=.8 + .01*s) for s in range(3)]
        self.assertIsNone(stratified_tau(rows))

    def test_leave_one_seed_out_reports_all_folds(self):
        rows = [dict(seed=s, lr=lr, batch_size=b, sharpness=.01 * (s+1), test_accuracy=.9 + .001*s)
                for s in range(5) for lr in (.01, .1) for b in (16, 64)]
        result = predictive_comparison(rows)
        self.assertEqual(len(result["folds"]), 5)
        self.assertTrue(all(f["n_test"] == 4 for f in result["folds"]))
        self.assertGreater(result["mse_gain"], 0)
