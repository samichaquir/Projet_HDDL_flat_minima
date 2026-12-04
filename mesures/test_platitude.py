"""Contrôles scientifiques et de non-mutation : unittest, sans dépendance ajoutée."""

import unittest

import torch
from torch import nn

from mesures.e3 import reparameterize
from mesures.platitude import sharpness
from mesures.coupe_loss import loss_slice


class SharpnessTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3)).double()
        self.data = (torch.randn(20, 4, dtype=torch.float64), torch.arange(20) % 3)
        self.model[1].eval()  # Vérifier aussi les modes mixtes.

    def test_restore_and_rng(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        modes = [m.training for m in self.model.modules()]
        rng = torch.get_rng_state().clone()
        value = sharpness(self.model, self.data, K=4)
        self.assertEqual(value, sharpness(self.model, self.data, K=4))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(modes, [m.training for m in self.model.modules()])
        for key, tensor in self.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, before[key]))

    def test_restore_on_exception(self):
        before = [p.clone() for p in self.model.parameters()]
        modes = [m.training for m in self.model.modules()]
        calls = 0

        def fail(module, inputs, output):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("Échec simulé après perturbation")

        hook = self.model.register_forward_hook(fail)
        try:
            with self.assertRaises(RuntimeError):
                sharpness(self.model, self.data)
        finally:
            hook.remove()
        self.assertEqual(modes, [m.training for m in self.model.modules()])
        for p, initial in zip(self.model.parameters(), before):
            self.assertTrue(torch.equal(p, initial))

    def test_invariance_and_tensor_counterexample(self):
        transformed = reparameterize(self.model, torch.logspace(-2, 2, 6))
        torch.testing.assert_close(self.model(self.data[0]), transformed(self.data[0]),
                                   atol=1e-12, rtol=1e-12)
        a = sharpness(self.model, self.data, K=20)
        b = sharpness(transformed, self.data, K=20)
        self.assertAlmostEqual(a, b, places=12)
        a = sharpness(self.model, self.data, K=20, mode="tenseur")
        b = sharpness(transformed, self.data, K=20, mode="tenseur")
        self.assertGreater(abs(a - b), 1e-5)

    def test_zero_and_invalid_arguments(self):
        for mode in ("element", "tenseur"):
            self.assertEqual(sharpness(self.model, self.data, r=0, K=2, mode=mode), 0)
        for options in ({"K": 0}, {"r": -1}, {"r": float("nan")}, {"mode": "bad"}):
            with self.assertRaises(ValueError):
                sharpness(self.model, self.data, **options)
        with torch.no_grad():
            for p in self.model.parameters():
                p.zero_()
        self.assertEqual(sharpness(self.model, self.data, K=2), 0)

    def test_loss_slice_center_and_restoration(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        modes = [m.training for m in self.model.modules()]
        rng = torch.get_rng_state().clone()
        rows = loss_slice(self.model, self.data, [-0.1, 0, 0.1])
        baseline = nn.functional.cross_entropy(self.model(self.data[0]), self.data[1]).item()
        self.assertAlmostEqual(rows[1]["loss"], baseline, places=14)
        self.assertEqual(rows, loss_slice(self.model, self.data, [-0.1, 0, 0.1]))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(modes, [m.training for m in self.model.modules()])
        for key, tensor in self.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, before[key]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
