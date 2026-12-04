"""Contrats du MLP MNIST et compatibilité des mesures/checkpoints."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from modeles.mlp import build_mlp
from modeles.evaluation import evaluate
from mesures.checkpoints import load_mlp


class MnistModelTests(unittest.TestCase):
    def test_evaluation_weighted_batches(self):
        model = build_mlp().double()
        x, y = torch.randn(13, 784, dtype=torch.float64), torch.arange(13) % 10
        expected = nn.functional.cross_entropy(model(x), y).item()
        loss, acc = evaluate(model, (x, y), batch_size=5)
        self.assertAlmostEqual(loss, expected, places=12)
        self.assertAlmostEqual(acc, (model(x).argmax(1) == y).sum().item() / 13)

    def test_checkpoint_roundtrip_and_rng(self):
        model = build_mlp()
        x = torch.randn(3, 784)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(model.state_dict(), path)
            before = torch.get_rng_state().clone()
            restored = load_mlp(path)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertFalse(restored.training)
            self.assertTrue(torch.equal(model(x), restored(x)))

    def test_digits_checkpoint_rejected(self):
        old_model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "digits.pt"
            torch.save(old_model.state_dict(), path)
            with self.assertRaisesRegex(ValueError, "Checkpoint incompatible"):
                load_mlp(path)


if __name__ == "__main__":
    unittest.main()
