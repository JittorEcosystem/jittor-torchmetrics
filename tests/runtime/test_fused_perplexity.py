"""Fused perplexity fast path: parity, fallback and invalid targets."""

import unittest

import numpy as np
import torch
from torchmetrics.functional.text import perplexity


def _original():
    return getattr(perplexity, "_jittor_fused_perplexity", None)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class TestFusedPerplexity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = _original()
        if original is None:
            raise unittest.SkipTest("torchmetrics adapter is not installed")
        cls.original = staticmethod(original)
        rng = np.random.default_rng(13)
        cls.preds = torch.tensor(rng.standard_normal((4, 32, 2048)).astype(np.float32), device="cuda")
        cls.target = torch.tensor(rng.integers(0, 2048, (4, 32)).astype(np.int64), device="cuda")

    def _value(self, function, preds, target, **kwargs):
        value = function(preds, target, **kwargs)
        return float(value.cpu() if hasattr(value, "cpu") else value)

    def test_matches_the_original(self):
        np.testing.assert_allclose(
            self._value(perplexity, self.preds, self.target),
            self._value(self.original, self.preds, self.target), rtol=1e-4, atol=1e-3)

    def test_ignore_index_falls_back(self):
        np.testing.assert_allclose(
            self._value(perplexity, self.preds, self.target, ignore_index=0),
            self._value(self.original, self.preds, self.target, ignore_index=0),
            rtol=1e-6, atol=1e-6)

    def test_invalid_target_raises(self):
        target = torch.full((4, 32), 2048, dtype=torch.int64, device="cuda")
        with self.assertRaisesRegex(ValueError, "target values"):
            perplexity(self.preds, target)


if __name__ == "__main__":
    unittest.main()
