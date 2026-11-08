"""Vectorized multilabel AUROC fast path: parity, ties and fallback options."""

import unittest

import numpy as np
import torch
from torchmetrics.functional.classification import multilabel_auroc


def _original():
    return getattr(multilabel_auroc, "_jittor_fused_auroc", None)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class TestFusedMultilabelAUROC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = staticmethod(_original())
        if cls.original is None:
            raise unittest.SkipTest("torchmetrics adapter is not installed")
        rng = np.random.default_rng(11)
        cls.preds = torch.tensor(rng.standard_normal((4096, 8)).astype(np.float32), device="cuda")
        cls.target = torch.tensor(rng.integers(0, 2, (4096, 8)).astype(np.int64), device="cuda")

    def _value(self, function, preds, target, **kwargs):
        value = function(preds, target, num_labels=8, **kwargs)
        return float(value.cpu() if hasattr(value, "cpu") else value)

    def test_macro_matches_the_original(self):
        np.testing.assert_allclose(
            self._value(multilabel_auroc, self.preds, self.target),
            self._value(self.original, self.preds, self.target), atol=1e-4, rtol=1e-4)

    def test_tied_scores_match_within_float32_reduction(self):
        quantized = torch.tensor((self.preds.cpu().numpy() * 4).round() / 4, device="cuda")
        np.testing.assert_allclose(
            self._value(multilabel_auroc, quantized, self.target),
            self._value(self.original, quantized, self.target), atol=1e-4, rtol=1e-4)

    def test_unsupported_options_fall_back(self):
        for kwargs in ({"average": "micro"}, {"average": "weighted"}):
            np.testing.assert_allclose(
                self._value(multilabel_auroc, self.preds, self.target, **kwargs),
                self._value(self.original, self.preds, self.target, **kwargs),
                atol=1e-6, rtol=1e-6, err_msg=str(kwargs))


if __name__ == "__main__":
    unittest.main()
