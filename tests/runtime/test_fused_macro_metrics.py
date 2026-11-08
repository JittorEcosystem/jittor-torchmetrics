"""Fused macro metric fast path: fallback, parity and invalid-target handling."""

import importlib
import unittest

import numpy as np
import torch
from jittor_torchmetrics import adapter


def _module(name):
    return importlib.import_module("torchmetrics.functional.classification." + name)


class TestFusedMacroMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.accuracy = _module("accuracy")
        cls.precision_recall = _module("precision_recall")
        cls.f_beta = _module("f_beta")
        cls.confusion = _module("confusion_matrix")
        adapter.patch_accuracy(cls.accuracy)
        adapter.patch_precision_recall(cls.precision_recall)
        adapter.patch_f_beta(cls.f_beta)
        adapter.patch_confusion_matrix(cls.confusion)

    def _values(self, function, *args, **kwargs):
        value = function(*args, **kwargs)
        return np.asarray(value.cpu() if hasattr(value, "cpu") else value, dtype=np.float64)

    def test_cpu_calls_fall_back_and_match_the_original(self):
        rng = np.random.default_rng(3)
        preds = torch.tensor(rng.standard_normal((128, 5)).astype(np.float32))
        target = torch.tensor(rng.integers(0, 5, 128).astype(np.int64))
        cases = (
            (self.accuracy.multiclass_accuracy, "_jittor_fused_macro"),
            (self.precision_recall.multiclass_precision, "_jittor_fused_macro"),
            (self.precision_recall.multiclass_recall, "_jittor_fused_macro"),
            (self.f_beta.multiclass_f1_score, "_jittor_fused_macro"),
            (self.confusion.multiclass_confusion_matrix, "_jittor_fused_macro"),
        )
        for function, marker in cases:
            original = getattr(function, marker, None)
            if original is None:
                self.skipTest("torchmetrics adapter is not installed")
            np.testing.assert_allclose(
                self._values(function, preds, target, 5),
                self._values(original, preds, target, 5),
                atol=1e-6, rtol=1e-6, err_msg=function.__name__)

    def test_unsupported_options_fall_back(self):
        rng = np.random.default_rng(4)
        preds = torch.tensor(rng.standard_normal((64, 4)).astype(np.float32))
        target = torch.tensor(rng.integers(0, 4, 64).astype(np.int64))
        function = self.accuracy.multiclass_accuracy
        original = getattr(function, "_jittor_fused_macro", None)
        if original is None:
            self.skipTest("torchmetrics adapter is not installed")
        for kwargs in ({"average": "micro"}, {"average": "weighted"}, {"top_k": 2}, {"ignore_index": 0}):
            np.testing.assert_allclose(
                self._values(function, preds, target, 4, **kwargs),
                self._values(original, preds, target, 4, **kwargs),
                atol=1e-6, rtol=1e-6, err_msg=str(kwargs))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_fused_path_matches_original(self):
        rng = np.random.default_rng(5)
        preds = torch.tensor(rng.standard_normal((1024, 6)).astype(np.float32), device="cuda")
        target = torch.tensor(rng.integers(0, 6, 1024).astype(np.int64), device="cuda")
        function = self.accuracy.multiclass_accuracy
        original = getattr(function, "_jittor_fused_macro", None)
        if original is None:
            self.skipTest("torchmetrics adapter is not installed")
        np.testing.assert_allclose(
            self._values(function, preds, target, 6),
            self._values(original, preds, target, 6), atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_invalid_target_raises(self):
        preds = torch.zeros((8, 3), dtype=torch.float32, device="cuda")
        target = torch.full((8,), 3, dtype=torch.int64, device="cuda")
        with self.assertRaisesRegex(ValueError, "target values"):
            self.accuracy.multiclass_accuracy(preds, target, 3)


if __name__ == "__main__":
    unittest.main()
