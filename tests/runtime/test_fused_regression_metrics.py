"""Fused MSE/MAE/PSNR fast path: parity, fallback and options."""

import unittest

import numpy as np
import torch
from torchmetrics.functional.image import peak_signal_noise_ratio
from torchmetrics.functional.regression import mean_absolute_error, mean_squared_error


def _original(function):
    return getattr(function, "_jittor_fused_reduce", None)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class TestFusedRegressionMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        cls.preds = torch.tensor(rng.standard_normal(4096).astype(np.float32), device="cuda")
        cls.target = torch.tensor(rng.random(4096).astype(np.float32), device="cuda")
        cls.originals = (_original(mean_squared_error), _original(mean_absolute_error),
                         _original(peak_signal_noise_ratio))
        if any(original is None for original in cls.originals):
            raise unittest.SkipTest("torchmetrics adapter is not installed")

    def _values(self, function, *args, **kwargs):
        value = function(*args, **kwargs)
        return np.asarray(value.cpu() if hasattr(value, "cpu") else value, dtype=np.float64)

    def test_mse_and_mae_match_the_original(self):
        original_mse, original_mae, _ = self.originals
        np.testing.assert_allclose(
            self._values(mean_squared_error, self.preds, self.target),
            self._values(original_mse, self.preds, self.target), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(
            self._values(mean_absolute_error, self.preds, self.target),
            self._values(original_mae, self.preds, self.target), atol=1e-5, rtol=1e-5)

    def test_rmse_is_the_square_root_of_mse(self):
        mse = float(self._values(mean_squared_error, self.preds, self.target))
        rmse = float(self._values(mean_squared_error, self.preds, self.target, squared=False))
        self.assertAlmostEqual(rmse, np.sqrt(mse), places=6)

    def test_psnr_matches_within_float32_reduction_order(self):
        original = self.originals[2]
        np.testing.assert_allclose(
            self._values(peak_signal_noise_ratio, self.preds, self.target, data_range=1.0),
            self._values(original, self.preds, self.target, data_range=1.0),
            atol=5e-4, rtol=5e-4)

    def test_unsupported_options_fall_back(self):
        original_mse, original_mae, original_psnr = self.originals
        for kwargs in ({"num_outputs": 2},):
            np.testing.assert_allclose(
                self._values(mean_squared_error, self.preds, self.target, **kwargs),
                self._values(original_mse, self.preds, self.target, **kwargs),
                atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(
                self._values(mean_absolute_error, self.preds, self.target, **kwargs),
                self._values(original_mae, self.preds, self.target, **kwargs),
                atol=1e-5, rtol=1e-5)
        for kwargs in ({"data_range": None}, {"data_range": (0.0, 2.0)},
                       {"reduction": "sum"}, {"dim": 0, "data_range": 1.0}):
            np.testing.assert_allclose(
                self._values(peak_signal_noise_ratio, self.preds, self.target, **kwargs),
                self._values(original_psnr, self.preds, self.target, **kwargs),
                atol=1e-5, rtol=1e-5, err_msg=str(kwargs))


if __name__ == "__main__":
    unittest.main()
