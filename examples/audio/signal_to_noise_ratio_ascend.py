"""Audio signal-to-noise ratio, representative configuration.

Official workflow: ``examples/audio/signal_to_noise_ratio.py`` in torchmetrics
1.7.4.  A clean sine wave, seeded Gaussian noise and FFT gating reproduce the
gallery's comparison; plotting and animation are omitted.

"Ascend variant: the ACL backend cannot cast float64, so the inputs are
built directly as float32; the workflow, metric and tolerance are unchanged."""
import json

import numpy as np
import torch
from torchmetrics.audio import SignalNoiseRatio

LENGTH = 1000
NOISE_LEVEL = 0.5
THRESHOLD = 10

time = np.linspace(0, 1, LENGTH)
clean = np.sin(2 * np.pi * 10 * time)
noise = np.random.RandomState(42).randn(LENGTH) * NOISE_LEVEL
noisy = clean + noise

spectrum = np.fft.fft(noisy)
denoised = np.fft.ifft(spectrum * (np.abs(spectrum) > THRESHOLD)).real

metric = SignalNoiseRatio()
values = {
    "initial": float(metric(torch.tensor(noisy, dtype=torch.float32), torch.tensor(clean, dtype=torch.float32))),
    "reconstructed": float(metric(torch.tensor(denoised, dtype=torch.float32), torch.tensor(clean, dtype=torch.float32))),
}
print("RESULT_JSON " + json.dumps(
    {"metric": "SignalNoiseRatio", "tolerance": {"atol": 1e-5, "rtol": 1e-5}, "values": values},
    sort_keys=True,
))
