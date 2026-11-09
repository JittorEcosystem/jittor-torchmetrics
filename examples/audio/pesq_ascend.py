"""PESQ speech quality, representative configuration.

Official workflow: ``examples/audio/pesq.py`` in torchmetrics 1.7.4.  The
gallery denoises with ``torchaudio``; the Jittor shim ships an import-only
``torchaudio`` stub, so this representative script applies the same spectral
gating with NumPy and then evaluates the official PESQ metric.

"Ascend variant: the ACL backend cannot cast float64, so the inputs are
built directly as float32; the workflow, metric and tolerance are unchanged."""
import json

import numpy as np
import torch
from torchmetrics.audio import PerceptualEvaluationSpeechQuality

SAMPLE_RATE = 16000
DURATION = 3
FREQUENCY = 440
AMPLITUDE = 0.5
NOISE_FACTOR = 0.05
THRESHOLD = 0.2

time = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION), endpoint=False)
clean = AMPLITUDE * np.sin(2 * np.pi * FREQUENCY * time)
noisy = clean + np.random.RandomState(42).randn(clean.size) * NOISE_FACTOR

spectrum = np.fft.rfft(noisy)
enhanced = np.fft.irfft(spectrum * (np.abs(spectrum) > THRESHOLD), n=clean.size)

metric = PerceptualEvaluationSpeechQuality(fs=SAMPLE_RATE, mode="wb")
values = {
    "noisy": float(metric(torch.tensor(clean, dtype=torch.float32), torch.tensor(noisy, dtype=torch.float32))),
    "enhanced": float(metric(torch.tensor(clean, dtype=torch.float32), torch.tensor(enhanced, dtype=torch.float32))),
}
print("RESULT_JSON " + json.dumps(
    {"metric": "PerceptualEvaluationSpeechQuality", "tolerance": {"atol": 1e-4, "rtol": 0.0}, "values": values},
    sort_keys=True,
))
