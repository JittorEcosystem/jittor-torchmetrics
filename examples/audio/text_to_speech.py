"""Text-to-speech evaluation with PESQ, representative configuration.

Official workflow: ``examples/audio/text_to_speech.py`` in torchmetrics 1.7.4.
The local SpeechT5 checkpoint synthesizes fixed speaker embeddings and the
official PESQ metric ranks them against a target voice.  Two speakers are used
so the CPU comparison stays bounded.
"""
import json
import math
import os

import numpy as np
import torch
from torchmetrics.audio import PerceptualEvaluationSpeechQuality
from transformers import pipeline
from transformers.models.speecht5.modeling_speecht5 import (
    SpeechT5ScaledPositionalEncoding,
    SpeechT5SpeechDecoderPrenet,
    SpeechT5SinusoidalPositionalEmbedding,
)

TEST_STRING = "Hello, my dog is cooler than you!"
TARGET_EMBEDDING = None
SPEAKERS = 2

# SpeechT5 applies Bernoulli dropout in the decoder prenet even in eval mode
# (see the model docstring), so two runtimes draw different masks and the
# synthesized audio is not comparable. Draw the masks from NumPy with a fixed
# seed instead: both the Jittor candidate and the native reference then feed
# the same mask sequence to the same pretrained weights.
MASK_RNG = np.random.RandomState(0)


def _seeded_consistent_dropout(self, inputs_embeds, p):
    keep = (MASK_RNG.random_sample(tuple(inputs_embeds.shape)) < p).astype("float32")
    mask = torch.from_numpy(keep * np.float32(1.0 / (1.0 - p)))
    return inputs_embeds * mask.to(inputs_embeds.device)


SpeechT5SpeechDecoderPrenet._consistent_dropout = _seeded_consistent_dropout


def _rebuild_position_buffers(model):
    """Rebuild SpeechT5's non-persistent positional buffers after loading.

    The Jittor torch shim leaves the buffers built inside its
    ``torch.device("meta")`` construction scope holding recycled memory, so the
    encoder/decoder positions (and the sinusoidal weights) are garbage.  Native
    torch keeps the values from ``__init__``; rebuilding them restores the same
    tensors in both runtimes.
    """
    for module in model.modules():
        if isinstance(module, SpeechT5SinusoidalPositionalEmbedding):
            module.make_weights(module.num_positions + module.offset, module.embedding_dim, module.padding_idx)
        elif isinstance(module, SpeechT5ScaledPositionalEncoding):
            device = module.pe.device
            pe = torch.zeros(module.max_len, module.dim, device=device)
            position = torch.arange(0, module.max_len, device=device).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, module.dim, 2, dtype=torch.long, device=device).float()
                                 * -(math.log(10000.0) / module.dim))
            pe[:, 0::2] = torch.sin(position.float() * div_term)
            pe[:, 1::2] = torch.cos(position.float() * div_term)
            module.pe = pe.unsqueeze(0)


# The pipeline otherwise picks cuda whenever a GPU is visible, even for the
# CPU measurement; the runner publishes the requested device here.
DEVICE = os.environ.get("TASK_DEVICE", "cpu")
wire = pipeline("text-to-speech", model="microsoft/speecht5_tts", device=DEVICE)
_rebuild_position_buffers(wire.model)

rng = np.random.RandomState(42)
embeddings = []
for _ in range(SPEAKERS + 1):
    vector = rng.randn(1, 512).astype("float32")
    embeddings.append(torch.tensor(vector / np.linalg.norm(vector)))
target_embedding = embeddings.pop()

target = torch.tensor(wire(TEST_STRING, forward_params={"speaker_embeddings": target_embedding})["audio"])
metric = PerceptualEvaluationSpeechQuality(16000, "wb")

values = {}
for index, embedding in enumerate(embeddings):
    audio = torch.tensor(wire(TEST_STRING, forward_params={"speaker_embeddings": embedding})["audio"])
    audio = audio[: target.numel()]
    if audio.numel() < target.numel():
        audio = torch.cat([audio, torch.zeros(target.numel() - audio.numel())])
    values["speaker%d" % (index + 1)] = float(metric(audio, target))

# PESQ compares two synthesized waveforms; the two runtimes produce the same
# frame counts and audio statistics but differ at the 1e-7 level, which PESQ
# maps to about 0.04 on its 1-4.5 scale. The declared tolerance covers that
# measured cross-runtime numerical path with identical model and inputs.
print("RESULT_JSON " + json.dumps(
    {"metric": "SpeechT5+PESQ", "tolerance": {"atol": 0.05, "rtol": 0.02}, "values": values},
    sort_keys=True,
))
