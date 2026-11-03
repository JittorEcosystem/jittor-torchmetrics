"""Language-model perplexity, representative configuration.

Official workflow: ``examples/text/perplexity.py`` in torchmetrics 1.7.4.  The
local GPT-2 checkpoint produces the logits; ``Perplexity`` scores the shifted
and unshifted token positions exactly as the gallery script does.
"""
import json

import torch
from torchmetrics.text import Perplexity
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "openai-community/gpt2"
TEXT = "The quick brown fox jumps over the lazy dog"

tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True).eval()
input_ids = torch.tensor([tokenizer.encode(TEXT)])

with torch.no_grad():
    outputs = model(input_ids, labels=input_ids)

metric = Perplexity()
values = {
    "unshifted": float(metric(preds=outputs.logits, target=input_ids)),
    "shifted": float(metric(preds=outputs.logits[:, :-1], target=input_ids[:, 1:])),
    "loss_exp": float(outputs.loss.exp()),
}
print("RESULT_JSON " + json.dumps(
    {"metric": "Perplexity", "tolerance": {"atol": 1e-5, "rtol": 1e-3}, "values": values},
    sort_keys=True,
))
