"""ROUGE text-generation evaluation, representative configuration.

Official workflow: ``examples/text/rouge.py`` in torchmetrics 1.7.4.  This
script keeps the metric usage and scores fixed reference/candidate texts so the
comparison is reproducible offline; the gallery's GPT-2 sampling loop is not
needed to exercise ``ROUGEScore`` (metric tasks may omit a model, see
``docs/testing.md``).
"""
import json

from torchmetrics.text import ROUGEScore

PREDICTIONS = [
    "the cat sat on the mat",
    "the quick brown fox jumps over the lazy dog",
]
REFERENCES = [
    "the cat is on the mat",
    "the quick brown fox jumped over a lazy dog",
]

scores = ROUGEScore()(preds=PREDICTIONS, target=REFERENCES)
values = {name: float(value) for name, value in scores.items()}
print("RESULT_JSON " + json.dumps(
    {"metric": "ROUGE", "tolerance": {"atol": 0.0, "rtol": 0.0}, "values": values},
    sort_keys=True,
))
