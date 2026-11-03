"""BERTScore semantic similarity, representative configuration.

Official workflow: ``examples/text/bertscore.py`` in torchmetrics 1.7.4.  The
local RoBERTa checkpoint embeds fixed paraphrases; the gallery's pipeline
generation is replaced by fixed candidate texts.
"""
import json

from torchmetrics.text import BERTScore

REFERENCE = "the weather is freezing"
CANDIDATES = ["it is cold today", "it is warm outside"]

metric = BERTScore(model_name_or_path="FacebookAI/roberta-base")
values = {}
for index, candidate in enumerate(CANDIDATES):
    scores = metric(preds=[candidate], target=[REFERENCE])
    for name, value in scores.items():
        values["candidate%d_%s" % (index, name)] = float(value)
print("RESULT_JSON " + json.dumps(
    {"metric": "BERTScore", "tolerance": {"atol": 1e-5, "rtol": 1e-3}, "values": values},
    sort_keys=True,
))
