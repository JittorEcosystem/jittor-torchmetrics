# Official API examples

[中文](README.md) · [English](README.en.md)

[metrics.py](metrics.py)

The scripts below are the representative configurations of the [support tasks](../support/tasks.json); each runs through `tools/run_example.py` and prints `RESULT_JSON` assertions:

- [text/rouge.py](text/rouge.py): ROUGE text-generation evaluation
- [text/perplexity.py](text/perplexity.py): Language-model perplexity
- [text/bertscore.py](text/bertscore.py): BERTScore semantic similarity
- [image/clip_score.py](image/clip_score.py): CLIP image-text alignment
- [image/spatial_correlation_coef.py](image/spatial_correlation_coef.py): Image spatial correlation
- [audio/signal_to_noise_ratio.py](audio/signal_to_noise_ratio.py): Audio signal-to-noise ratio
- [audio/pesq.py](audio/pesq.py): PESQ speech quality
- [audio/text_to_speech.py](audio/text_to_speech.py): Text-to-speech evaluation

Model scripts use the local cache under `HF_HOME` and do not reach the network. Executing an example is not recorded hardware acceptance; evidence follows the [testing guide](../docs/testing.en.md).

Configure the frontend with the [quickstart](../docs/quickstart.en.md), then run the script. It uses upstream APIs and verifies runtime identity; no model is downloaded. Example execution is not pre-recorded hardware acceptance.
