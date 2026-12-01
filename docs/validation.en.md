# Validation records

[中文](validation.md) · [English](validation.en.md)

Tasks are ordered by recommended implementation priority; start from the top. Representative configurations and results by task and device.

[Support matrix](support.en.md) · [Testing](testing.en.md)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | Declared selection: 32 nodes from tests/unittests/classification/test_accuracy.py | Verified | [Execution summary](#execution-official-test-tests-unittests-classification-test-accuracy-py-cpu) | The rest of the official corpus (remaining test_accuracy.py nodes and the smoke/regression/aggregation files) is outside this declared selection. |
| NVIDIA / CUDA | Declared selection: 32 nodes from tests/unittests/classification/test_accuracy.py | Verified | [Execution summary](#execution-official-test-tests-unittests-classification-test-accuracy-py-cuda) | The rest of the official corpus (remaining test_accuracy.py nodes and the smoke/regression/aggregation files) is outside this declared selection. |
| AMD / ROCm | No declared selection | Unverified | — | Unverified |
| Ascend | official:test:tests/unittests/bases/test_aggregation.py; test_nodes: tests/unittests/bases/test_aggregation.py::TestAggregation::test_aggreagation[False-WrappedMaxMetric-compare_max-values1-weights1], tests/unittests/bases/test_aggregation.py::TestAggregation::test_aggreagation[True-WrappedMinMetric-compare_min-values0-weights0], tests/unittests/bases/test_aggregation.py::TestAggregation::test_aggreagation[True-WrappedSumMetric-compare_sum-values2-weights2], tests/unittests/bases/test_aggregation.py::test_error_on_wrong_nan_strategy[MinMetric], tests/unittests/bases/test_aggregation.py::test_nan_error[CatMetric-error-value0], tests/unittests/bases/test_aggregation.py::test_nan_error[MinMetric-error-value0], tests/unittests/bases/test_aggregation.py::test_nan_error[SumMetric-error-value0], tests/unittests/bases/test_aggregation.py::test_nan_expected[MeanMetric-disable-value20-expected20], tests/unittests/bases/test_aggregation.py::test_nan_expected[MinMetric-disable-value4-expected4], tests/unittests/bases/test_aggregation.py::test_nan_expected[SumMetric-ignore-value12-12.0]; hardware: Ascend 910B3 | Partially verified | [Execution summary](#execution-official-test-tests-unittests-bases-test-aggregation-py-ascend) | Other configurations |

<a id="examples-text-rouge-py"></a>

## ROUGE text-generation evaluation

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/text/rouge.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/text/rouge.py; selection: script: examples/text/rouge.py; upstream_example: examples/text/rouge.py; metrics: ROUGE; reference: native torch cpu; test_nodes: examples/text/rouge.py; hardware: x86_64 | Verified | [Execution summary](#execution-official-example-examples-text-rouge-py-cpu) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| NVIDIA / CUDA | official:example:examples/text/rouge.py; selection: script: examples/text/rouge.py; upstream_example: examples/text/rouge.py; metrics: ROUGE; reference: native torch cuda; test_nodes: examples/text/rouge.py; hardware: NVIDIA GeForce RTX 4090 | Verified | [Execution summary](#execution-official-example-examples-text-rouge-py-cuda) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| AMD / ROCm | official:example:examples/text/rouge.py; Selection not recorded | Unverified | — | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| Ascend | official:example:examples/text/rouge.py; selection: script: examples/text/rouge.py; upstream_example: examples/text/rouge.py; metrics: ROUGE; reference: native torch ascend; test_nodes: examples/text/rouge.py; hardware: Ascend 910B3 | Verified | [Execution summary](#execution-official-example-examples-text-rouge-py-ascend) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |

<a id="examples-text-perplexity-py"></a>

## Language-model perplexity

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/text/perplexity.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/text/perplexity.py; selection: script: examples/text/perplexity.py; upstream_example: examples/text/perplexity.py; metrics: Perplexity; reference: native torch cpu; test_nodes: examples/text/perplexity.py; hardware: x86_64 | Verified | [Execution summary](#execution-official-example-examples-text-perplexity-py-cpu) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other checkpoints not selected. |
| NVIDIA / CUDA | official:example:examples/text/perplexity.py; selection: script: examples/text/perplexity.py; upstream_example: examples/text/perplexity.py; metrics: Perplexity; reference: native torch cuda; test_nodes: examples/text/perplexity.py; hardware: NVIDIA GeForce RTX 4090 | Verified | [Execution summary](#execution-official-example-examples-text-perplexity-py-cuda) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other checkpoints not selected. |
| AMD / ROCm | official:example:examples/text/perplexity.py; Selection not recorded | Unverified | — | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other checkpoints not selected. |
| Ascend | official:example:examples/text/perplexity.py; selection: script: examples/text/perplexity.py; upstream_example: examples/text/perplexity.py; metrics: Perplexity; reference: native torch ascend; test_nodes: examples/text/perplexity.py; hardware: Ascend 910B3 | Verified | [Execution summary](#execution-official-example-examples-text-perplexity-py-ascend) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other checkpoints not selected. |

<a id="examples-text-bertscore-py"></a>

## BERTScore semantic similarity

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/text/bertscore.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/text/bertscore.py; selection: script: examples/text/bertscore.py; upstream_example: examples/text/bertscore.py; metrics: BERTScore; reference: native torch cpu; test_nodes: examples/text/bertscore.py; hardware: x86_64 | Verified | [Execution summary](#execution-official-example-examples-text-bertscore-py-cpu) | Declared scope: CPU and CUDA representative configurations pass against independent native references; ROCm/Ascend hardware unavailable or unverified (non-blocking); other checkpoints not selected. |
| NVIDIA / CUDA | official:example:examples/text/bertscore.py; selection: script: examples/text/bertscore.py; upstream_example: examples/text/bertscore.py; metrics: BERTScore; reference: native torch cuda; test_nodes: examples/text/bertscore.py; hardware: NVIDIA GeForce RTX 4090 | Verified | [Execution summary](#execution-official-example-examples-text-bertscore-py-cuda) | Declared scope: CPU and CUDA representative configurations pass against independent native references; ROCm/Ascend hardware unavailable or unverified (non-blocking); other checkpoints not selected. |
| AMD / ROCm | official:example:examples/text/bertscore.py; Selection not recorded | Unverified | — | Declared scope: CPU and CUDA representative configurations pass against independent native references; ROCm/Ascend hardware unavailable or unverified (non-blocking); other checkpoints not selected. |
| Ascend | official:example:examples/text/bertscore.py; Selection not recorded | Unverified | — | Declared scope: CPU and CUDA representative configurations pass against independent native references; ROCm/Ascend hardware unavailable or unverified (non-blocking); other checkpoints not selected. |

<a id="examples-image-clip-score-py"></a>

## CLIP image-text alignment

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/image/clip_score.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/image/clip_score.py; selection: script: examples/image/clip_score.py; upstream_example: examples/image/clip_score.py; metrics: CLIPScore; reference: native torch cpu; test_nodes: examples/image/clip_score.py; hardware: x86_64 | Verified | [Execution summary](#execution-official-example-examples-image-clip-score-py-cpu) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other checkpoints not selected. |
| NVIDIA / CUDA | official:example:examples/image/clip_score.py; selection: script: examples/image/clip_score.py; upstream_example: examples/image/clip_score.py; metrics: CLIPScore; reference: native torch cuda; test_nodes: examples/image/clip_score.py; hardware: NVIDIA GeForce RTX 4090 | Verified | [Execution summary](#execution-official-example-examples-image-clip-score-py-cuda) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other checkpoints not selected. |
| AMD / ROCm | official:example:examples/image/clip_score.py; Selection not recorded | Unverified | — | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other checkpoints not selected. |
| Ascend | official:example:examples/image/clip_score.py; selection: script: examples/image/clip_score.py; upstream_example: examples/image/clip_score.py; metrics: CLIPScore; reference: native torch ascend; test_nodes: examples/image/clip_score.py; hardware: Ascend 910B3 | Verified | [Execution summary](#execution-official-example-examples-image-clip-score-py-ascend) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other checkpoints not selected. |

<a id="examples-image-spatial-correlation-coef-py"></a>

## Image spatial correlation

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/image/spatial_correlation_coef.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/image/spatial_correlation_coef.py; selection: script: examples/image/spatial_correlation_coef.py; upstream_example: examples/image/spatial_correlation_coef.py; metrics: SpatialCorrelationCoefficient; reference: native torch cpu; test_nodes: examples/image/spatial_correlation_coef.py; hardware: x86_64 | Verified | [Execution summary](#execution-official-example-examples-image-spatial-correlation-coef-py-cpu) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| NVIDIA / CUDA | official:example:examples/image/spatial_correlation_coef.py; selection: script: examples/image/spatial_correlation_coef.py; upstream_example: examples/image/spatial_correlation_coef.py; metrics: SpatialCorrelationCoefficient; reference: native torch cuda; test_nodes: examples/image/spatial_correlation_coef.py; hardware: NVIDIA GeForce RTX 4090 | Verified | [Execution summary](#execution-official-example-examples-image-spatial-correlation-coef-py-cuda) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| AMD / ROCm | official:example:examples/image/spatial_correlation_coef.py; Selection not recorded | Unverified | — | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| Ascend | official:example:examples/image/spatial_correlation_coef.py; selection: script: examples/image/spatial_correlation_coef_ascend.py; upstream_example: examples/image/spatial_correlation_coef.py; metrics: SpatialCorrelationCoefficient; reference: native torch ascend; test_nodes: examples/image/spatial_correlation_coef_ascend.py; hardware: Ascend 910B3 | Verified | [Execution summary](#execution-official-example-examples-image-spatial-correlation-coef-py-ascend) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |

<a id="examples-audio-signal-to-noise-ratio-py"></a>

## Audio signal-to-noise ratio

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/audio/signal_to_noise_ratio.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/audio/signal_to_noise_ratio.py; selection: script: examples/audio/signal_to_noise_ratio.py; upstream_example: examples/audio/signal_to_noise_ratio.py; metrics: SignalNoiseRatio; reference: native torch cpu; test_nodes: examples/audio/signal_to_noise_ratio.py; hardware: x86_64 | Verified | [Execution summary](#execution-official-example-examples-audio-signal-to-noise-ratio-py-cpu) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| NVIDIA / CUDA | official:example:examples/audio/signal_to_noise_ratio.py; selection: script: examples/audio/signal_to_noise_ratio.py; upstream_example: examples/audio/signal_to_noise_ratio.py; metrics: SignalNoiseRatio; reference: native torch cuda; test_nodes: examples/audio/signal_to_noise_ratio.py; hardware: NVIDIA GeForce RTX 4090 | Verified | [Execution summary](#execution-official-example-examples-audio-signal-to-noise-ratio-py-cuda) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| AMD / ROCm | official:example:examples/audio/signal_to_noise_ratio.py; Selection not recorded | Unverified | — | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| Ascend | official:example:examples/audio/signal_to_noise_ratio.py; selection: script: examples/audio/signal_to_noise_ratio_ascend.py; upstream_example: examples/audio/signal_to_noise_ratio.py; metrics: SignalNoiseRatio; reference: native torch ascend; test_nodes: examples/audio/signal_to_noise_ratio_ascend.py; hardware: Ascend 910B3 | Verified | [Execution summary](#execution-official-example-examples-audio-signal-to-noise-ratio-py-ascend) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |

<a id="examples-audio-pesq-py"></a>

## PESQ speech quality

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/audio/pesq.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/audio/pesq.py; selection: script: examples/audio/pesq.py; upstream_example: examples/audio/pesq.py; metrics: PerceptualEvaluationSpeechQuality; reference: native torch cpu; test_nodes: examples/audio/pesq.py; hardware: x86_64 | Verified | [Execution summary](#execution-official-example-examples-audio-pesq-py-cpu) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| NVIDIA / CUDA | official:example:examples/audio/pesq.py; selection: script: examples/audio/pesq.py; upstream_example: examples/audio/pesq.py; metrics: PerceptualEvaluationSpeechQuality; reference: native torch cuda; test_nodes: examples/audio/pesq.py; hardware: NVIDIA GeForce RTX 4090 | Verified | [Execution summary](#execution-official-example-examples-audio-pesq-py-cuda) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| AMD / ROCm | official:example:examples/audio/pesq.py; Selection not recorded | Unverified | — | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |
| Ascend | official:example:examples/audio/pesq.py; selection: script: examples/audio/pesq_ascend.py; upstream_example: examples/audio/pesq.py; metrics: PerceptualEvaluationSpeechQuality; reference: native torch ascend; test_nodes: examples/audio/pesq_ascend.py; hardware: Ascend 910B3 | Verified | [Execution summary](#execution-official-example-examples-audio-pesq-py-ascend) | Declared scope: CPU, CUDA and Ascend representative configurations pass against independent native references; ROCm hardware unavailable (non-blocking); other configurations not selected. |

<a id="examples-audio-text-to-speech-py"></a>

## Text-to-speech evaluation

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/audio/text_to_speech.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/audio/text_to_speech.py; selection: script: examples/audio/text_to_speech.py; upstream_example: examples/audio/text_to_speech.py; metrics: SpeechT5+PESQ; reference: native torch cpu; test_nodes: examples/audio/text_to_speech.py; hardware: x86_64 | Verified | [Execution summary](#execution-official-example-examples-audio-text-to-speech-py-cpu) | Declared scope: CPU and CUDA representative configurations pass against independent native references under deterministic strict FP32; ROCm/Ascend hardware unavailable or unverified (non-blocking); other checkpoints and speakers not selected. |
| NVIDIA / CUDA | official:example:examples/audio/text_to_speech.py; selection: script: examples/audio/text_to_speech.py; upstream_example: examples/audio/text_to_speech.py; metrics: SpeechT5+PESQ; reference: native torch cuda; test_nodes: examples/audio/text_to_speech.py; hardware: NVIDIA GeForce RTX 4090 | Verified | [Execution summary](#execution-official-example-examples-audio-text-to-speech-py-cuda) | Declared scope: CPU and CUDA representative configurations pass against independent native references under deterministic strict FP32; ROCm/Ascend hardware unavailable or unverified (non-blocking); other checkpoints and speakers not selected. |
| AMD / ROCm | official:example:examples/audio/text_to_speech.py; Selection not recorded | Unverified | — | Declared scope: CPU and CUDA representative configurations pass against independent native references under deterministic strict FP32; ROCm/Ascend hardware unavailable or unverified (non-blocking); other checkpoints and speakers not selected. |
| Ascend | official:example:examples/audio/text_to_speech.py; Selection not recorded | Unverified | — | Declared scope: CPU and CUDA representative configurations pass against independent native references under deterministic strict FP32; ROCm/Ascend hardware unavailable or unverified (non-blocking); other checkpoints and speakers not selected. |

<a id="execution-results"></a>

## Execution summaries

Host contracts: 139 passed, 0 skipped.

<a id="execution-official-example-examples-text-rouge-py-cpu"></a>

### official:example:examples/text/rouge.py:cpu

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cpu |
| hardware | x86_64 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/text/rouge.py |
| upstream_example | examples/text/rouge.py |
| assertions | metric: ROUGE; tolerance: atol: 0.0; rtol: 0.0; values: rouge1_fmeasure: 0.8055555820465088; rouge1_precision: 0.8055555820465088; rouge1_recall: 0.8055555820465088; rouge2_fmeasure: 0.550000011920929; rouge2_precision: 0.550000011920929; rouge2_recall: 0.550000011920929; rougeL_fmeasure: 0.8055555820465088; rougeL_precision: 0.8055555820465088; rougeL_recall: 0.8055555820465088; rougeLsum_fmeasure: 0.8055555820465088; rougeLsum_precision: 0.8055555820465088; rougeLsum_recall: 0.8055555820465088 |
| reference | backend: torch; device: cpu; script_sha256: a9104988d3135dcafbfdf98316466cbda1d2e93ab06aec7b23b8b3f349d99270; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cpu; assertions: metric: ROUGE; tolerance: atol: 0.0; rtol: 0.0; values: rouge1_fmeasure: 0.8055555820465088; rouge1_precision: 0.8055555820465088; rouge1_recall: 0.8055555820465088; rouge2_fmeasure: 0.550000011920929; rouge2_precision: 0.550000011920929; rouge2_recall: 0.550000011920929; rougeL_fmeasure: 0.8055555820465088; rougeL_precision: 0.8055555820465088; rougeL_recall: 0.8055555820465088; rougeLsum_fmeasure: 0.8055555820465088; rougeLsum_precision: 0.8055555820465088; rougeLsum_recall: 0.8055555820465088 |
| comparison | atol: 0.0; rtol: 0.0; passed: True; values: name: rouge1_fmeasure; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge1_precision; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge1_recall; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge2_fmeasure; candidate: 0.550000011920929; reference: 0.550000011920929; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge2_precision; candidate: 0.550000011920929; reference: 0.550000011920929; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge2_recall; candidate: 0.550000011920929; reference: 0.550000011920929; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeL_fmeasure; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeL_precision; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeL_recall; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeLsum_fmeasure; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeLsum_precision; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeLsum_recall; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-text-perplexity-py-cpu"></a>

### official:example:examples/text/perplexity.py:cpu

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cpu |
| hardware | x86_64 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/text/perplexity.py |
| upstream_example | examples/text/perplexity.py |
| assertions | metric: Perplexity; tolerance: atol: 1e-05; rtol: 0.001; values: loss_exp: 227.28033447265625; shifted: 227.28021240234375; unshifted: 1929.9970703125 |
| reference | backend: torch; device: cpu; script_sha256: 8fd565239bd31f33098ab5872cfdfb2f3b385fe8902ba13f84693fa3c5f5e51a; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cpu; assertions: metric: Perplexity; tolerance: atol: 1e-05; rtol: 0.001; values: loss_exp: 227.27783203125; shifted: 227.27783203125; unshifted: 1929.9822998046875 |
| comparison | atol: 1e-05; rtol: 0.001; passed: True; values: name: loss_exp; candidate: 227.28033447265625; reference: 227.27783203125; abs_difference: 0.00250244140625; limit: 0.22728783203125003; passed: True, name: shifted; candidate: 227.28021240234375; reference: 227.27783203125; abs_difference: 0.00238037109375; limit: 0.22728783203125003; passed: True, name: unshifted; candidate: 1929.9970703125; reference: 1929.9822998046875; abs_difference: 0.0147705078125; limit: 1.9299922998046877; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-text-bertscore-py-cpu"></a>

### official:example:examples/text/bertscore.py:cpu

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cpu |
| hardware | x86_64 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/text/bertscore.py |
| upstream_example | examples/text/bertscore.py |
| assertions | metric: BERTScore; tolerance: atol: 1e-05; rtol: 0.001; values: candidate0_f1: 0.9253734350204468; candidate0_precision: 0.9250604510307312; candidate0_recall: 0.9256864786148071; candidate1_f1: 0.9144753217697144; candidate1_precision: 0.9164735674858093; candidate1_recall: 0.9124858379364014 |
| reference | backend: torch; device: cpu; script_sha256: d5963bdd6ea8719fa92a4244b308605d40c56fdeb31788422a4c0cad8458bfc4; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: BERTScore; tolerance: atol: 1e-05; rtol: 0.001; values: candidate0_f1: 0.9253734350204468; candidate0_precision: 0.9250606298446655; candidate0_recall: 0.9256864190101624; candidate1_f1: 0.9144755601882935; candidate1_precision: 0.9164738059043884; candidate1_recall: 0.9124859571456909 |
| comparison | atol: 1e-05; rtol: 0.001; passed: True; values: name: candidate0_f1; candidate: 0.9253734350204468; reference: 0.9253734350204468; abs_difference: 0.0; limit: 0.0009353734350204468; passed: True, name: candidate0_precision; candidate: 0.9250604510307312; reference: 0.9250606298446655; abs_difference: 1.7881393432617188e-07; limit: 0.0009350606298446656; passed: True, name: candidate0_recall; candidate: 0.9256864786148071; reference: 0.9256864190101624; abs_difference: 5.960464477539063e-08; limit: 0.0009356864190101624; passed: True, name: candidate1_f1; candidate: 0.9144753217697144; reference: 0.9144755601882935; abs_difference: 2.384185791015625e-07; limit: 0.0009244755601882936; passed: True, name: candidate1_precision; candidate: 0.9164735674858093; reference: 0.9164738059043884; abs_difference: 2.384185791015625e-07; limit: 0.0009264738059043885; passed: True, name: candidate1_recall; candidate: 0.9124858379364014; reference: 0.9124859571456909; abs_difference: 1.1920928955078125e-07; limit: 0.000922485957145691; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-image-clip-score-py-cpu"></a>

### official:example:examples/image/clip_score.py:cpu

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cpu |
| hardware | x86_64 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/image/clip_score.py |
| upstream_example | examples/image/clip_score.py |
| assertions | metric: CLIPScore; tolerance: atol: 0.5; rtol: 0.05; values: astronaut: 27.844268798828125; cat: 29.211416244506836; coffee: 29.94930076599121 |
| reference | backend: torch; device: cpu; script_sha256: 1bafcab33047fde6e2d013c89dda88a3f48dc9c8cf1df03d68f7a242e7fb064e; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: CLIPScore; tolerance: atol: 0.5; rtol: 0.05; values: astronaut: 27.158052444458008; cat: 29.122798919677734; coffee: 29.641584396362305 |
| comparison | atol: 0.5; rtol: 0.05; passed: True; values: name: astronaut; candidate: 27.844268798828125; reference: 27.158052444458008; abs_difference: 0.6862163543701172; limit: 1.8579026222229005; passed: True, name: cat; candidate: 29.211416244506836; reference: 29.122798919677734; abs_difference: 0.08861732482910156; limit: 1.9561399459838869; passed: True, name: coffee; candidate: 29.94930076599121; reference: 29.641584396362305; abs_difference: 0.30771636962890625; limit: 1.9820792198181154; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-image-spatial-correlation-coef-py-cpu"></a>

### official:example:examples/image/spatial_correlation_coef.py:cpu

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cpu |
| hardware | x86_64 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/image/spatial_correlation_coef.py |
| upstream_example | examples/image/spatial_correlation_coef.py |
| assertions | metric: SpatialCorrelationCoefficient; tolerance: atol: 1e-05; rtol: 0.001; values: identity: 0.1706390380859375; reconstruction: 0.14591339230537415 |
| reference | backend: torch; device: cpu; script_sha256: 808633d34cf64f6d6e88db5dadb5fa26eacfe857f670761e0ce617e80f833245; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cpu; assertions: metric: SpatialCorrelationCoefficient; tolerance: atol: 1e-05; rtol: 0.001; values: identity: 0.1706390380859375; reconstruction: 0.14591340720653534 |
| comparison | atol: 1e-05; rtol: 0.001; passed: True; values: name: identity; candidate: 0.1706390380859375; reference: 0.1706390380859375; abs_difference: 0.0; limit: 0.0001806390380859375; passed: True, name: reconstruction; candidate: 0.14591339230537415; reference: 0.14591340720653534; abs_difference: 1.4901161193847656e-08; limit: 0.00015591340720653535; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-audio-text-to-speech-py-cpu"></a>

### official:example:examples/audio/text_to_speech.py:cpu

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cpu |
| hardware | x86_64 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/audio/text_to_speech.py |
| upstream_example | examples/audio/text_to_speech.py |
| assertions | metric: SpeechT5+PESQ; tolerance: atol: 0.05; rtol: 0.02; values: speaker1: 1.1718928813934326; speaker2: 1.2645701169967651 |
| reference | backend: torch; device: cpu; script_sha256: 06145ae40b4de886e3757d732f68151af38906e428ce222efdaa48243b5578ec; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: SpeechT5+PESQ; tolerance: atol: 0.05; rtol: 0.02; values: speaker1: 1.2130765914916992; speaker2: 1.221278429031372 |
| comparison | atol: 0.05; rtol: 0.02; passed: True; values: name: speaker1; candidate: 1.1718928813934326; reference: 1.2130765914916992; abs_difference: 0.0411837100982666; limit: 0.07426153182983398; passed: True, name: speaker2; candidate: 1.2645701169967651; reference: 1.221278429031372; abs_difference: 0.043291687965393066; limit: 0.07442556858062745; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-audio-signal-to-noise-ratio-py-cpu"></a>

### official:example:examples/audio/signal_to_noise_ratio.py:cpu

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cpu |
| hardware | x86_64 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/audio/signal_to_noise_ratio.py |
| upstream_example | examples/audio/signal_to_noise_ratio.py |
| assertions | metric: SignalNoiseRatio; tolerance: atol: 1e-05; rtol: 1e-05; values: initial: 3.1910359859466553; reconstructed: 3.494884967803955 |
| reference | backend: torch; device: cpu; script_sha256: 06181684518d27914909b3d0555ec19e15c39b174e6bba07e54e7e654fbe9e8d; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cpu; assertions: metric: SignalNoiseRatio; tolerance: atol: 1e-05; rtol: 1e-05; values: initial: 3.1910362243652344; reconstructed: 3.494884490966797 |
| comparison | atol: 1e-05; rtol: 1e-05; passed: True; values: name: initial; candidate: 3.1910359859466553; reference: 3.1910362243652344; abs_difference: 2.384185791015625e-07; limit: 4.191036224365235e-05; passed: True, name: reconstructed; candidate: 3.494884967803955; reference: 3.494884490966797; abs_difference: 4.76837158203125e-07; limit: 4.494884490966797e-05; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-audio-pesq-py-cpu"></a>

### official:example:examples/audio/pesq.py:cpu

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cpu |
| hardware | x86_64 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/audio/pesq.py |
| upstream_example | examples/audio/pesq.py |
| assertions | metric: PerceptualEvaluationSpeechQuality; tolerance: atol: 0.0001; rtol: 0.0; values: enhanced: 3.0207300186157227; noisy: 3.0207316875457764 |
| reference | backend: torch; device: cpu; script_sha256: 4054ff355bbac77e928e7244c0c18400807602b70a6b00fb3868de3179c329b9; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cpu; assertions: metric: PerceptualEvaluationSpeechQuality; tolerance: atol: 0.0001; rtol: 0.0; values: enhanced: 3.0207300186157227; noisy: 3.0207316875457764 |
| comparison | atol: 0.0001; rtol: 0.0; passed: True; values: name: enhanced; candidate: 3.0207300186157227; reference: 3.0207300186157227; abs_difference: 0.0; limit: 0.0001; passed: True, name: noisy; candidate: 3.0207316875457764; reference: 3.0207316875457764; abs_difference: 0.0; limit: 0.0001; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-text-rouge-py-cuda"></a>

### official:example:examples/text/rouge.py:cuda

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cuda |
| hardware | NVIDIA GeForce RTX 4090 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/text/rouge.py |
| upstream_example | examples/text/rouge.py |
| assertions | metric: ROUGE; tolerance: atol: 0.0; rtol: 0.0; values: rouge1_fmeasure: 0.8055555820465088; rouge1_precision: 0.8055555820465088; rouge1_recall: 0.8055555820465088; rouge2_fmeasure: 0.550000011920929; rouge2_precision: 0.550000011920929; rouge2_recall: 0.550000011920929; rougeL_fmeasure: 0.8055555820465088; rougeL_precision: 0.8055555820465088; rougeL_recall: 0.8055555820465088; rougeLsum_fmeasure: 0.8055555820465088; rougeLsum_precision: 0.8055555820465088; rougeLsum_recall: 0.8055555820465088 |
| reference | backend: torch; device: cuda; script_sha256: a9104988d3135dcafbfdf98316466cbda1d2e93ab06aec7b23b8b3f349d99270; hardware: NVIDIA GeForce RTX 4090; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: ROUGE; tolerance: atol: 0.0; rtol: 0.0; values: rouge1_fmeasure: 0.8055555820465088; rouge1_precision: 0.8055555820465088; rouge1_recall: 0.8055555820465088; rouge2_fmeasure: 0.550000011920929; rouge2_precision: 0.550000011920929; rouge2_recall: 0.550000011920929; rougeL_fmeasure: 0.8055555820465088; rougeL_precision: 0.8055555820465088; rougeL_recall: 0.8055555820465088; rougeLsum_fmeasure: 0.8055555820465088; rougeLsum_precision: 0.8055555820465088; rougeLsum_recall: 0.8055555820465088 |
| comparison | atol: 0.0; rtol: 0.0; passed: True; values: name: rouge1_fmeasure; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge1_precision; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge1_recall; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge2_fmeasure; candidate: 0.550000011920929; reference: 0.550000011920929; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge2_precision; candidate: 0.550000011920929; reference: 0.550000011920929; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge2_recall; candidate: 0.550000011920929; reference: 0.550000011920929; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeL_fmeasure; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeL_precision; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeL_recall; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeLsum_fmeasure; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeLsum_precision; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeLsum_recall; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-text-perplexity-py-cuda"></a>

### official:example:examples/text/perplexity.py:cuda

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cuda |
| hardware | NVIDIA GeForce RTX 4090 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/text/perplexity.py |
| upstream_example | examples/text/perplexity.py |
| assertions | metric: Perplexity; tolerance: atol: 1e-05; rtol: 0.001; values: loss_exp: 227.2789306640625; shifted: 227.27871704101562; unshifted: 1929.9739990234375 |
| reference | backend: torch; device: cuda; script_sha256: 8fd565239bd31f33098ab5872cfdfb2f3b385fe8902ba13f84693fa3c5f5e51a; hardware: NVIDIA GeForce RTX 4090; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: Perplexity; tolerance: atol: 1e-05; rtol: 0.001; values: loss_exp: 227.27828979492188; shifted: 227.27838134765625; unshifted: 1929.9842529296875 |
| comparison | atol: 1e-05; rtol: 0.001; passed: True; values: name: loss_exp; candidate: 227.2789306640625; reference: 227.27828979492188; abs_difference: 0.000640869140625; limit: 0.22728828979492188; passed: True, name: shifted; candidate: 227.27871704101562; reference: 227.27838134765625; abs_difference: 0.000335693359375; limit: 0.22728838134765628; passed: True, name: unshifted; candidate: 1929.9739990234375; reference: 1929.9842529296875; abs_difference: 0.01025390625; limit: 1.9299942529296876; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-image-spatial-correlation-coef-py-cuda"></a>

### official:example:examples/image/spatial_correlation_coef.py:cuda

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cuda |
| hardware | NVIDIA GeForce RTX 4090 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/image/spatial_correlation_coef.py |
| upstream_example | examples/image/spatial_correlation_coef.py |
| assertions | metric: SpatialCorrelationCoefficient; tolerance: atol: 1e-05; rtol: 0.001; values: identity: 0.1706390380859375; reconstruction: 0.14591339230537415 |
| reference | backend: torch; device: cuda; script_sha256: 808633d34cf64f6d6e88db5dadb5fa26eacfe857f670761e0ce617e80f833245; hardware: NVIDIA GeForce RTX 4090; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: SpatialCorrelationCoefficient; tolerance: atol: 1e-05; rtol: 0.001; values: identity: 0.1706390380859375; reconstruction: 0.14591340720653534 |
| comparison | atol: 1e-05; rtol: 0.001; passed: True; values: name: identity; candidate: 0.1706390380859375; reference: 0.1706390380859375; abs_difference: 0.0; limit: 0.0001806390380859375; passed: True, name: reconstruction; candidate: 0.14591339230537415; reference: 0.14591340720653534; abs_difference: 1.4901161193847656e-08; limit: 0.00015591340720653535; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-audio-signal-to-noise-ratio-py-cuda"></a>

### official:example:examples/audio/signal_to_noise_ratio.py:cuda

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cuda |
| hardware | NVIDIA GeForce RTX 4090 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/audio/signal_to_noise_ratio.py |
| upstream_example | examples/audio/signal_to_noise_ratio.py |
| assertions | metric: SignalNoiseRatio; tolerance: atol: 1e-05; rtol: 1e-05; values: initial: 3.1910359859466553; reconstructed: 3.494884490966797 |
| reference | backend: torch; device: cuda; script_sha256: 06181684518d27914909b3d0555ec19e15c39b174e6bba07e54e7e654fbe9e8d; hardware: NVIDIA GeForce RTX 4090; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: SignalNoiseRatio; tolerance: atol: 1e-05; rtol: 1e-05; values: initial: 3.1910362243652344; reconstructed: 3.494884967803955 |
| comparison | atol: 1e-05; rtol: 1e-05; passed: True; values: name: initial; candidate: 3.1910359859466553; reference: 3.1910362243652344; abs_difference: 2.384185791015625e-07; limit: 4.191036224365235e-05; passed: True, name: reconstructed; candidate: 3.494884490966797; reference: 3.494884967803955; abs_difference: 4.76837158203125e-07; limit: 4.4948849678039554e-05; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-audio-pesq-py-cuda"></a>

### official:example:examples/audio/pesq.py:cuda

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cuda |
| hardware | NVIDIA GeForce RTX 4090 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/audio/pesq.py |
| upstream_example | examples/audio/pesq.py |
| assertions | metric: PerceptualEvaluationSpeechQuality; tolerance: atol: 0.0001; rtol: 0.0; values: enhanced: 3.0207300186157227; noisy: 3.0207316875457764 |
| reference | backend: torch; device: cuda; script_sha256: 4054ff355bbac77e928e7244c0c18400807602b70a6b00fb3868de3179c329b9; hardware: NVIDIA GeForce RTX 4090; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: PerceptualEvaluationSpeechQuality; tolerance: atol: 0.0001; rtol: 0.0; values: enhanced: 3.0207300186157227; noisy: 3.0207316875457764 |
| comparison | atol: 0.0001; rtol: 0.0; passed: True; values: name: enhanced; candidate: 3.0207300186157227; reference: 3.0207300186157227; abs_difference: 0.0; limit: 0.0001; passed: True, name: noisy; candidate: 3.0207316875457764; reference: 3.0207316875457764; abs_difference: 0.0; limit: 0.0001; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-image-clip-score-py-cuda"></a>

### official:example:examples/image/clip_score.py:cuda

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cuda |
| hardware | NVIDIA GeForce RTX 4090 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/image/clip_score.py |
| upstream_example | examples/image/clip_score.py |
| assertions | metric: CLIPScore; tolerance: atol: 0.5; rtol: 0.05; values: astronaut: 27.843338012695312; cat: 29.21063232421875; coffee: 29.949262619018555 |
| reference | backend: torch; device: cuda; script_sha256: 1bafcab33047fde6e2d013c89dda88a3f48dc9c8cf1df03d68f7a242e7fb064e; hardware: NVIDIA GeForce RTX 4090; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: CLIPScore; tolerance: atol: 0.5; rtol: 0.05; values: astronaut: 27.15804672241211; cat: 29.122798919677734; coffee: 29.641586303710938 |
| comparison | atol: 0.5; rtol: 0.05; passed: True; values: name: astronaut; candidate: 27.843338012695312; reference: 27.15804672241211; abs_difference: 0.6852912902832031; limit: 1.8579023361206055; passed: True, name: cat; candidate: 29.21063232421875; reference: 29.122798919677734; abs_difference: 0.08783340454101562; limit: 1.9561399459838869; passed: True, name: coffee; candidate: 29.949262619018555; reference: 29.641586303710938; abs_difference: 0.3076763153076172; limit: 1.982079315185547; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-test-tests-unittests-classification-test-accuracy-py-cpu"></a>

### official:test:tests/unittests/classification/test_accuracy.py:cpu

| Field | Recorded value |
|---|---|
| kind | — |
| backend | jittor |
| device | cpu |
| hardware | x86_64 |
| exit_code | 0 |
| collected_nodes | 32 |
| call_results | passed: 32 |
| selection | — |
| script | — |
| upstream_example | — |
| assertions | — |
| reference | — |
| comparison | — |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:

- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy[False-global--1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy[False-global--1-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy[False-global-None-input[single_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy[False-samplewise-None-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_functional[global--1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_functional[global--1-input[single_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_functional[global-None-input[single_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_functional[samplewise--1-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_half_cpu[dtype0-input[multi_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_half_cpu[dtype1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_half_cpu[dtype1-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-None-global--1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-None-samplewise--1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-macro-global-0-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-micro-global--1-input[single_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-weighted-global-None-input[single_dim-labels-missing_class]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy_functional[macro-global-None-input[single_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy_functional[micro-global-0-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy_functional[weighted-samplewise--1-input[multi_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy_half_cpu[dtype1-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[None-global--1-False-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[None-global-None-True-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[macro-global--1-True-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[micro-global--1-False-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[micro-global-None-True-input[single_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[weighted-global-None-False-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_functional[None-global--1-input[multi_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_functional[macro-global--1-input[single_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_functional[micro-global-None-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_functional[weighted-global-None-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_half_cpu[dtype1-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::test_accuracy_functional_raises_invalid_task`

<a id="execution-official-example-examples-text-rouge-py-ascend"></a>

### official:example:examples/text/rouge.py:ascend

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | ascend |
| hardware | Ascend 910B3 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/text/rouge.py |
| upstream_example | examples/text/rouge.py |
| assertions | metric: ROUGE; tolerance: atol: 0.0; rtol: 0.0; values: rouge1_fmeasure: 0.8055555820465088; rouge1_precision: 0.8055555820465088; rouge1_recall: 0.8055555820465088; rouge2_fmeasure: 0.550000011920929; rouge2_precision: 0.550000011920929; rouge2_recall: 0.550000011920929; rougeL_fmeasure: 0.8055555820465088; rougeL_precision: 0.8055555820465088; rougeL_recall: 0.8055555820465088; rougeLsum_fmeasure: 0.8055555820465088; rougeLsum_precision: 0.8055555820465088; rougeLsum_recall: 0.8055555820465088 |
| reference | backend: torch; device: ascend; script_sha256: a9104988d3135dcafbfdf98316466cbda1d2e93ab06aec7b23b8b3f349d99270; hardware: Ascend 910B3; versions: torchmetrics: 1.7.4; torch: 2.10.0+cpu; assertions: metric: ROUGE; tolerance: atol: 0.0; rtol: 0.0; values: rouge1_fmeasure: 0.8055555820465088; rouge1_precision: 0.8055555820465088; rouge1_recall: 0.8055555820465088; rouge2_fmeasure: 0.550000011920929; rouge2_precision: 0.550000011920929; rouge2_recall: 0.550000011920929; rougeL_fmeasure: 0.8055555820465088; rougeL_precision: 0.8055555820465088; rougeL_recall: 0.8055555820465088; rougeLsum_fmeasure: 0.8055555820465088; rougeLsum_precision: 0.8055555820465088; rougeLsum_recall: 0.8055555820465088 |
| comparison | atol: 0.0; rtol: 0.0; passed: True; values: name: rouge1_fmeasure; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge1_precision; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge1_recall; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge2_fmeasure; candidate: 0.550000011920929; reference: 0.550000011920929; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge2_precision; candidate: 0.550000011920929; reference: 0.550000011920929; abs_difference: 0.0; limit: 0.0; passed: True, name: rouge2_recall; candidate: 0.550000011920929; reference: 0.550000011920929; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeL_fmeasure; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeL_precision; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeL_recall; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeLsum_fmeasure; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeLsum_precision; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True, name: rougeLsum_recall; candidate: 0.8055555820465088; reference: 0.8055555820465088; abs_difference: 0.0; limit: 0.0; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-text-perplexity-py-ascend"></a>

### official:example:examples/text/perplexity.py:ascend

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | ascend |
| hardware | Ascend 910B3 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/text/perplexity.py |
| upstream_example | examples/text/perplexity.py |
| assertions | metric: Perplexity; tolerance: atol: 1e-05; rtol: 0.001; values: loss_exp: 227.2782745361328; shifted: 227.27838134765625; unshifted: 1929.9970703125 |
| reference | backend: torch; device: ascend; script_sha256: 8fd565239bd31f33098ab5872cfdfb2f3b385fe8902ba13f84693fa3c5f5e51a; hardware: Ascend 910B3; versions: torchmetrics: 1.7.4; torch: 2.10.0+cpu; assertions: metric: Perplexity; tolerance: atol: 1e-05; rtol: 0.001; values: loss_exp: 227.2782745361328; shifted: 227.2781524658203; unshifted: 1929.993408203125 |
| comparison | atol: 1e-05; rtol: 0.001; passed: True; values: name: loss_exp; candidate: 227.2782745361328; reference: 227.2782745361328; abs_difference: 0.0; limit: 0.22728827453613282; passed: True, name: shifted; candidate: 227.27838134765625; reference: 227.2781524658203; abs_difference: 0.0002288818359375; limit: 0.22728815246582032; passed: True, name: unshifted; candidate: 1929.9970703125; reference: 1929.993408203125; abs_difference: 0.003662109375; limit: 1.9300034082031252; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-image-clip-score-py-ascend"></a>

### official:example:examples/image/clip_score.py:ascend

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | ascend |
| hardware | Ascend 910B3 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/image/clip_score.py |
| upstream_example | examples/image/clip_score.py |
| assertions | metric: CLIPScore; tolerance: atol: 0.5; rtol: 0.05; values: astronaut: 27.158042907714844; cat: 29.122798919677734; coffee: 29.641586303710938 |
| reference | backend: torch; device: ascend; script_sha256: 1bafcab33047fde6e2d013c89dda88a3f48dc9c8cf1df03d68f7a242e7fb064e; hardware: Ascend 910B3; versions: torchmetrics: 1.7.4; torch: 2.10.0+cpu; assertions: metric: CLIPScore; tolerance: atol: 0.5; rtol: 0.05; values: astronaut: 27.150047302246094; cat: 29.216171264648438; coffee: 29.685894012451172 |
| comparison | atol: 0.5; rtol: 0.05; passed: True; values: name: astronaut; candidate: 27.158042907714844; reference: 27.150047302246094; abs_difference: 0.00799560546875; limit: 1.8575023651123048; passed: True, name: cat; candidate: 29.122798919677734; reference: 29.216171264648438; abs_difference: 0.09337234497070312; limit: 1.960808563232422; passed: True, name: coffee; candidate: 29.641586303710938; reference: 29.685894012451172; abs_difference: 0.044307708740234375; limit: 1.9842947006225586; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-audio-pesq-py-ascend"></a>

### official:example:examples/audio/pesq.py:ascend

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | ascend |
| hardware | Ascend 910B3 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/audio/pesq_ascend.py |
| upstream_example | examples/audio/pesq.py |
| assertions | metric: PerceptualEvaluationSpeechQuality; tolerance: atol: 0.0001; rtol: 0.0; values: enhanced: 3.020730495452881; noisy: 3.020731210708618 |
| reference | backend: torch; device: ascend; script_sha256: d7a898c60c63934fc5f2c7cecfe3633c576d4b681df4b54677ae1742b5e233e4; hardware: Ascend 910B3; versions: torchmetrics: 1.7.4; torch: 2.10.0+cpu; assertions: metric: PerceptualEvaluationSpeechQuality; tolerance: atol: 0.0001; rtol: 0.0; values: enhanced: 3.020730495452881; noisy: 3.020731210708618 |
| comparison | atol: 0.0001; rtol: 0.0; passed: True; values: name: enhanced; candidate: 3.020730495452881; reference: 3.020730495452881; abs_difference: 0.0; limit: 0.0001; passed: True, name: noisy; candidate: 3.020731210708618; reference: 3.020731210708618; abs_difference: 0.0; limit: 0.0001; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-audio-signal-to-noise-ratio-py-ascend"></a>

### official:example:examples/audio/signal_to_noise_ratio.py:ascend

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | ascend |
| hardware | Ascend 910B3 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/audio/signal_to_noise_ratio_ascend.py |
| upstream_example | examples/audio/signal_to_noise_ratio.py |
| assertions | metric: SignalNoiseRatio; tolerance: atol: 1e-05; rtol: 1e-05; values: initial: 3.1910362243652344; reconstructed: 3.494884967803955 |
| reference | backend: torch; device: ascend; script_sha256: 5827cf11def74a78841ea6c0be74ef29fd7915cefdfeb099c21042ee115dcbcc; hardware: Ascend 910B3; versions: torchmetrics: 1.7.4; torch: 2.10.0+cpu; assertions: metric: SignalNoiseRatio; tolerance: atol: 1e-05; rtol: 1e-05; values: initial: 3.1910362243652344; reconstructed: 3.494884967803955 |
| comparison | atol: 1e-05; rtol: 1e-05; passed: True; values: name: initial; candidate: 3.1910362243652344; reference: 3.1910362243652344; abs_difference: 0.0; limit: 4.191036224365235e-05; passed: True, name: reconstructed; candidate: 3.494884967803955; reference: 3.494884967803955; abs_difference: 0.0; limit: 4.4948849678039554e-05; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-image-spatial-correlation-coef-py-ascend"></a>

### official:example:examples/image/spatial_correlation_coef.py:ascend

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | ascend |
| hardware | Ascend 910B3 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/image/spatial_correlation_coef_ascend.py |
| upstream_example | examples/image/spatial_correlation_coef.py |
| assertions | metric: SpatialCorrelationCoefficient; tolerance: atol: 1e-05; rtol: 0.001; values: identity: 0.1706390380859375; reconstruction: 0.14591339230537415 |
| reference | backend: torch; device: ascend; script_sha256: bd2963bc75a6f4909375f66990c6a68010a8f68fe359925156b0d49542f9fc12; hardware: Ascend 910B3; versions: torchmetrics: 1.7.4; torch: 2.10.0+cpu; assertions: metric: SpatialCorrelationCoefficient; tolerance: atol: 1e-05; rtol: 0.001; values: identity: 0.1706390380859375; reconstruction: 0.14591339230537415 |
| comparison | atol: 1e-05; rtol: 0.001; passed: True; values: name: identity; candidate: 0.1706390380859375; reference: 0.1706390380859375; abs_difference: 0.0; limit: 0.0001806390380859375; passed: True, name: reconstruction; candidate: 0.14591339230537415; reference: 0.14591339230537415; abs_difference: 0.0; limit: 0.00015591339230537415; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-test-tests-unittests-bases-test-aggregation-py-ascend"></a>

### official:test:tests/unittests/bases/test_aggregation.py:ascend

| Field | Recorded value |
|---|---|
| kind | — |
| backend | jittor |
| device | ascend |
| hardware | Ascend 910B3 |
| exit_code | 0 |
| collected_nodes | 10 |
| call_results | passed: 10 |
| selection | — |
| script | — |
| upstream_example | — |
| assertions | — |
| reference | — |
| comparison | — |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:

- `tests/unittests/bases/test_aggregation.py::TestAggregation::test_aggreagation[False-WrappedMaxMetric-compare_max-values1-weights1]`
- `tests/unittests/bases/test_aggregation.py::TestAggregation::test_aggreagation[True-WrappedMinMetric-compare_min-values0-weights0]`
- `tests/unittests/bases/test_aggregation.py::TestAggregation::test_aggreagation[True-WrappedSumMetric-compare_sum-values2-weights2]`
- `tests/unittests/bases/test_aggregation.py::test_error_on_wrong_nan_strategy[MinMetric]`
- `tests/unittests/bases/test_aggregation.py::test_nan_error[CatMetric-error-value0]`
- `tests/unittests/bases/test_aggregation.py::test_nan_error[MinMetric-error-value0]`
- `tests/unittests/bases/test_aggregation.py::test_nan_error[SumMetric-error-value0]`
- `tests/unittests/bases/test_aggregation.py::test_nan_expected[MeanMetric-disable-value20-expected20]`
- `tests/unittests/bases/test_aggregation.py::test_nan_expected[MinMetric-disable-value4-expected4]`
- `tests/unittests/bases/test_aggregation.py::test_nan_expected[SumMetric-ignore-value12-12.0]`

<a id="execution-official-example-examples-text-bertscore-py-cuda"></a>

### official:example:examples/text/bertscore.py:cuda

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cuda |
| hardware | NVIDIA GeForce RTX 4090 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/text/bertscore.py |
| upstream_example | examples/text/bertscore.py |
| assertions | metric: BERTScore; tolerance: atol: 1e-05; rtol: 0.001; values: candidate0_f1: 0.9253734350204468; candidate0_precision: 0.9250604510307312; candidate0_recall: 0.9256864786148071; candidate1_f1: 0.9144753217697144; candidate1_precision: 0.9164736270904541; candidate1_recall: 0.9124857783317566 |
| reference | backend: torch; device: cuda; script_sha256: d5963bdd6ea8719fa92a4244b308605d40c56fdeb31788422a4c0cad8458bfc4; hardware: NVIDIA GeForce RTX 4090; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: BERTScore; tolerance: atol: 1e-05; rtol: 0.001; values: candidate0_f1: 0.9253734350204468; candidate0_precision: 0.925060510635376; candidate0_recall: 0.9256864190101624; candidate1_f1: 0.9144754409790039; candidate1_precision: 0.9164736866950989; candidate1_recall: 0.9124858975410461 |
| comparison | atol: 1e-05; rtol: 0.001; passed: True; values: name: candidate0_f1; candidate: 0.9253734350204468; reference: 0.9253734350204468; abs_difference: 0.0; limit: 0.0009353734350204468; passed: True, name: candidate0_precision; candidate: 0.9250604510307312; reference: 0.925060510635376; abs_difference: 5.960464477539063e-08; limit: 0.000935060510635376; passed: True, name: candidate0_recall; candidate: 0.9256864786148071; reference: 0.9256864190101624; abs_difference: 5.960464477539063e-08; limit: 0.0009356864190101624; passed: True, name: candidate1_f1; candidate: 0.9144753217697144; reference: 0.9144754409790039; abs_difference: 1.1920928955078125e-07; limit: 0.000924475440979004; passed: True, name: candidate1_precision; candidate: 0.9164736270904541; reference: 0.9164736866950989; abs_difference: 5.960464477539063e-08; limit: 0.0009264736866950989; passed: True, name: candidate1_recall; candidate: 0.9124857783317566; reference: 0.9124858975410461; abs_difference: 1.1920928955078125e-07; limit: 0.0009224858975410462; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-example-examples-audio-text-to-speech-py-cuda"></a>

### official:example:examples/audio/text_to_speech.py:cuda

| Field | Recorded value |
|---|---|
| kind | example |
| backend | jittor |
| device | cuda |
| hardware | NVIDIA GeForce RTX 4090 |
| exit_code | 0 |
| collected_nodes | 0 |
| call_results |  |
| selection | — |
| script | examples/audio/text_to_speech.py |
| upstream_example | examples/audio/text_to_speech.py |
| assertions | metric: SpeechT5+PESQ; tolerance: atol: 0.05; rtol: 0.02; values: speaker1: 1.213094711303711; speaker2: 1.264561414718628 |
| reference | backend: torch; device: cuda; script_sha256: 06145ae40b4de886e3757d732f68151af38906e428ce222efdaa48243b5578ec; hardware: NVIDIA GeForce RTX 4090; versions: torchmetrics: 1.7.4; torch: 2.6.0+cu124; assertions: metric: SpeechT5+PESQ; tolerance: atol: 0.05; rtol: 0.02; values: speaker1: 1.213047742843628; speaker2: 1.2645491361618042 |
| comparison | atol: 0.05; rtol: 0.02; passed: True; values: name: speaker1; candidate: 1.213094711303711; reference: 1.213047742843628; abs_difference: 4.696846008300781e-05; limit: 0.07426095485687256; passed: True, name: speaker2; candidate: 1.264561414718628; reference: 1.2645491361618042; abs_difference: 1.2278556823730469e-05; limit: 0.07529098272323609; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:


<a id="execution-official-test-tests-unittests-classification-test-accuracy-py-cuda"></a>

### official:test:tests/unittests/classification/test_accuracy.py:cuda

| Field | Recorded value |
|---|---|
| kind | — |
| backend | jittor |
| device | cuda |
| hardware | NVIDIA GeForce RTX 4090 |
| exit_code | 0 |
| collected_nodes | 32 |
| call_results | passed: 32 |
| selection | — |
| script | — |
| upstream_example | — |
| assertions | — |
| reference | — |
| comparison | — |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | dca98cfee99d234ef36954db89c20c2c7980e6f1 |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:

- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy[False-global--1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy[False-global--1-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy[False-global-None-input[single_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy[False-samplewise-None-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_functional[global--1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_functional[global--1-input[single_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_functional[global-None-input[single_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_functional[samplewise--1-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_half_gpu[dtype0-input[multi_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_half_gpu[dtype1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestBinaryAccuracy::test_binary_accuracy_half_gpu[dtype1-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-None-global--1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-None-samplewise--1-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-macro-global-0-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-micro-global--1-input[single_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy[False-weighted-global-None-input[single_dim-labels-missing_class]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy_functional[macro-global-None-input[single_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy_functional[micro-global-0-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy_functional[weighted-samplewise--1-input[multi_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestMulticlassAccuracy::test_multiclass_accuracy_half_gpu[dtype1-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[None-global--1-False-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[None-global-None-True-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[macro-global--1-True-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[micro-global--1-False-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[micro-global-None-True-input[single_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy[weighted-global-None-False-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_functional[None-global--1-input[multi_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_functional[macro-global--1-input[single_dim-logits]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_functional[micro-global-None-input[multi_dim-labels]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_functional[weighted-global-None-input[multi_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::TestMultilabelAccuracy::test_multilabel_accuracy_half_gpu[dtype1-input[single_dim-probs]]`
- `tests/unittests/classification/test_accuracy.py::test_accuracy_functional_raises_invalid_task`
