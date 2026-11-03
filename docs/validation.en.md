# Validation records

[中文](validation.md) · [English](validation.en.md)

Tasks are ordered by recommended implementation priority; start from the top. Representative configurations and results by task and device.

[Support matrix](support.en.md) · [Testing](testing.en.md)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-text-rouge-py"></a>

## ROUGE text-generation evaluation

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/text/rouge.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/text/rouge.py; selection: script: examples/text/rouge.py; upstream_example: examples/text/rouge.py; metrics: ROUGE; reference: native torch cpu; test_nodes: examples/text/rouge.py; hardware: x86_64 | Partially verified | [Execution summary](#execution-official-example-examples-text-rouge-py-cpu) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-text-perplexity-py"></a>

## Language-model perplexity

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/text/perplexity.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/text/perplexity.py; selection: script: examples/text/perplexity.py; upstream_example: examples/text/perplexity.py; metrics: Perplexity; reference: native torch cpu; test_nodes: examples/text/perplexity.py; hardware: x86_64 | Partially verified | [Execution summary](#execution-official-example-examples-text-perplexity-py-cpu) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-text-bertscore-py"></a>

## BERTScore semantic similarity

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/text/bertscore.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/text/bertscore.py; selection: script: examples/text/bertscore.py; upstream_example: examples/text/bertscore.py; metrics: BERTScore; reference: native torch cpu; test_nodes: examples/text/bertscore.py; hardware: x86_64 | Partially verified | [Execution summary](#execution-official-example-examples-text-bertscore-py-cpu) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-image-clip-score-py"></a>

## CLIP image-text alignment

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/image/clip_score.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/image/clip_score.py; selection: script: examples/image/clip_score.py; upstream_example: examples/image/clip_score.py; metrics: CLIPScore; reference: native torch cpu; test_nodes: examples/image/clip_score.py; hardware: x86_64 | Partially verified | [Execution summary](#execution-official-example-examples-image-clip-score-py-cpu) | CPU pass rebuilds non-persistent position buffers left uninitialized by the shim (no Jittor PR filed); other devices unverified. |
| NVIDIA / CUDA | official:example:examples/image/clip_score.py; Selection not recorded | Unverified | — | CPU pass rebuilds non-persistent position buffers left uninitialized by the shim (no Jittor PR filed); other devices unverified. |
| AMD / ROCm | official:example:examples/image/clip_score.py; Selection not recorded | Unverified | — | CPU pass rebuilds non-persistent position buffers left uninitialized by the shim (no Jittor PR filed); other devices unverified. |
| Ascend | official:example:examples/image/clip_score.py; Selection not recorded | Unverified | — | CPU pass rebuilds non-persistent position buffers left uninitialized by the shim (no Jittor PR filed); other devices unverified. |

<a id="examples-image-spatial-correlation-coef-py"></a>

## Image spatial correlation

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/image/spatial_correlation_coef.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/image/spatial_correlation_coef.py; selection: script: examples/image/spatial_correlation_coef.py; upstream_example: examples/image/spatial_correlation_coef.py; metrics: SpatialCorrelationCoefficient; reference: native torch cpu; test_nodes: examples/image/spatial_correlation_coef.py; hardware: x86_64 | Partially verified | [Execution summary](#execution-official-example-examples-image-spatial-correlation-coef-py-cpu) | CPU pass depends on Jittor/jittor#18066 (module-level torch.mean with a dim list), open and assumed to merge; other devices unverified. |
| NVIDIA / CUDA | official:example:examples/image/spatial_correlation_coef.py; Selection not recorded | Unverified | — | CPU pass depends on Jittor/jittor#18066 (module-level torch.mean with a dim list), open and assumed to merge; other devices unverified. |
| AMD / ROCm | official:example:examples/image/spatial_correlation_coef.py; Selection not recorded | Unverified | — | CPU pass depends on Jittor/jittor#18066 (module-level torch.mean with a dim list), open and assumed to merge; other devices unverified. |
| Ascend | official:example:examples/image/spatial_correlation_coef.py; Selection not recorded | Unverified | — | CPU pass depends on Jittor/jittor#18066 (module-level torch.mean with a dim list), open and assumed to merge; other devices unverified. |

<a id="examples-audio-signal-to-noise-ratio-py"></a>

## Audio signal-to-noise ratio

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/audio/signal_to_noise_ratio.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/audio/signal_to_noise_ratio.py; selection: script: examples/audio/signal_to_noise_ratio.py; upstream_example: examples/audio/signal_to_noise_ratio.py; metrics: SignalNoiseRatio; reference: native torch cpu; test_nodes: examples/audio/signal_to_noise_ratio.py; hardware: x86_64 | Partially verified | [Execution summary](#execution-official-example-examples-audio-signal-to-noise-ratio-py-cpu) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-audio-pesq-py"></a>

## PESQ speech quality

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/audio/pesq.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/audio/pesq.py; selection: script: examples/audio/pesq.py; upstream_example: examples/audio/pesq.py; metrics: PerceptualEvaluationSpeechQuality; reference: native torch cpu; test_nodes: examples/audio/pesq.py; hardware: x86_64 | Partially verified | [Execution summary](#execution-official-example-examples-audio-pesq-py-cpu) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-audio-text-to-speech-py"></a>

## Text-to-speech evaluation

[Official example](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/audio/text_to_speech.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | official:example:examples/audio/text_to_speech.py; selection: script: examples/audio/text_to_speech.py; upstream_example: examples/audio/text_to_speech.py; metrics: SpeechT5+PESQ; reference: native torch cpu; test_nodes: examples/audio/text_to_speech.py; hardware: x86_64 | Partially verified | [Execution summary](#execution-official-example-examples-audio-text-to-speech-py-cpu) | CPU pass depends on Jittor/jittor#18067 (torch.bernoulli with p=) and rebuilds non-persistent position buffers left uninitialized by the shim; PR open and assumed to merge; other devices unverified. |
| NVIDIA / CUDA | official:example:examples/audio/text_to_speech.py; Selection not recorded | Unverified | — | CPU pass depends on Jittor/jittor#18067 (torch.bernoulli with p=) and rebuilds non-persistent position buffers left uninitialized by the shim; PR open and assumed to merge; other devices unverified. |
| AMD / ROCm | official:example:examples/audio/text_to_speech.py; Selection not recorded | Unverified | — | CPU pass depends on Jittor/jittor#18067 (torch.bernoulli with p=) and rebuilds non-persistent position buffers left uninitialized by the shim; PR open and assumed to merge; other devices unverified. |
| Ascend | official:example:examples/audio/text_to_speech.py; Selection not recorded | Unverified | — | CPU pass depends on Jittor/jittor#18067 (torch.bernoulli with p=) and rebuilds non-persistent position buffers left uninitialized by the shim; PR open and assumed to merge; other devices unverified. |

<a id="execution-results"></a>

## Execution summaries

Host contracts: 132 passed, 0 skipped.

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
| framework_source_commit | 0a23c2410cf3571e15200466b4caf4019f90d8cf |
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
| framework_source_commit | 0a23c2410cf3571e15200466b4caf4019f90d8cf |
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
| reference | backend: torch; device: cpu; script_sha256: c782dd75a36f628256a7ec2535a49552bf80631cfda159533f5b86785150f46a; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cpu; assertions: metric: BERTScore; tolerance: atol: 1e-05; rtol: 0.001; values: candidate0_f1: 0.9253734350204468; candidate0_precision: 0.9250606298446655; candidate0_recall: 0.9256864190101624; candidate1_f1: 0.9144755601882935; candidate1_precision: 0.9164738059043884; candidate1_recall: 0.9124859571456909 |
| comparison | atol: 1e-05; rtol: 0.001; passed: True; values: name: candidate0_f1; candidate: 0.9253734350204468; reference: 0.9253734350204468; abs_difference: 0.0; limit: 0.0009353734350204468; passed: True, name: candidate0_precision; candidate: 0.9250604510307312; reference: 0.9250606298446655; abs_difference: 1.7881393432617188e-07; limit: 0.0009350606298446656; passed: True, name: candidate0_recall; candidate: 0.9256864786148071; reference: 0.9256864190101624; abs_difference: 5.960464477539063e-08; limit: 0.0009356864190101624; passed: True, name: candidate1_f1; candidate: 0.9144753217697144; reference: 0.9144755601882935; abs_difference: 2.384185791015625e-07; limit: 0.0009244755601882936; passed: True, name: candidate1_precision; candidate: 0.9164735674858093; reference: 0.9164738059043884; abs_difference: 2.384185791015625e-07; limit: 0.0009264738059043885; passed: True, name: candidate1_recall; candidate: 0.9124858379364014; reference: 0.9124859571456909; abs_difference: 1.1920928955078125e-07; limit: 0.000922485957145691; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | 0a23c2410cf3571e15200466b4caf4019f90d8cf |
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
| framework_source_commit | 0a23c2410cf3571e15200466b4caf4019f90d8cf |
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
| framework_source_commit | 0a23c2410cf3571e15200466b4caf4019f90d8cf |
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
| framework_source_commit | 0a23c2410cf3571e15200466b4caf4019f90d8cf |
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
| reference | backend: torch; device: cpu; script_sha256: 5f5a588b52277b45ef7f93bf79d7fab6f6a387bdf8d5c3e992c3bf29d90b3379; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cpu; assertions: metric: CLIPScore; tolerance: atol: 0.5; rtol: 0.05; values: astronaut: 27.158052444458008; cat: 29.122798919677734; coffee: 29.641584396362305 |
| comparison | atol: 0.5; rtol: 0.05; passed: True; values: name: astronaut; candidate: 27.844268798828125; reference: 27.158052444458008; abs_difference: 0.6862163543701172; limit: 1.8579026222229005; passed: True, name: cat; candidate: 29.211416244506836; reference: 29.122798919677734; abs_difference: 0.08861732482910156; limit: 1.9561399459838869; passed: True, name: coffee; candidate: 29.94930076599121; reference: 29.641584396362305; abs_difference: 0.30771636962890625; limit: 1.9820792198181154; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | 0a23c2410cf3571e15200466b4caf4019f90d8cf |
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
| reference | backend: torch; device: cpu; script_sha256: 161185f9d33114752df12b86b1033a34c238edd8141c80ce8e7e1b2af63f9d52; hardware: x86_64; versions: torchmetrics: 1.7.4; torch: 2.6.0+cpu; assertions: metric: SpeechT5+PESQ; tolerance: atol: 0.05; rtol: 0.02; values: speaker1: 1.2130765914916992; speaker2: 1.221278429031372 |
| comparison | atol: 0.05; rtol: 0.02; passed: True; values: name: speaker1; candidate: 1.1718928813934326; reference: 1.2130765914916992; abs_difference: 0.0411837100982666; limit: 0.07426153182983398; passed: True, name: speaker2; candidate: 1.2645701169967651; reference: 1.221278429031372; abs_difference: 0.043291687965393066; limit: 0.07442556858062745; passed: True |
| versions | torchmetrics: 1.7.4; torch: 2.0.2; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-torchmetrics: 2.0.0.dev1 |
| upstream_commit | 986eb900b8bc660ff8174c95ec8f702e0e5cb6ca |
| framework_source_commit | 0a23c2410cf3571e15200466b4caf4019f90d8cf |
| fallback_before | 0 |
| fallback_after | 0 |
| placement_scope | Probe/workload and parent fallback counters; not all official tests or subprocesses. |
| command | — |
| error | — |

Original selected nodes:
