# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Host: 47 passed, 0 skipped. Controlled fixtures, package/import boundaries and tool negative tests only; no numerical or device acceptance.

Official candidate records: 0; recorded node executions: 0. Counts retain each record’s original scope, not L2/L3 acceptance.

Run `python tools/run_host_tests.py`; use [testing and reproduction commands](testing.en.md) for official executions and their limits.

## Acceptance criteria and status meanings

**Unverified** means matching evidence is absent or does not reach the required depth; it does not mean unsupported. **Failure** means an executed check violated its stated assertion. **Blocked** means a prerequisite prevented execution. **Not applicable** requires a scenario-specific reason (for example, no backward requirement for a pure inference claim). These definitions do not add achieved levels or new stored statuses.

| Depth | Required evidence |
|---|---|
| Host | Tool, fixture, metadata and package contracts only; no numerical or device acceptance. |
| L1: execution | The actual official API completes without errors on the claimed device. Import/collection alone is insufficient; successful execution does not establish numerical agreement. |
| L2: numerical agreement | An independent native PyTorch reference uses the same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss as applicable; metrics require outputs and accumulated state. Differentiable/training claims also compare all relevant input and parameter gradients, including matching None/zero/NaN/Inf semantics. Declare per-dtype atol/rtol; agreement need not be bitwise equality. Inference-only backward may be not applicable with a reason. |
| L3: training | L2 plus multi-step loss, parameter and optimizer-state trajectories; include save/reload continuation wherever claimed. A single forward/backward or decreasing loss alone is insufficient. |
| L4: performance | Correctness at the required depth plus realistic workload sizes, synchronized warm measurements, peak memory, independent baselines and declared acceptance thresholds. Merely recording timings is insufficient. |

**Device placement and zero fallback are mandatory at every applicable level**, not a final badge. Compare CPU with native CPU; CUDA, ROCm and Ascend each need separate evidence on exact recorded hardware. A parent-process device probe cannot prove every node or subprocess placement. Host-only checks cannot claim any device level.

`bounded_pass` means only the recorded nodes passed their official assertions. It is not automatically L2/L3, full model-family coverage or support for every configuration. Existing evidence keeps its original scope; the criteria above do not upgrade past results.

## Adapter and tool contract checks

These local scenarios are not the full upstream capability inventory.

| Scenario | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| Classification accuracy | Unverified | Unverified | Unverified | Unverified |
| Precision/recall/F1 | Unverified | Unverified | Unverified | Unverified |
| Regression errors | Unverified | Unverified | Unverified | Unverified |
| Streaming aggregation | Unverified | Unverified | Unverified | Unverified |
| Distributed metrics | Unverified | Unverified | Unverified | Unverified |
| Audio/image/text metrics | Unverified | Unverified | Unverified | Unverified |

## Official capability inventory

19 groups / 261 source-backed review entries. Counts overlap and are not a support percentage or an exhaustive behavioral specification.

Official registries (where available), guides and test modules are separate discovery dimensions. A pending row means no Jittor acceptance; it does not mean upstream lacks that feature. Expand each group for the complete inventory and source links.

| Group / entries | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| aggregation (7) | 0 bounded / 7 entries | 0 bounded / 7 entries | 0 bounded / 7 entries | 0 bounded / 7 entries |
| audio (24) | 0 bounded / 24 entries | 0 bounded / 24 entries | 0 bounded / 24 entries | 0 bounded / 24 entries |
| bases (7) | 0 bounded / 7 entries | 0 bounded / 7 entries | 0 bounded / 7 entries | 0 bounded / 7 entries |
| classification (41) | 0 bounded / 41 entries | 0 bounded / 41 entries | 0 bounded / 41 entries | 0 bounded / 41 entries |
| clustering (15) | 0 bounded / 15 entries | 0 bounded / 15 entries | 0 bounded / 15 entries | 0 bounded / 15 entries |
| detection (9) | 0 bounded / 9 entries | 0 bounded / 9 entries | 0 bounded / 9 entries | 0 bounded / 9 entries |
| image (44) | 0 bounded / 44 entries | 0 bounded / 44 entries | 0 bounded / 44 entries | 0 bounded / 44 entries |
| integrations (1) | 0 bounded / 1 entries | 0 bounded / 1 entries | 0 bounded / 1 entries | 0 bounded / 1 entries |
| multimodal (2) | 0 bounded / 2 entries | 0 bounded / 2 entries | 0 bounded / 2 entries | 0 bounded / 2 entries |
| nominal (8) | 0 bounded / 8 entries | 0 bounded / 8 entries | 0 bounded / 8 entries | 0 bounded / 8 entries |
| pages (5) | 0 bounded / 5 entries | 0 bounded / 5 entries | 0 bounded / 5 entries | 0 bounded / 5 entries |
| pairwise (6) | 0 bounded / 6 entries | 0 bounded / 6 entries | 0 bounded / 6 entries | 0 bounded / 6 entries |
| regression (28) | 0 bounded / 28 entries | 0 bounded / 28 entries | 0 bounded / 28 entries | 0 bounded / 28 entries |
| retrieval (12) | 0 bounded / 12 entries | 0 bounded / 12 entries | 0 bounded / 12 entries | 0 bounded / 12 entries |
| segmentation (6) | 0 bounded / 6 entries | 0 bounded / 6 entries | 0 bounded / 6 entries | 0 bounded / 6 entries |
| shape (1) | 0 bounded / 1 entries | 0 bounded / 1 entries | 0 bounded / 1 entries | 0 bounded / 1 entries |
| text (28) | 0 bounded / 28 entries | 0 bounded / 28 entries | 0 bounded / 28 entries | 0 bounded / 28 entries |
| utilities (2) | 0 bounded / 2 entries | 0 bounded / 2 entries | 0 bounded / 2 entries | 0 bounded / 2 entries |
| wrappers (15) | 0 bounded / 15 entries | 0 bounded / 15 entries | 0 bounded / 15 entries | 0 bounded / 15 entries |

<details>
<summary>aggregation (7)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [cat](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/cat.rst) | Unverified | Unverified | Unverified | Unverified |
| [max](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/max.rst) | Unverified | Unverified | Unverified | Unverified |
| [mean](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/mean.rst) | Unverified | Unverified | Unverified | Unverified |
| [min](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/min.rst) | Unverified | Unverified | Unverified | Unverified |
| [running_mean](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/running_mean.rst) | Unverified | Unverified | Unverified | Unverified |
| [running_sum](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/running_sum.rst) | Unverified | Unverified | Unverified | Unverified |
| [sum](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/sum.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>audio (24)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [c_si_snr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_c_si_snr.py) | Unverified | Unverified | Unverified | Unverified |
| [complex_scale_invariant_signal_noise_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/complex_scale_invariant_signal_noise_ratio.rst) | Unverified | Unverified | Unverified | Unverified |
| [deep_noise_suppression_mean_opinion_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/deep_noise_suppression_mean_opinion_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [dnsmos](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_dnsmos.py) | Unverified | Unverified | Unverified | Unverified |
| [nisqa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_nisqa.py) | Unverified | Unverified | Unverified | Unverified |
| [non_intrusive_speech_quality_assessment](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/non_intrusive_speech_quality_assessment.rst) | Unverified | Unverified | Unverified | Unverified |
| [perceptual_evaluation_speech_quality](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/perceptual_evaluation_speech_quality.rst) | Unverified | Unverified | Unverified | Unverified |
| [permutation_invariant_training](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/permutation_invariant_training.rst) | Unverified | Unverified | Unverified | Unverified |
| [pesq](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_pesq.py) | Unverified | Unverified | Unverified | Unverified |
| [pit](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_pit.py) | Unverified | Unverified | Unverified | Unverified |
| [sa_sdr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_sa_sdr.py) | Unverified | Unverified | Unverified | Unverified |
| [scale_invariant_signal_distortion_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/scale_invariant_signal_distortion_ratio.rst) | Unverified | Unverified | Unverified | Unverified |
| [scale_invariant_signal_noise_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/scale_invariant_signal_noise_ratio.rst) | Unverified | Unverified | Unverified | Unverified |
| [sdr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_sdr.py) | Unverified | Unverified | Unverified | Unverified |
| [short_time_objective_intelligibility](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/short_time_objective_intelligibility.rst) | Unverified | Unverified | Unverified | Unverified |
| [si_sdr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_si_sdr.py) | Unverified | Unverified | Unverified | Unverified |
| [si_snr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_si_snr.py) | Unverified | Unverified | Unverified | Unverified |
| [signal_distortion_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/signal_distortion_ratio.rst) | Unverified | Unverified | Unverified | Unverified |
| [signal_noise_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/signal_noise_ratio.rst) | Unverified | Unverified | Unverified | Unverified |
| [snr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_snr.py) | Unverified | Unverified | Unverified | Unverified |
| [source_aggregated_signal_distortion_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/source_aggregated_signal_distortion_ratio.rst) | Unverified | Unverified | Unverified | Unverified |
| [speech_reverberation_modulation_energy_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/speech_reverberation_modulation_energy_ratio.rst) | Unverified | Unverified | Unverified | Unverified |
| [srmr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_srmr.py) | Unverified | Unverified | Unverified | Unverified |
| [stoi](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_stoi.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>bases (7)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [aggregation](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_aggregation.py) | Unverified | Unverified | Unverified | Unverified |
| [collections](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_collections.py) | Unverified | Unverified | Unverified | Unverified |
| [composition](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_composition.py) | Unverified | Unverified | Unverified | Unverified |
| [ddp](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_ddp.py) | Unverified | Unverified | Unverified | Unverified |
| [hashing](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_hashing.py) | Unverified | Unverified | Unverified | Unverified |
| [metric](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_metric.py) | Unverified | Unverified | Unverified | Unverified |
| [saving_loading](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_saving_loading.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>classification (41)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [accuracy](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/accuracy.rst) | Unverified | Unverified | Unverified | Unverified |
| [auc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_auc.py) | Unverified | Unverified | Unverified | Unverified |
| [auroc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/auroc.rst) | Unverified | Unverified | Unverified | Unverified |
| [average_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/average_precision.rst) | Unverified | Unverified | Unverified | Unverified |
| [calibration_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/calibration_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [cohen_kappa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/cohen_kappa.rst) | Unverified | Unverified | Unverified | Unverified |
| [confusion_matrix](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/confusion_matrix.rst) | Unverified | Unverified | Unverified | Unverified |
| [coverage_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/coverage_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [eer](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/eer.rst) | Unverified | Unverified | Unverified | Unverified |
| [exact_match](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/exact_match.rst) | Unverified | Unverified | Unverified | Unverified |
| [f1_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/f1_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [f_beta](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_f_beta.py) | Unverified | Unverified | Unverified | Unverified |
| [fbeta_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/fbeta_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [group_fairness](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/group_fairness.rst) | Unverified | Unverified | Unverified | Unverified |
| [hamming_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/hamming_distance.rst) | Unverified | Unverified | Unverified | Unverified |
| [hinge](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_hinge.py) | Unverified | Unverified | Unverified | Unverified |
| [hinge_loss](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/hinge_loss.rst) | Unverified | Unverified | Unverified | Unverified |
| [jaccard](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_jaccard.py) | Unverified | Unverified | Unverified | Unverified |
| [jaccard_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/jaccard_index.rst) | Unverified | Unverified | Unverified | Unverified |
| [label_ranking_average_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/label_ranking_average_precision.rst) | Unverified | Unverified | Unverified | Unverified |
| [label_ranking_loss](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/label_ranking_loss.rst) | Unverified | Unverified | Unverified | Unverified |
| [logauc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/logauc.rst) | Unverified | Unverified | Unverified | Unverified |
| [matthews_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/matthews_corr_coef.rst) | Unverified | Unverified | Unverified | Unverified |
| [matthews_corrcoef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_matthews_corrcoef.py) | Unverified | Unverified | Unverified | Unverified |
| [negative_predictive_value](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/negative_predictive_value.rst) | Unverified | Unverified | Unverified | Unverified |
| [precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/precision.rst) | Unverified | Unverified | Unverified | Unverified |
| [precision_at_fixed_recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/precision_at_fixed_recall.rst) | Unverified | Unverified | Unverified | Unverified |
| [precision_fixed_recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_precision_fixed_recall.py) | Unverified | Unverified | Unverified | Unverified |
| [precision_recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_precision_recall.py) | Unverified | Unverified | Unverified | Unverified |
| [precision_recall_curve](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/precision_recall_curve.rst) | Unverified | Unverified | Unverified | Unverified |
| [ranking](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_ranking.py) | Unverified | Unverified | Unverified | Unverified |
| [recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/recall.rst) | Unverified | Unverified | Unverified | Unverified |
| [recall_at_fixed_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/recall_at_fixed_precision.rst) | Unverified | Unverified | Unverified | Unverified |
| [recall_fixed_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_recall_fixed_precision.py) | Unverified | Unverified | Unverified | Unverified |
| [roc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/roc.rst) | Unverified | Unverified | Unverified | Unverified |
| [sensitivity_at_specificity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/sensitivity_at_specificity.rst) | Unverified | Unverified | Unverified | Unverified |
| [sensitivity_specificity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_sensitivity_specificity.py) | Unverified | Unverified | Unverified | Unverified |
| [specificity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/specificity.rst) | Unverified | Unverified | Unverified | Unverified |
| [specificity_at_sensitivity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/specificity_at_sensitivity.rst) | Unverified | Unverified | Unverified | Unverified |
| [specificity_sensitivity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_specificity_sensitivity.py) | Unverified | Unverified | Unverified | Unverified |
| [stat_scores](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/stat_scores.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>clustering (15)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [adjusted_mutual_info_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/adjusted_mutual_info_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [adjusted_rand_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/adjusted_rand_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [calinski_harabasz_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/calinski_harabasz_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [cluster_accuracy](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/cluster_accuracy.rst) | Unverified | Unverified | Unverified | Unverified |
| [completeness_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/completeness_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [davies_bouldin_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/davies_bouldin_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [dunn_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/dunn_index.rst) | Unverified | Unverified | Unverified | Unverified |
| [fowlkes_mallows_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/fowlkes_mallows_index.rst) | Unverified | Unverified | Unverified | Unverified |
| [homogeneity_completeness_v_measure](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_homogeneity_completeness_v_measure.py) | Unverified | Unverified | Unverified | Unverified |
| [homogeneity_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/homogeneity_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [mutual_info_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/mutual_info_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [normalized_mutual_info_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/normalized_mutual_info_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [rand_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/rand_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [utils](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [v_measure_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/v_measure_score.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>detection (9)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [complete_intersection_over_union](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/complete_intersection_over_union.rst) | Unverified | Unverified | Unverified | Unverified |
| [distance_intersection_over_union](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/distance_intersection_over_union.rst) | Unverified | Unverified | Unverified | Unverified |
| [generalized_intersection_over_union](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/generalized_intersection_over_union.rst) | Unverified | Unverified | Unverified | Unverified |
| [intersection](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/detection/test_intersection.py) | Unverified | Unverified | Unverified | Unverified |
| [intersection_over_union](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/intersection_over_union.rst) | Unverified | Unverified | Unverified | Unverified |
| [map](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/detection/test_map.py) | Unverified | Unverified | Unverified | Unverified |
| [mean_average_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/mean_average_precision.rst) | Unverified | Unverified | Unverified | Unverified |
| [modified_panoptic_quality](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/modified_panoptic_quality.rst) | Unverified | Unverified | Unverified | Unverified |
| [panoptic_quality](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/panoptic_quality.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>image (44)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [arniqa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/arniqa.rst) | Unverified | Unverified | Unverified | Unverified |
| [csi](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_csi.py) | Unverified | Unverified | Unverified | Unverified |
| [d_lambda](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_d_lambda.py) | Unverified | Unverified | Unverified | Unverified |
| [d_s](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_d_s.py) | Unverified | Unverified | Unverified | Unverified |
| [dists](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/dists.rst) | Unverified | Unverified | Unverified | Unverified |
| [ergas](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_ergas.py) | Unverified | Unverified | Unverified | Unverified |
| [error_relative_global_dimensionless_synthesis](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/error_relative_global_dimensionless_synthesis.rst) | Unverified | Unverified | Unverified | Unverified |
| [fid](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_fid.py) | Unverified | Unverified | Unverified | Unverified |
| [frechet_inception_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/frechet_inception_distance.rst) | Unverified | Unverified | Unverified | Unverified |
| [image_gradients](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/image_gradients.rst) | Unverified | Unverified | Unverified | Unverified |
| [inception](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_inception.py) | Unverified | Unverified | Unverified | Unverified |
| [inception_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/inception_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [kernel_inception_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/kernel_inception_distance.rst) | Unverified | Unverified | Unverified | Unverified |
| [kid](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_kid.py) | Unverified | Unverified | Unverified | Unverified |
| [learned_perceptual_image_patch_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/learned_perceptual_image_patch_similarity.rst) | Unverified | Unverified | Unverified | Unverified |
| [lpips](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_lpips.py) | Unverified | Unverified | Unverified | Unverified |
| [mifid](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/mifid.rst) | Unverified | Unverified | Unverified | Unverified |
| [ms_ssim](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_ms_ssim.py) | Unverified | Unverified | Unverified | Unverified |
| [multi_scale_structural_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/multi_scale_structural_similarity.rst) | Unverified | Unverified | Unverified | Unverified |
| [peak_signal_noise_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/peak_signal_noise_ratio.rst) | Unverified | Unverified | Unverified | Unverified |
| [peak_signal_to_noise_with_block](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/peak_signal_to_noise_with_block.rst) | Unverified | Unverified | Unverified | Unverified |
| [perceptual_path_length](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/perceptual_path_length.rst) | Unverified | Unverified | Unverified | Unverified |
| [psnr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_psnr.py) | Unverified | Unverified | Unverified | Unverified |
| [psnrb](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_psnrb.py) | Unverified | Unverified | Unverified | Unverified |
| [qnr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_qnr.py) | Unverified | Unverified | Unverified | Unverified |
| [quality_with_no_reference](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/quality_with_no_reference.rst) | Unverified | Unverified | Unverified | Unverified |
| [rase](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_rase.py) | Unverified | Unverified | Unverified | Unverified |
| [relative_average_spectral_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/relative_average_spectral_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [rmse_sw](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_rmse_sw.py) | Unverified | Unverified | Unverified | Unverified |
| [root_mean_squared_error_using_sliding_window](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/root_mean_squared_error_using_sliding_window.rst) | Unverified | Unverified | Unverified | Unverified |
| [sam](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_sam.py) | Unverified | Unverified | Unverified | Unverified |
| [scc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_scc.py) | Unverified | Unverified | Unverified | Unverified |
| [spatial_correlation_coefficient](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/spatial_correlation_coefficient.rst) | Unverified | Unverified | Unverified | Unverified |
| [spatial_distortion_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/spatial_distortion_index.rst) | Unverified | Unverified | Unverified | Unverified |
| [spectral_angle_mapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/spectral_angle_mapper.rst) | Unverified | Unverified | Unverified | Unverified |
| [spectral_distortion_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/spectral_distortion_index.rst) | Unverified | Unverified | Unverified | Unverified |
| [ssim](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_ssim.py) | Unverified | Unverified | Unverified | Unverified |
| [structural_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/structural_similarity.rst) | Unverified | Unverified | Unverified | Unverified |
| [total_variation](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/total_variation.rst) | Unverified | Unverified | Unverified | Unverified |
| [tv](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_tv.py) | Unverified | Unverified | Unverified | Unverified |
| [universal_image_quality_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/universal_image_quality_index.rst) | Unverified | Unverified | Unverified | Unverified |
| [uqi](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_uqi.py) | Unverified | Unverified | Unverified | Unverified |
| [vif](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_vif.py) | Unverified | Unverified | Unverified | Unverified |
| [visual_information_fidelity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/visual_information_fidelity.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>integrations (1)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [lightning](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/integrations/test_lightning.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>multimodal (2)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [clip_iqa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/multimodal/clip_iqa.rst) | Unverified | Unverified | Unverified | Unverified |
| [clip_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/multimodal/clip_score.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>nominal (8)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [cramers](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_cramers.py) | Unverified | Unverified | Unverified | Unverified |
| [cramers_v](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/cramers_v.rst) | Unverified | Unverified | Unverified | Unverified |
| [fleiss_kappa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/fleiss_kappa.rst) | Unverified | Unverified | Unverified | Unverified |
| [pearson](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_pearson.py) | Unverified | Unverified | Unverified | Unverified |
| [pearsons_contingency_coefficient](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/pearsons_contingency_coefficient.rst) | Unverified | Unverified | Unverified | Unverified |
| [theils_u](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/theils_u.rst) | Unverified | Unverified | Unverified | Unverified |
| [tschuprows](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_tschuprows.py) | Unverified | Unverified | Unverified | Unverified |
| [tschuprows_t](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/tschuprows_t.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>pages (5)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [implement](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/implement.rst) | Unverified | Unverified | Unverified | Unverified |
| [lightning](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/lightning.rst) | Unverified | Unverified | Unverified | Unverified |
| [overview](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/overview.rst) | Unverified | Unverified | Unverified | Unverified |
| [plotting](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/plotting.rst) | Unverified | Unverified | Unverified | Unverified |
| [quickstart](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/quickstart.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>pairwise (6)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [cosine_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/cosine_similarity.rst) | Unverified | Unverified | Unverified | Unverified |
| [euclidean_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/euclidean_distance.rst) | Unverified | Unverified | Unverified | Unverified |
| [linear_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/linear_similarity.rst) | Unverified | Unverified | Unverified | Unverified |
| [manhattan_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/manhattan_distance.rst) | Unverified | Unverified | Unverified | Unverified |
| [minkowski_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/minkowski_distance.rst) | Unverified | Unverified | Unverified | Unverified |
| [pairwise_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/pairwise/test_pairwise_distance.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>regression (28)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [concordance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_concordance.py) | Unverified | Unverified | Unverified | Unverified |
| [concordance_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/concordance_corr_coef.rst) | Unverified | Unverified | Unverified | Unverified |
| [cosine_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/cosine_similarity.rst) | Unverified | Unverified | Unverified | Unverified |
| [critical_success_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/critical_success_index.rst) | Unverified | Unverified | Unverified | Unverified |
| [explained_variance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/explained_variance.rst) | Unverified | Unverified | Unverified | Unverified |
| [js_divergence](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/js_divergence.rst) | Unverified | Unverified | Unverified | Unverified |
| [kendall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_kendall.py) | Unverified | Unverified | Unverified | Unverified |
| [kendall_rank_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/kendall_rank_corr_coef.rst) | Unverified | Unverified | Unverified | Unverified |
| [kl_divergence](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/kl_divergence.rst) | Unverified | Unverified | Unverified | Unverified |
| [log_cosh_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/log_cosh_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [mean_absolute_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/mean_absolute_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [mean_absolute_percentage_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/mean_absolute_percentage_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [mean_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_mean_error.py) | Unverified | Unverified | Unverified | Unverified |
| [mean_squared_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/mean_squared_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [mean_squared_log_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/mean_squared_log_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [minkowski_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/minkowski_distance.rst) | Unverified | Unverified | Unverified | Unverified |
| [normalized_root_mean_squared_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/normalized_root_mean_squared_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [pearson](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_pearson.py) | Unverified | Unverified | Unverified | Unverified |
| [pearson_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/pearson_corr_coef.rst) | Unverified | Unverified | Unverified | Unverified |
| [r2](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_r2.py) | Unverified | Unverified | Unverified | Unverified |
| [r2_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/r2_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [rse](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/rse.rst) | Unverified | Unverified | Unverified | Unverified |
| [spearman](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_spearman.py) | Unverified | Unverified | Unverified | Unverified |
| [spearman_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/spearman_corr_coef.rst) | Unverified | Unverified | Unverified | Unverified |
| [symmetric_mean_absolute_percentage_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/symmetric_mean_absolute_percentage_error.rst) | Unverified | Unverified | Unverified | Unverified |
| [tweedie_deviance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_tweedie_deviance.py) | Unverified | Unverified | Unverified | Unverified |
| [tweedie_deviance_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/tweedie_deviance_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [weighted_mean_absolute_percentage_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/weighted_mean_absolute_percentage_error.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>retrieval (12)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [auroc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/auroc.rst) | Unverified | Unverified | Unverified | Unverified |
| [fall_out](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/fall_out.rst) | Unverified | Unverified | Unverified | Unverified |
| [fallout](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_fallout.py) | Unverified | Unverified | Unverified | Unverified |
| [hit_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/hit_rate.rst) | Unverified | Unverified | Unverified | Unverified |
| [map](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/map.rst) | Unverified | Unverified | Unverified | Unverified |
| [mrr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/mrr.rst) | Unverified | Unverified | Unverified | Unverified |
| [ndcg](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_ndcg.py) | Unverified | Unverified | Unverified | Unverified |
| [normalized_dcg](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/normalized_dcg.rst) | Unverified | Unverified | Unverified | Unverified |
| [precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/precision.rst) | Unverified | Unverified | Unverified | Unverified |
| [precision_recall_curve](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/precision_recall_curve.rst) | Unverified | Unverified | Unverified | Unverified |
| [r_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/r_precision.rst) | Unverified | Unverified | Unverified | Unverified |
| [recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/recall.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>segmentation (6)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [dice](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/segmentation/dice.rst) | Unverified | Unverified | Unverified | Unverified |
| [generalized_dice](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/segmentation/generalized_dice.rst) | Unverified | Unverified | Unverified | Unverified |
| [generalized_dice_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/segmentation/test_generalized_dice_score.py) | Unverified | Unverified | Unverified | Unverified |
| [hausdorff_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/segmentation/hausdorff_distance.rst) | Unverified | Unverified | Unverified | Unverified |
| [mean_iou](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/segmentation/mean_iou.rst) | Unverified | Unverified | Unverified | Unverified |
| [utils](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/segmentation/test_utils.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>shape (1)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [procrustes](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/shape/procrustes.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>text (28)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [bert_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/bert_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [bertscore](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_bertscore.py) | Unverified | Unverified | Unverified | Unverified |
| [bleu](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_bleu.py) | Unverified | Unverified | Unverified | Unverified |
| [bleu_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/bleu_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [cer](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_cer.py) | Unverified | Unverified | Unverified | Unverified |
| [char_error_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/char_error_rate.rst) | Unverified | Unverified | Unverified | Unverified |
| [chrf](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_chrf.py) | Unverified | Unverified | Unverified | Unverified |
| [chrf_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/chrf_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [edit](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/edit.rst) | Unverified | Unverified | Unverified | Unverified |
| [eed](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_eed.py) | Unverified | Unverified | Unverified | Unverified |
| [extended_edit_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/extended_edit_distance.rst) | Unverified | Unverified | Unverified | Unverified |
| [infolm](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/infolm.rst) | Unverified | Unverified | Unverified | Unverified |
| [match_error_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/match_error_rate.rst) | Unverified | Unverified | Unverified | Unverified |
| [mer](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_mer.py) | Unverified | Unverified | Unverified | Unverified |
| [perplexity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/perplexity.rst) | Unverified | Unverified | Unverified | Unverified |
| [rouge](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_rouge.py) | Unverified | Unverified | Unverified | Unverified |
| [rouge_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/rouge_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [sacre_bleu](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_sacre_bleu.py) | Unverified | Unverified | Unverified | Unverified |
| [sacre_bleu_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/sacre_bleu_score.rst) | Unverified | Unverified | Unverified | Unverified |
| [squad](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/squad.rst) | Unverified | Unverified | Unverified | Unverified |
| [ter](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_ter.py) | Unverified | Unverified | Unverified | Unverified |
| [translation_edit_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/translation_edit_rate.rst) | Unverified | Unverified | Unverified | Unverified |
| [wer](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_wer.py) | Unverified | Unverified | Unverified | Unverified |
| [wil](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_wil.py) | Unverified | Unverified | Unverified | Unverified |
| [wip](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_wip.py) | Unverified | Unverified | Unverified | Unverified |
| [word_error_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/word_error_rate.rst) | Unverified | Unverified | Unverified | Unverified |
| [word_info_lost](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/word_info_lost.rst) | Unverified | Unverified | Unverified | Unverified |
| [word_info_preserved](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/word_info_preserved.rst) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>utilities (2)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [plot](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/utilities/test_plot.py) | Unverified | Unverified | Unverified | Unverified |
| [utilities](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/utilities/test_utilities.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>wrappers (15)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [bootstrapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/bootstrapper.rst) | Unverified | Unverified | Unverified | Unverified |
| [bootstrapping](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_bootstrapping.py) | Unverified | Unverified | Unverified | Unverified |
| [classwise](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_classwise.py) | Unverified | Unverified | Unverified | Unverified |
| [classwise_wrapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/classwise_wrapper.rst) | Unverified | Unverified | Unverified | Unverified |
| [feature_share](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/feature_share.rst) | Unverified | Unverified | Unverified | Unverified |
| [metric_tracker](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/metric_tracker.rst) | Unverified | Unverified | Unverified | Unverified |
| [min_max](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/min_max.rst) | Unverified | Unverified | Unverified | Unverified |
| [minmax](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_minmax.py) | Unverified | Unverified | Unverified | Unverified |
| [multi_output_wrapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/multi_output_wrapper.rst) | Unverified | Unverified | Unverified | Unverified |
| [multi_task_wrapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/multi_task_wrapper.rst) | Unverified | Unverified | Unverified | Unverified |
| [multioutput](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_multioutput.py) | Unverified | Unverified | Unverified | Unverified |
| [multitask](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_multitask.py) | Unverified | Unverified | Unverified | Unverified |
| [running](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/running.rst) | Unverified | Unverified | Unverified | Unverified |
| [tracker](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_tracker.py) | Unverified | Unverified | Unverified | Unverified |
| [transformations](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/transformations.rst) | Unverified | Unverified | Unverified | Unverified |

</details>

## Discovery and maintenance

Pinned upstream discovery: documentation=179, test_module=153

The [catalog](../upstream/catalog.json) contains overlapping source declarations, documents and test modules, not executed pytest nodes or a support percentage.

CPU/CUDA execution tools exist; ROCm/Ascend runners are not implemented and remain unverified. Tool availability alone is not device acceptance.

Maintain scope/evidence under [support](../support/README.en.md), then regenerate this page. Performance claims need separate acceptance.
