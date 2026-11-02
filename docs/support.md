# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

Host：47 项通过、0 项跳过。仅受控 fixtures、打包/导入边界与工具负向测试，不是数值或设备验收。

官方候选端记录：0 份；记录内节点执行数：0。计数保留每份记录的原始范围，不等于 L2/L3 验收。

执行 `python tools/run_host_tests.py`；官方测试与复现命令及边界见[测试与验证](testing.md)。

## 验收标准与状态含义

**未验证**表示没有匹配证据，或证据尚未达到所需深度，不等于不支持。**失败**表示实际执行违反了声明的断言；**阻塞**表示前置条件阻止执行；**不适用**必须写明场景理由（例如纯推理声明不要求反向）。这些定义不新增已达成等级或存储状态。

| 深度 | 所需证据 |
|---|---|
| Host | 仅工具、fixture、元数据与打包契约，不是数值或设备验收。 |
| L1：可执行 | 在声明设备上真实调用官方 API，完成且无错误。仅导入或收集测试不足；能运行不代表数值一致。 |
| L2：数值一致 | 独立原生 PyTorch 参考使用相同上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype 和设备。按场景比较前向输出/logits/loss；指标库比较输出与累积状态。可微或训练声明还必须比较全部相关输入梯度与参数梯度，包括 None/零/NaN/Inf 语义一致。逐 dtype 声明 atol/rtol，不要求逐位相等；纯推理的反向可注明理由后标为不适用。 |
| L3：可训练 | 在 L2 基础上比较多步 loss、参数与优化器状态轨迹；声明保存/恢复能力时，还需验证 save/reload 后继续训练。单次前向反向或仅 loss 下降不足。 |
| L4：性能验收 | 满足所需正确性深度，再用真实规模任务、同步预热测量、峰值内存、独立基线和预先声明的阈值验收；只有计时结果不足。 |

**真实设备 placement 与零 fallback 是各适用等级的共同要求**，不是最后才补的标签。CPU 对比原生 CPU；CUDA、ROCm、Ascend 分别绑定具体实测硬件。父进程探针不能证明每个测试节点或子进程的设备；host 检查不能获得设备等级。

`bounded_pass` 只表示记录中的节点通过其官方断言，不自动代表 L2/L3、完整模型族或所有配置支持。旧证据保持原有范围，不因补充上述标准而升级。

## Adapter 与工具契约检查

以下本仓场景不是上游能力全集。

| 场景 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| 分类准确率 | 未验证 | 未验证 | 未验证 | 未验证 |
| 精确率、召回率与 F1 | 未验证 | 未验证 | 未验证 | 未验证 |
| 回归误差 | 未验证 | 未验证 | 未验证 | 未验证 |
| 流式聚合 | 未验证 | 未验证 | 未验证 | 未验证 |
| 分布式指标 | 未验证 | 未验证 | 未验证 | 未验证 |
| 音频、图像、文本指标 | 未验证 | 未验证 | 未验证 | 未验证 |

## 官方能力范围

19 类、261 个官方来源验收条目。存在交叉，不是支持率分母，也不是所有行为的完整规格。

官方注册表（如有）、指南与测试模块是不同的发现维度。待验收表示尚无 Jittor 证据，不代表上游没有该功能。展开分组可查看完整目录和固定来源。

| 能力分组 / 条目数 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| aggregation (7) | 0 项有节点证据 / 7 项 | 0 项有节点证据 / 7 项 | 0 项有节点证据 / 7 项 | 0 项有节点证据 / 7 项 |
| audio (24) | 0 项有节点证据 / 24 项 | 0 项有节点证据 / 24 项 | 0 项有节点证据 / 24 项 | 0 项有节点证据 / 24 项 |
| bases (7) | 0 项有节点证据 / 7 项 | 0 项有节点证据 / 7 项 | 0 项有节点证据 / 7 项 | 0 项有节点证据 / 7 项 |
| classification (41) | 0 项有节点证据 / 41 项 | 0 项有节点证据 / 41 项 | 0 项有节点证据 / 41 项 | 0 项有节点证据 / 41 项 |
| clustering (15) | 0 项有节点证据 / 15 项 | 0 项有节点证据 / 15 项 | 0 项有节点证据 / 15 项 | 0 项有节点证据 / 15 项 |
| detection (9) | 0 项有节点证据 / 9 项 | 0 项有节点证据 / 9 项 | 0 项有节点证据 / 9 项 | 0 项有节点证据 / 9 项 |
| image (44) | 0 项有节点证据 / 44 项 | 0 项有节点证据 / 44 项 | 0 项有节点证据 / 44 项 | 0 项有节点证据 / 44 项 |
| integrations (1) | 0 项有节点证据 / 1 项 | 0 项有节点证据 / 1 项 | 0 项有节点证据 / 1 项 | 0 项有节点证据 / 1 项 |
| multimodal (2) | 0 项有节点证据 / 2 项 | 0 项有节点证据 / 2 项 | 0 项有节点证据 / 2 项 | 0 项有节点证据 / 2 项 |
| nominal (8) | 0 项有节点证据 / 8 项 | 0 项有节点证据 / 8 项 | 0 项有节点证据 / 8 项 | 0 项有节点证据 / 8 项 |
| pages (5) | 0 项有节点证据 / 5 项 | 0 项有节点证据 / 5 项 | 0 项有节点证据 / 5 项 | 0 项有节点证据 / 5 项 |
| pairwise (6) | 0 项有节点证据 / 6 项 | 0 项有节点证据 / 6 项 | 0 项有节点证据 / 6 项 | 0 项有节点证据 / 6 项 |
| regression (28) | 0 项有节点证据 / 28 项 | 0 项有节点证据 / 28 项 | 0 项有节点证据 / 28 项 | 0 项有节点证据 / 28 项 |
| retrieval (12) | 0 项有节点证据 / 12 项 | 0 项有节点证据 / 12 项 | 0 项有节点证据 / 12 项 | 0 项有节点证据 / 12 项 |
| segmentation (6) | 0 项有节点证据 / 6 项 | 0 项有节点证据 / 6 项 | 0 项有节点证据 / 6 项 | 0 项有节点证据 / 6 项 |
| shape (1) | 0 项有节点证据 / 1 项 | 0 项有节点证据 / 1 项 | 0 项有节点证据 / 1 项 | 0 项有节点证据 / 1 项 |
| text (28) | 0 项有节点证据 / 28 项 | 0 项有节点证据 / 28 项 | 0 项有节点证据 / 28 项 | 0 项有节点证据 / 28 项 |
| utilities (2) | 0 项有节点证据 / 2 项 | 0 项有节点证据 / 2 项 | 0 项有节点证据 / 2 项 | 0 项有节点证据 / 2 项 |
| wrappers (15) | 0 项有节点证据 / 15 项 | 0 项有节点证据 / 15 项 | 0 项有节点证据 / 15 项 | 0 项有节点证据 / 15 项 |

<details>
<summary>aggregation (7)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [cat](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/cat.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [max](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/max.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mean](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/mean.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [min](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/min.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [running_mean](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/running_mean.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [running_sum](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/running_sum.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sum](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/aggregation/sum.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>audio (24)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [c_si_snr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_c_si_snr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [complex_scale_invariant_signal_noise_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/complex_scale_invariant_signal_noise_ratio.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deep_noise_suppression_mean_opinion_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/deep_noise_suppression_mean_opinion_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dnsmos](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_dnsmos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [nisqa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_nisqa.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [non_intrusive_speech_quality_assessment](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/non_intrusive_speech_quality_assessment.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [perceptual_evaluation_speech_quality](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/perceptual_evaluation_speech_quality.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [permutation_invariant_training](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/permutation_invariant_training.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pesq](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_pesq.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pit](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_pit.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sa_sdr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_sa_sdr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [scale_invariant_signal_distortion_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/scale_invariant_signal_distortion_ratio.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [scale_invariant_signal_noise_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/scale_invariant_signal_noise_ratio.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sdr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_sdr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [short_time_objective_intelligibility](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/short_time_objective_intelligibility.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [si_sdr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_si_sdr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [si_snr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_si_snr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [signal_distortion_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/signal_distortion_ratio.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [signal_noise_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/signal_noise_ratio.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [snr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_snr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [source_aggregated_signal_distortion_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/source_aggregated_signal_distortion_ratio.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [speech_reverberation_modulation_energy_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/audio/speech_reverberation_modulation_energy_ratio.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [srmr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_srmr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [stoi](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_stoi.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>bases (7)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [aggregation](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_aggregation.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [collections](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_collections.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [composition](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_composition.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ddp](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_ddp.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hashing](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_hashing.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [metric](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_metric.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [saving_loading](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_saving_loading.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>classification (41)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [accuracy](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/accuracy.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [auc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_auc.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [auroc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/auroc.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [average_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/average_precision.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [calibration_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/calibration_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cohen_kappa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/cohen_kappa.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [confusion_matrix](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/confusion_matrix.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [coverage_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/coverage_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [eer](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/eer.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [exact_match](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/exact_match.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [f1_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/f1_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [f_beta](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_f_beta.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [fbeta_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/fbeta_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [group_fairness](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/group_fairness.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hamming_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/hamming_distance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hinge](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_hinge.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hinge_loss](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/hinge_loss.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [jaccard](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_jaccard.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [jaccard_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/jaccard_index.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [label_ranking_average_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/label_ranking_average_precision.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [label_ranking_loss](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/label_ranking_loss.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [logauc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/logauc.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [matthews_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/matthews_corr_coef.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [matthews_corrcoef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_matthews_corrcoef.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [negative_predictive_value](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/negative_predictive_value.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/precision.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [precision_at_fixed_recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/precision_at_fixed_recall.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [precision_fixed_recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_precision_fixed_recall.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [precision_recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_precision_recall.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [precision_recall_curve](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/precision_recall_curve.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ranking](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_ranking.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/recall.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [recall_at_fixed_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/recall_at_fixed_precision.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [recall_fixed_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_recall_fixed_precision.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [roc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/roc.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sensitivity_at_specificity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/sensitivity_at_specificity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sensitivity_specificity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_sensitivity_specificity.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [specificity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/specificity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [specificity_at_sensitivity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/specificity_at_sensitivity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [specificity_sensitivity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_specificity_sensitivity.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [stat_scores](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/classification/stat_scores.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>clustering (15)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [adjusted_mutual_info_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/adjusted_mutual_info_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [adjusted_rand_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/adjusted_rand_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [calinski_harabasz_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/calinski_harabasz_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cluster_accuracy](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/cluster_accuracy.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [completeness_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/completeness_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [davies_bouldin_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/davies_bouldin_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dunn_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/dunn_index.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [fowlkes_mallows_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/fowlkes_mallows_index.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [homogeneity_completeness_v_measure](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_homogeneity_completeness_v_measure.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [homogeneity_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/homogeneity_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mutual_info_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/mutual_info_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [normalized_mutual_info_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/normalized_mutual_info_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rand_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/rand_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [utils](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [v_measure_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/clustering/v_measure_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>detection (9)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [complete_intersection_over_union](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/complete_intersection_over_union.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [distance_intersection_over_union](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/distance_intersection_over_union.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [generalized_intersection_over_union](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/generalized_intersection_over_union.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [intersection](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/detection/test_intersection.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [intersection_over_union](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/intersection_over_union.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [map](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/detection/test_map.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mean_average_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/mean_average_precision.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [modified_panoptic_quality](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/modified_panoptic_quality.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [panoptic_quality](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/detection/panoptic_quality.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>image (44)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [arniqa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/arniqa.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [csi](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_csi.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [d_lambda](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_d_lambda.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [d_s](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_d_s.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dists](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/dists.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ergas](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_ergas.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [error_relative_global_dimensionless_synthesis](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/error_relative_global_dimensionless_synthesis.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [fid](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_fid.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [frechet_inception_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/frechet_inception_distance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [image_gradients](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/image_gradients.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [inception](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_inception.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [inception_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/inception_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kernel_inception_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/kernel_inception_distance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kid](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_kid.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [learned_perceptual_image_patch_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/learned_perceptual_image_patch_similarity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [lpips](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_lpips.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mifid](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/mifid.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ms_ssim](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_ms_ssim.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [multi_scale_structural_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/multi_scale_structural_similarity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [peak_signal_noise_ratio](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/peak_signal_noise_ratio.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [peak_signal_to_noise_with_block](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/peak_signal_to_noise_with_block.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [perceptual_path_length](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/perceptual_path_length.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [psnr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_psnr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [psnrb](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_psnrb.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qnr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_qnr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [quality_with_no_reference](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/quality_with_no_reference.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rase](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_rase.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [relative_average_spectral_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/relative_average_spectral_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rmse_sw](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_rmse_sw.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [root_mean_squared_error_using_sliding_window](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/root_mean_squared_error_using_sliding_window.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sam](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_sam.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [scc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_scc.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [spatial_correlation_coefficient](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/spatial_correlation_coefficient.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [spatial_distortion_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/spatial_distortion_index.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [spectral_angle_mapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/spectral_angle_mapper.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [spectral_distortion_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/spectral_distortion_index.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ssim](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_ssim.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [structural_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/structural_similarity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [total_variation](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/total_variation.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tv](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_tv.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [universal_image_quality_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/universal_image_quality_index.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [uqi](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_uqi.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [vif](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_vif.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [visual_information_fidelity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/image/visual_information_fidelity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>integrations (1)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [lightning](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/integrations/test_lightning.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>multimodal (2)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [clip_iqa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/multimodal/clip_iqa.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [clip_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/multimodal/clip_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>nominal (8)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [cramers](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_cramers.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cramers_v](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/cramers_v.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [fleiss_kappa](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/fleiss_kappa.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pearson](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_pearson.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pearsons_contingency_coefficient](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/pearsons_contingency_coefficient.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [theils_u](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/theils_u.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tschuprows](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_tschuprows.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tschuprows_t](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/nominal/tschuprows_t.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>pages (5)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [implement](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/implement.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [lightning](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/lightning.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [overview](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/overview.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [plotting](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/plotting.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [quickstart](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pages/quickstart.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>pairwise (6)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [cosine_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/cosine_similarity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [euclidean_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/euclidean_distance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [linear_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/linear_similarity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [manhattan_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/manhattan_distance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minkowski_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/pairwise/minkowski_distance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pairwise_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/pairwise/test_pairwise_distance.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>regression (28)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [concordance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_concordance.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [concordance_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/concordance_corr_coef.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cosine_similarity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/cosine_similarity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [critical_success_index](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/critical_success_index.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [explained_variance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/explained_variance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [js_divergence](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/js_divergence.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kendall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_kendall.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kendall_rank_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/kendall_rank_corr_coef.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kl_divergence](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/kl_divergence.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [log_cosh_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/log_cosh_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mean_absolute_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/mean_absolute_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mean_absolute_percentage_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/mean_absolute_percentage_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mean_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_mean_error.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mean_squared_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/mean_squared_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mean_squared_log_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/mean_squared_log_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minkowski_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/minkowski_distance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [normalized_root_mean_squared_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/normalized_root_mean_squared_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pearson](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_pearson.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pearson_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/pearson_corr_coef.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [r2](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_r2.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [r2_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/r2_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rse](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/rse.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [spearman](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_spearman.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [spearman_corr_coef](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/spearman_corr_coef.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [symmetric_mean_absolute_percentage_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/symmetric_mean_absolute_percentage_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tweedie_deviance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_tweedie_deviance.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tweedie_deviance_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/tweedie_deviance_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [weighted_mean_absolute_percentage_error](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/regression/weighted_mean_absolute_percentage_error.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>retrieval (12)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [auroc](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/auroc.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [fall_out](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/fall_out.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [fallout](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_fallout.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hit_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/hit_rate.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [map](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/map.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mrr](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/mrr.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ndcg](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_ndcg.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [normalized_dcg](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/normalized_dcg.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/precision.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [precision_recall_curve](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/precision_recall_curve.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [r_precision](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/r_precision.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [recall](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/retrieval/recall.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>segmentation (6)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [dice](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/segmentation/dice.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [generalized_dice](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/segmentation/generalized_dice.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [generalized_dice_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/segmentation/test_generalized_dice_score.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hausdorff_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/segmentation/hausdorff_distance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mean_iou](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/segmentation/mean_iou.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [utils](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/segmentation/test_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>shape (1)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [procrustes](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/shape/procrustes.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>text (28)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [bert_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/bert_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bertscore](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_bertscore.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bleu](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_bleu.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bleu_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/bleu_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cer](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_cer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [char_error_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/char_error_rate.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [chrf](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_chrf.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [chrf_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/chrf_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [edit](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/edit.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [eed](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_eed.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [extended_edit_distance](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/extended_edit_distance.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [infolm](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/infolm.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [match_error_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/match_error_rate.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mer](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_mer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [perplexity](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/perplexity.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rouge](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_rouge.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rouge_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/rouge_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sacre_bleu](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_sacre_bleu.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sacre_bleu_score](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/sacre_bleu_score.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [squad](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/squad.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ter](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_ter.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [translation_edit_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/translation_edit_rate.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [wer](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_wer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [wil](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_wil.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [wip](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_wip.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [word_error_rate](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/word_error_rate.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [word_info_lost](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/word_info_lost.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [word_info_preserved](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/text/word_info_preserved.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>utilities (2)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [plot](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/utilities/test_plot.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [utilities](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/utilities/test_utilities.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>wrappers (15)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [bootstrapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/bootstrapper.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bootstrapping](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_bootstrapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [classwise](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_classwise.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [classwise_wrapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/classwise_wrapper.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [feature_share](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/feature_share.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [metric_tracker](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/metric_tracker.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [min_max](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/min_max.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minmax](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_minmax.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [multi_output_wrapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/multi_output_wrapper.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [multi_task_wrapper](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/multi_task_wrapper.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [multioutput](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_multioutput.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [multitask](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_multitask.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [running](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/running.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tracker](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_tracker.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [transformations](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/docs/source/wrappers/transformations.rst) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>

## 发现目录与维护

固定上游自动发现：documentation=179, test_module=153

[目录](../upstream/catalog.json) 包含可能重叠的源码声明、文档与测试模块，不是已执行 pytest 节点或支持率。

目前有 CPU/CUDA 执行工具；ROCm/Ascend 执行器尚未实现，保持未验证。工具可用不等于设备验收。

在 [support](../support/README.md) 维护范围与证据，再生成本页。性能声明需要单独验收。
