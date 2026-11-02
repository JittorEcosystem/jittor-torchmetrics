# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

Host：48 项通过、0 项跳过。仅受控 fixtures、打包/导入边界与工具负向测试，不是数值或设备验收。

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

## 官方测试

153 个原始测试模块。每行是可选择的测试目标，不表示其中每个参数化节点或设备均已通过。

| 测试 / 示例及原始路径 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [test_lightning — tests/integrations/test_lightning.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/integrations/test_lightning.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_c_si_snr — tests/unittests/audio/test_c_si_snr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_c_si_snr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_dnsmos — tests/unittests/audio/test_dnsmos.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_dnsmos.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_nisqa — tests/unittests/audio/test_nisqa.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_nisqa.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_pesq — tests/unittests/audio/test_pesq.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_pesq.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_pit — tests/unittests/audio/test_pit.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_pit.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_sa_sdr — tests/unittests/audio/test_sa_sdr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_sa_sdr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_sdr — tests/unittests/audio/test_sdr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_sdr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_si_sdr — tests/unittests/audio/test_si_sdr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_si_sdr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_si_snr — tests/unittests/audio/test_si_snr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_si_snr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_snr — tests/unittests/audio/test_snr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_snr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_srmr — tests/unittests/audio/test_srmr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_srmr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_stoi — tests/unittests/audio/test_stoi.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/audio/test_stoi.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_aggregation — tests/unittests/bases/test_aggregation.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_aggregation.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_collections — tests/unittests/bases/test_collections.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_collections.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_composition — tests/unittests/bases/test_composition.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_composition.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_ddp — tests/unittests/bases/test_ddp.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_ddp.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_hashing — tests/unittests/bases/test_hashing.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_hashing.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_metric — tests/unittests/bases/test_metric.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_metric.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_saving_loading — tests/unittests/bases/test_saving_loading.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/bases/test_saving_loading.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_accuracy — tests/unittests/classification/test_accuracy.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_accuracy.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_auc — tests/unittests/classification/test_auc.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_auc.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_auroc — tests/unittests/classification/test_auroc.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_auroc.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_average_precision — tests/unittests/classification/test_average_precision.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_average_precision.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_calibration_error — tests/unittests/classification/test_calibration_error.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_calibration_error.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_cohen_kappa — tests/unittests/classification/test_cohen_kappa.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_cohen_kappa.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_confusion_matrix — tests/unittests/classification/test_confusion_matrix.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_confusion_matrix.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_eer — tests/unittests/classification/test_eer.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_eer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_exact_match — tests/unittests/classification/test_exact_match.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_exact_match.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_f_beta — tests/unittests/classification/test_f_beta.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_f_beta.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_group_fairness — tests/unittests/classification/test_group_fairness.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_group_fairness.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_hamming_distance — tests/unittests/classification/test_hamming_distance.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_hamming_distance.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_hinge — tests/unittests/classification/test_hinge.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_hinge.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_jaccard — tests/unittests/classification/test_jaccard.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_jaccard.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_logauc — tests/unittests/classification/test_logauc.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_logauc.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_matthews_corrcoef — tests/unittests/classification/test_matthews_corrcoef.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_matthews_corrcoef.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_negative_predictive_value — tests/unittests/classification/test_negative_predictive_value.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_negative_predictive_value.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_precision_fixed_recall — tests/unittests/classification/test_precision_fixed_recall.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_precision_fixed_recall.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_precision_recall — tests/unittests/classification/test_precision_recall.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_precision_recall.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_precision_recall_curve — tests/unittests/classification/test_precision_recall_curve.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_precision_recall_curve.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_ranking — tests/unittests/classification/test_ranking.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_ranking.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_recall_fixed_precision — tests/unittests/classification/test_recall_fixed_precision.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_recall_fixed_precision.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_roc — tests/unittests/classification/test_roc.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_roc.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_sensitivity_specificity — tests/unittests/classification/test_sensitivity_specificity.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_sensitivity_specificity.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_specificity — tests/unittests/classification/test_specificity.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_specificity.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_specificity_sensitivity — tests/unittests/classification/test_specificity_sensitivity.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_specificity_sensitivity.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_stat_scores — tests/unittests/classification/test_stat_scores.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/classification/test_stat_scores.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_adjusted_mutual_info_score — tests/unittests/clustering/test_adjusted_mutual_info_score.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_adjusted_mutual_info_score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_adjusted_rand_score — tests/unittests/clustering/test_adjusted_rand_score.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_adjusted_rand_score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_calinski_harabasz_score — tests/unittests/clustering/test_calinski_harabasz_score.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_calinski_harabasz_score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_cluster_accuracy — tests/unittests/clustering/test_cluster_accuracy.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_cluster_accuracy.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_davies_bouldin_score — tests/unittests/clustering/test_davies_bouldin_score.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_davies_bouldin_score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_dunn_index — tests/unittests/clustering/test_dunn_index.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_dunn_index.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_fowlkes_mallows_index — tests/unittests/clustering/test_fowlkes_mallows_index.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_fowlkes_mallows_index.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_homogeneity_completeness_v_measure — tests/unittests/clustering/test_homogeneity_completeness_v_measure.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_homogeneity_completeness_v_measure.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_mutual_info_score — tests/unittests/clustering/test_mutual_info_score.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_mutual_info_score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_normalized_mutual_info_score — tests/unittests/clustering/test_normalized_mutual_info_score.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_normalized_mutual_info_score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_rand_score — tests/unittests/clustering/test_rand_score.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_rand_score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_utils — tests/unittests/clustering/test_utils.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/clustering/test_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_intersection — tests/unittests/detection/test_intersection.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/detection/test_intersection.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_map — tests/unittests/detection/test_map.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/detection/test_map.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_modified_panoptic_quality — tests/unittests/detection/test_modified_panoptic_quality.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/detection/test_modified_panoptic_quality.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_panoptic_quality — tests/unittests/detection/test_panoptic_quality.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/detection/test_panoptic_quality.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_arniqa — tests/unittests/image/test_arniqa.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_arniqa.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_csi — tests/unittests/image/test_csi.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_csi.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_d_lambda — tests/unittests/image/test_d_lambda.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_d_lambda.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_d_s — tests/unittests/image/test_d_s.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_d_s.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_dists — tests/unittests/image/test_dists.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_dists.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_ergas — tests/unittests/image/test_ergas.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_ergas.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_fid — tests/unittests/image/test_fid.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_fid.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_image_gradients — tests/unittests/image/test_image_gradients.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_image_gradients.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_inception — tests/unittests/image/test_inception.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_inception.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_kid — tests/unittests/image/test_kid.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_kid.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_lpips — tests/unittests/image/test_lpips.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_lpips.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_mifid — tests/unittests/image/test_mifid.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_mifid.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_ms_ssim — tests/unittests/image/test_ms_ssim.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_ms_ssim.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_perceptual_path_length — tests/unittests/image/test_perceptual_path_length.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_perceptual_path_length.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_psnr — tests/unittests/image/test_psnr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_psnr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_psnrb — tests/unittests/image/test_psnrb.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_psnrb.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_qnr — tests/unittests/image/test_qnr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_qnr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_rase — tests/unittests/image/test_rase.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_rase.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_rmse_sw — tests/unittests/image/test_rmse_sw.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_rmse_sw.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_sam — tests/unittests/image/test_sam.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_sam.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_scc — tests/unittests/image/test_scc.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_scc.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_ssim — tests/unittests/image/test_ssim.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_ssim.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_tv — tests/unittests/image/test_tv.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_tv.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_uqi — tests/unittests/image/test_uqi.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_uqi.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_vif — tests/unittests/image/test_vif.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/image/test_vif.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_clip_iqa — tests/unittests/multimodal/test_clip_iqa.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/multimodal/test_clip_iqa.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_clip_score — tests/unittests/multimodal/test_clip_score.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/multimodal/test_clip_score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_cramers — tests/unittests/nominal/test_cramers.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_cramers.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_fleiss_kappa — tests/unittests/nominal/test_fleiss_kappa.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_fleiss_kappa.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_pearson — tests/unittests/nominal/test_pearson.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_pearson.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_theils_u — tests/unittests/nominal/test_theils_u.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_theils_u.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_tschuprows — tests/unittests/nominal/test_tschuprows.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/nominal/test_tschuprows.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_pairwise_distance — tests/unittests/pairwise/test_pairwise_distance.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/pairwise/test_pairwise_distance.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_concordance — tests/unittests/regression/test_concordance.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_concordance.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_cosine_similarity — tests/unittests/regression/test_cosine_similarity.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_cosine_similarity.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_explained_variance — tests/unittests/regression/test_explained_variance.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_explained_variance.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_js_divergence — tests/unittests/regression/test_js_divergence.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_js_divergence.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_kendall — tests/unittests/regression/test_kendall.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_kendall.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_kl_divergence — tests/unittests/regression/test_kl_divergence.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_kl_divergence.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_log_cosh_error — tests/unittests/regression/test_log_cosh_error.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_log_cosh_error.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_mean_error — tests/unittests/regression/test_mean_error.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_mean_error.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_minkowski_distance — tests/unittests/regression/test_minkowski_distance.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_minkowski_distance.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_pearson — tests/unittests/regression/test_pearson.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_pearson.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_r2 — tests/unittests/regression/test_r2.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_r2.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_rse — tests/unittests/regression/test_rse.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_rse.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_spearman — tests/unittests/regression/test_spearman.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_spearman.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_tweedie_deviance — tests/unittests/regression/test_tweedie_deviance.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/regression/test_tweedie_deviance.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_auroc — tests/unittests/retrieval/test_auroc.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_auroc.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_fallout — tests/unittests/retrieval/test_fallout.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_fallout.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_hit_rate — tests/unittests/retrieval/test_hit_rate.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_hit_rate.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_map — tests/unittests/retrieval/test_map.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_map.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_mrr — tests/unittests/retrieval/test_mrr.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_mrr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_ndcg — tests/unittests/retrieval/test_ndcg.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_ndcg.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_precision — tests/unittests/retrieval/test_precision.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_precision.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_precision_recall_curve — tests/unittests/retrieval/test_precision_recall_curve.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_precision_recall_curve.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_r_precision — tests/unittests/retrieval/test_r_precision.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_r_precision.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_recall — tests/unittests/retrieval/test_recall.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/retrieval/test_recall.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_dice — tests/unittests/segmentation/test_dice.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/segmentation/test_dice.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_generalized_dice_score — tests/unittests/segmentation/test_generalized_dice_score.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/segmentation/test_generalized_dice_score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_hausdorff_distance — tests/unittests/segmentation/test_hausdorff_distance.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/segmentation/test_hausdorff_distance.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_mean_iou — tests/unittests/segmentation/test_mean_iou.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/segmentation/test_mean_iou.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_utils — tests/unittests/segmentation/test_utils.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/segmentation/test_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_procrustes — tests/unittests/shape/test_procrustes.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/shape/test_procrustes.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_bertscore — tests/unittests/text/test_bertscore.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_bertscore.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_bleu — tests/unittests/text/test_bleu.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_bleu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_cer — tests/unittests/text/test_cer.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_cer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_chrf — tests/unittests/text/test_chrf.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_chrf.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_edit — tests/unittests/text/test_edit.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_edit.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_eed — tests/unittests/text/test_eed.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_eed.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_infolm — tests/unittests/text/test_infolm.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_infolm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_mer — tests/unittests/text/test_mer.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_mer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_perplexity — tests/unittests/text/test_perplexity.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_perplexity.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_rouge — tests/unittests/text/test_rouge.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_rouge.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_sacre_bleu — tests/unittests/text/test_sacre_bleu.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_sacre_bleu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_squad — tests/unittests/text/test_squad.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_squad.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_ter — tests/unittests/text/test_ter.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_ter.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_wer — tests/unittests/text/test_wer.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_wer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_wil — tests/unittests/text/test_wil.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_wil.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_wip — tests/unittests/text/test_wip.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/text/test_wip.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_plot — tests/unittests/utilities/test_plot.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/utilities/test_plot.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_utilities — tests/unittests/utilities/test_utilities.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/utilities/test_utilities.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_bootstrapping — tests/unittests/wrappers/test_bootstrapping.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_bootstrapping.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_classwise — tests/unittests/wrappers/test_classwise.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_classwise.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_feature_share — tests/unittests/wrappers/test_feature_share.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_feature_share.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_minmax — tests/unittests/wrappers/test_minmax.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_minmax.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_multioutput — tests/unittests/wrappers/test_multioutput.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_multioutput.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_multitask — tests/unittests/wrappers/test_multitask.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_multitask.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_running — tests/unittests/wrappers/test_running.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_running.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_tracker — tests/unittests/wrappers/test_tracker.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_tracker.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_transformations — tests/unittests/wrappers/test_transformations.py](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/tests/unittests/wrappers/test_transformations.py) | 未验证 | 未验证 | 未验证 | 未验证 |

## 官方示例

0 个带可执行入口的官方 Python 脚本，包含训练、数据准备与集成示例；依赖、本地资源与启动方式以原件为准。配置文件和辅助模块不单列为可运行验收项。

当前固定源码中没有独立可执行的官方 Python 示例；API 教程见上游指南。

| 测试 / 示例及原始路径 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
