# 常用任务测速

[English](benchmarks.en.md)

## 负载

| 任务 | 工作负载 |
|---|---|
| `accuracy` | 多分类宏平均准确率 |
| `precision` / `recall` / `f1` | 多分类宏平均精确率 / 召回率 / F1 |
| `confusion_matrix` | 多分类混淆矩阵（未归一化） |
| `auroc` | 多标签（20 类）宏平均 AUROC |
| `mse` / `mae` | 回归均方误差 / 平均绝对误差 |
| `perplexity` | 语言模型困惑度（8×128 token，词表 50257） |
| `psnr` / `ssim` | 图像峰值信噪比 / 结构相似度（32×3×256×256） |

## 测量方法

```bash
python tools/benchmark_cuda.py --backend jittor --device cuda --output "$STATE/jittor.json"
```

参考侧在独立环境使用 `--backend torch`。两侧固定 torchmetrics 1.7.4、float32、随机种子 7 与相同工作负载尺寸；输入由同一个 NumPy 生成器产生，保证两侧拿到字节一致的数据。Jittor 侧启用 CUDA 后端、`JT_CUDA_KERNEL_MATH=strict`，运行上下文在结束时校验后端回退计数为零；参考侧关闭 TF32 并设 `float32_matmul_precision=highest`。

每项任务先执行一次冷调用并单独记录（冷启动包含 JIT 编译），随后丢弃 5 次预热，在计时边界同步地计时 20 次，报告中位数与 p90。计时不含模型加载、输入创建与预热，不测峰值显存或训练吞吐。指标吞吐按样本 / token / 图像计数。

`python tools/benchmark.py` 保留为单个任务的轻量入口（CPU 或 CUDA），`tools/benchmark_cuda.py` 运行完整任务矩阵。

## CUDA 结果

单卡 NVIDIA GeForce RTX 4090；Jittor 2.0.2（集成分支 `dca98cfee`，CUDA 13.0 后端）与 PyTorch 2.11.0+cu126 在同一 Slurm 作业、同一张 GPU 上依次执行。单位为毫秒；比值 = Jittor / PyTorch，大于 1 表示 Jittor 更慢。

| 任务 | Jittor 中位数 | Jittor p90 | PyTorch 中位数 | PyTorch p90 | 比值 |
|---|---:|---:|---:|---:|---:|
| `accuracy` | 0.788 | 0.829 | 0.594 | 0.612 | 1.33 |
| `precision` | 0.770 | 0.799 | 0.584 | 0.590 | 1.32 |
| `recall` | 0.770 | 0.788 | 0.585 | 0.593 | 1.32 |
| `f1` | 0.806 | 0.826 | 0.604 | 0.611 | 1.34 |
| `confusion_matrix` | 0.270 | 0.293 | 0.175 | 0.187 | 1.54 |
| `auroc` | 27.470 | 27.624 | 12.612 | 12.644 | 2.18 |
| `mse` | 0.100 | 0.118 | 0.077 | 0.088 | 1.31 |
| `mae` | 0.103 | 0.114 | 0.081 | 0.091 | 1.26 |
| `perplexity` | 0.921 | 0.946 | 0.649 | 0.656 | 1.42 |
| `psnr` | 0.494 | 0.510 | 0.318 | 0.329 | 1.55 |
| `ssim` | 3.295 | 3.336 | 3.500 | 3.508 | 0.94 |

两侧结果数值一致：多数指标相对误差 < 1e-5，SSIM 完全一致，AUROC 相差约 6e-8。原始 JSON 在检出目录之外保存。

## 说明与限制

- **开箱即用**：这一版把下游 pin 前移到集成分支 `dca98cfee`，它包含 CUDA 13 下的 `cub_where` CCCL 迁移（AUROC 可编译、可运行）和 depthwise 卷积的线程块上限修正（SSIM 的 11×11 高斯窗口可运行）。表中 AUROC 与 SSIM 均为未打补丁的直接结果，没有任务级 overlay。
- **冷启动**：每个任务记录其在进程内的首次调用。空 JIT 缓存下，`accuracy` 首次调用约 100.9 秒、`auroc` 约 162.9 秒、`ssim` 约 62.1 秒；同一缓存内其它任务只支付自己新增算子的编译时间（`f1` 48.8 秒、`perplexity` 46.0 秒、`psnr` 43.1 秒、`mse` 8.2 秒、`mae` 4.1 秒）。共享算子已由前面的任务编译，因此 `precision`、`recall`、`confusion_matrix` 的首次调用接近零。参考侧冷启动均小于 1 秒。稳态中位数不受冷启动影响。
- **性能定位**：Jittor 在本矩阵上大多比 PyTorch 慢 1.26–2.18 倍，唯一更快的是 SSIM（0.94 倍）。瓶颈是逐算子派发与内核启动开销（64k 样本下单次指标只有 6–20 个算子），而不是本仓库的适配补丁。对适配层 `_bincount` / `_safe_divide` 的候选改写做过交错 A/B：`reindex_reduce` 版 `_bincount` 在单独计时时 0.031 ms 对 0.053 ms，但并入 `accuracy`/`precision`/`f1` 后反而慢 8–38%（仅 `confusion_matrix` 快约 9%）；标量填充版 `_safe_divide` 在指标路径中也不更快。因此没有为速度改动语义。
- **depthwise 反向**：本表只测前向指标。`depthwise_backward` 仍使用 CUDA 13 已移除的 `cub::LaneId`，梯度路径无法编译，depthwise 训练仍需后续修复；不影响本表中的 SSIM / 前向卷积。

## CPU

```bash
python tools/benchmark.py --backend jittor --device cpu --task accuracy --samples 4096 --classes 10 \
  --warmup 3 --iterations 10 --output "$STATE/benchmark.json"
```

Jittor 即使在 CPU 上也会同步，防止把惰性图构建当成执行速度；CUDA 在计时边界同步。工具目前仅接入 CPU/CUDA。
