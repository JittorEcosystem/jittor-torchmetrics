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

## 比较口径

表中所有主行都是**默认对默认**：Jittor 使用默认执行方式（JIT 融合，后端回退计数为零），PyTorch 使用默认 eager 执行；两侧都是 float32，都不做 `torch.compile`。Jittor 本身没有 `torch.compile` 对应物，因此 `torch.compile` 只能作为 PyTorch 侧的参考列。

参考列的 `torch.compile` 用 `fullgraph=True` 包装同一个 torchmetrics 调用，记录稳态中位数；被 Dynamo 拒绝的任务标为“不适用”，不会静默回退到 eager。可编译的任务里，`mse` 比 eager 慢，`perplexity` / `psnr` / `ssim` 更快。

## 测量方法

```bash
python tools/benchmark_cuda.py --backend jittor --device cuda --output "$STATE/jittor.json"
python tools/benchmark_cuda.py --backend torch --device cuda --compile --output "$STATE/torch-compile.json"
```

参考侧在独立环境使用 `--backend torch`。两侧固定 torchmetrics 1.7.4、float32、随机种子 7 与相同工作负载尺寸；输入由同一个 NumPy 生成器产生，保证两侧拿到字节一致的数据。Jittor 侧启用 CUDA 后端、`JT_CUDA_KERNEL_MATH=strict`，运行上下文在结束时校验后端回退计数为零；参考侧关闭 TF32 并设 `float32_matmul_precision=highest`。

每项任务先执行一次冷调用并单独记录（冷启动包含 JIT 编译），随后丢弃 5 次预热，在计时边界同步地计时 20 次，报告中位数与 p90。计时不含模型加载、输入创建与预热，不测峰值显存或训练吞吐。指标吞吐按样本 / token / 图像计数。

`python tools/benchmark.py` 保留为单个任务的轻量入口（CPU 或 CUDA），`tools/benchmark_cuda.py` 运行完整任务矩阵。

## CUDA 结果

单卡 NVIDIA GeForce RTX 4090；Jittor 2.0.2（集成分支 `dca98cfee`，CUDA 13.0 后端）与 PyTorch 2.11.0+cu126 在同一 Slurm 作业、同一张 GPU 上依次执行。单位为毫秒；比值 = Jittor 默认 / PyTorch eager，大于 1 表示 Jittor 更慢。

| 任务 | Jittor 中位数 | Jittor p90 | PyTorch eager 中位数 | PyTorch eager p90 | PyTorch torch.compile 中位数 | 比值（Jittor / eager） |
|---|---:|---:|---:|---:|---:|---:|
| `accuracy` | 0.788 | 0.829 | 0.594 | 0.612 | 不适用¹ | 1.33 |
| `precision` | 0.770 | 0.799 | 0.584 | 0.590 | 不适用¹ | 1.32 |
| `recall` | 0.770 | 0.788 | 0.585 | 0.593 | 不适用¹ | 1.32 |
| `f1` | 0.806 | 0.826 | 0.604 | 0.611 | 不适用¹ | 1.34 |
| `confusion_matrix` | 0.270 | 0.293 | 0.175 | 0.187 | 不适用¹ | 1.54 |
| `auroc` | 27.470 | 27.624 | 12.612 | 12.644 | 不适用² | 2.18 |
| `mse` | 0.100 | 0.118 | 0.077 | 0.088 | 0.103 | 1.31 |
| `mae` | 0.103 | 0.114 | 0.081 | 0.091 | 不适用² | 1.26 |
| `perplexity` | 0.921 | 0.946 | 0.649 | 0.656 | 0.419 | 1.42 |
| `psnr` | 0.494 | 0.510 | 0.318 | 0.329 | 0.121 | 1.55 |
| `ssim` | 3.295 | 3.336 | 3.500 | 3.508 | 2.806 | 0.94 |

¹ `torch.compile(fullgraph=True)` 被 Dynamo 拒绝：`Unsupported method call`，不存在静默回退。² 同上是 `Data-dependent branching`。

两侧结果数值一致：多数指标相对误差 < 1e-5，SSIM 完全一致，AUROC 相差约 6e-8。原始 JSON 在检出目录之外保存。

## 说明与限制

- **曾经的阻塞与修复**：AUROC 和 SSIM 在旧 pin（`cba7134`）上不是慢，而是真实缺陷：AUROC 的 `cub_where` 在 CUDA 13 下无法编译（CCCL 3 移除了 `cub::CountingInputIterator` / `cub::TransformInputIterator`），SSIM 的 11×11 depthwise 卷积以 `cudaErrorLaunchOutOfResources` 失败。两者已在集成分支修复（`8ceccd977` 与 `48f7cba04`），本表是修复后的 head `dca98cfee` 上、没有 overlay 的直接测量。
- **depthwise 反向**：本表只测前向指标。`depthwise_backward` 的 CUDA 13 编译修复是后续 PR（fork #23），不影响本表中的 SSIM / 前向卷积；其整模型数值残差仍在调查中。
- **冷启动**：每个任务记录其在进程内的首次调用。空 JIT 缓存下，`accuracy` 首次调用约 100.9 秒、`auroc` 约 162.9 秒、`ssim` 约 62.1 秒；同一缓存内其它任务只支付自己新增算子的编译时间（`f1` 48.8 秒、`perplexity` 46.0 秒、`psnr` 43.1 秒、`mse` 8.2 秒、`mae` 4.1 秒）。共享算子已由前面的任务编译，因此 `precision`、`recall`、`confusion_matrix` 的首次调用接近零。参考侧冷启动均小于 1 秒。稳态中位数不受冷启动影响。
- **性能定位**：Jittor 默认执行在本矩阵上大多比 PyTorch eager 慢 1.26–2.18 倍，唯一更快的是 SSIM（0.94 倍）。瓶颈是逐算子派发与内核启动开销，而不是本仓库的适配补丁；对适配层 `_bincount` / `_safe_divide` 的候选改写做过交错 A/B，结果中性或更慢，因此没有为速度改动语义。

## CPU

```bash
python tools/benchmark.py --backend jittor --device cpu --task accuracy --samples 4096 --classes 10 \
  --warmup 3 --iterations 10 --output "$STATE/benchmark.json"
```

Jittor 即使在 CPU 上也会同步，防止把惰性图构建当成执行速度；CUDA 在计时边界同步。工具目前仅接入 CPU/CUDA。
