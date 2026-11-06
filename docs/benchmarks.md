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

单卡 NVIDIA GeForce RTX 4090；Jittor 2.0.2（commit `cba71342`，CUDA 13.0 后端）与 PyTorch 2.11.0+cu126 在同一 Slurm 作业、同一张 GPU 上依次执行。单位为毫秒；比值 = Jittor / PyTorch，大于 1 表示 Jittor 更慢。

| 任务 | Jittor 中位数 | Jittor p90 | PyTorch 中位数 | PyTorch p90 | 比值 | 冷启动 J / T（秒） |
|---|---:|---:|---:|---:|---:|---:|
| `accuracy` | 0.858 | 0.912 | 0.692 | 0.722 | 1.24 | 112.5 / 10.1 |
| `precision` | 0.840 | 0.958 | 0.684 | 0.699 | 1.23 | <0.01 / <0.01 |
| `recall` | 0.850 | 0.874 | 0.680 | 0.686 | 1.25 | <0.01 / <0.01 |
| `f1` | 0.892 | 0.912 | 0.708 | 0.716 | 1.26 | 54.9 / <0.01 |
| `confusion_matrix` | 0.285 | 0.298 | 0.203 | 0.214 | 1.41 | <0.01 / <0.01 |
| `auroc`（见说明） | 28.84 | 29.11 | 14.98 | 15.26 | 1.93 | 3.3 / 15.7 |
| `mse` | 0.105 | 0.124 | 0.091 | 0.110 | 1.16 | 9.2 / <0.01 |
| `mae` | 0.110 | 0.127 | 0.094 | 0.115 | 1.17 | 4.6 / 0.4 |
| `perplexity` | 0.967 | 0.985 | 0.679 | 0.692 | 1.42 | 54.3 / 1.5 |
| `psnr` | 0.558 | 0.579 | 0.358 | 0.375 | 1.56 | 53.0 / 2.7 |
| `ssim` | 未测（见说明） | — | 3.557 | 3.666 | — | — |

两侧结果数值一致（相对误差 < 1e-5；AUROC 误差 < 1e-7），原始 JSON 在检出目录之外保存。

## 说明与限制

- **冷启动**：每个任务记录其在进程内的首次调用。矩阵按表中顺序执行，`accuracy` 是首个任务，其 112.5 秒包含空 JIT 缓存下用 nvcc 编译所用到算子的时间；`f1`、`perplexity`、`psnr` 的数十秒来自各自新增算子。共享算子已由前面的任务编译，因此 `precision`、`recall`、`confusion_matrix` 的首次调用接近零。参考侧的冷启动只包含 CUDA 上下文与内核加载。稳态中位数不受冷启动影响。
- **AUROC**：固定版本的 Jittor 在 CUDA 13 下无法编译 `cub_where`——它使用了 CUDA 13 已移除的 `cub::CountingInputIterator` / `cub::TransformInputIterator`。表中的 AUROC 用任务级 overlay 测得：只把这两个迭代器替换为 thrust 的等价物，不改其它代码；未打补丁时该任务直接编译失败。上游修复前不应把此行视为开箱即用。
- **SSIM**：Jittor 本版本的 depthwise `conv2d`（`groups=channel`）在 CUDA 上以 `cudaErrorLaunchOutOfResources` 失败，1×1×32×32 也复现，因此 SSIM 无法测量；PSNR 不经过卷积，正常。普通 `groups=1` 卷积可用。
- **BLEU / ROUGE**：上游是字符串 + Python/NLTK 实现，不是 GPU 负载，未列入。
- **性能定位**：Jittor 在本矩阵上比 PyTorch 慢 1.16–1.93 倍。瓶颈是逐算子派发与内核启动开销（64k 样本下单次指标只有 6–20 个算子），而不是本仓库的适配补丁。对适配层 `_bincount` / `_safe_divide` 的候选改写做过交错 A/B：`reindex_reduce` 版 `_bincount` 在单独计时时 0.031 ms 对 0.053 ms，但并入 `accuracy`/`precision`/`f1` 后反而慢 8–38%（仅 `confusion_matrix` 快约 9%）；标量填充版 `_safe_divide` 在指标路径中也不更快。因此没有为速度改动语义，保留现有实现。

## CPU

```bash
python tools/benchmark.py --backend jittor --device cpu --task accuracy --samples 4096 --classes 10 \
  --warmup 3 --iterations 10 --output "$STATE/benchmark.json"
```

Jittor 即使在 CPU 上也会同步，防止把惰性图构建当成执行速度；CUDA 在计时边界同步。工具目前仅接入 CPU/CUDA。
