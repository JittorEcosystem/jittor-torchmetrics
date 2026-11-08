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

## 执行模式

主表是**开箱即用结果**：Jittor 默认执行（惰性图 + JIT 融合内核；harness 在 JSON 中记录 `execution_mode.graph_replay.engaged = false`，没有启用 `jt.graph_replay` 图回放、step capture 或编译），PyTorch 侧是默认 eager。两侧都是 float32，都不做 `torch.compile`。

编译对比单独成表：把同一个 torchmetrics 调用包进 `torch.compile(fullgraph=True)`，分别使用 `default` 和 `reduce-overhead` 模式。Dynamo 拒绝时会直接失败，不会静默回退；harness 还要求 `torch._dynamo` 的 `stats.calls_captured > 0` 且 Inductor 真正生成了 Triton 内核（`inductor.triton_bundler_save_kernel`，在冷的 Inductor 缓存下测得），否则拒绝该次计时。Jittor 没有 `torch.compile` 对应物。

可编译性：`mse`、`perplexity`、`psnr`、`ssim` 可以完整编译；`accuracy`、`precision`、`recall`、`f1`、`confusion_matrix` 被 Dynamo 以 `Unsupported method call` 拒绝，`auroc`、`mae` 以 `Data-dependent branching` 拒绝（`fullgraph=True` 下是硬拒绝，不是静默回退）。

## 测量方法

```bash
python tools/benchmark_cuda.py --backend jittor --device cuda --output "$STATE/jittor.json"
python tools/benchmark_cuda.py --backend torch --device cuda --output "$STATE/torch.json"
python tools/benchmark_cuda.py --backend torch --device cuda --compile --compile-mode default \
  --output "$STATE/torch-compile-default.json"
python tools/benchmark_cuda.py --backend torch --device cuda --compile --compile-mode reduce-overhead \
  --output "$STATE/torch-compile-reduce-overhead.json"
```

两侧固定 torchmetrics 1.7.4、float32、随机种子 7 与相同工作负载尺寸；输入由同一个 NumPy 生成器产生，保证两侧拿到字节一致的数据。Jittor 侧启用 CUDA 后端、`JT_CUDA_KERNEL_MATH=strict`，运行上下文在结束时校验后端回退计数为零；参考侧关闭 TF32 并设 `float32_matmul_precision=highest`。

每项任务先执行一次冷调用并单独记录（冷启动包含 JIT 编译），随后丢弃 5 次预热，在计时边界同步地计时 20 次，报告中位数与 p90。计时不含模型加载、输入创建与预热，不测峰值显存或训练吞吐。

`python tools/benchmark.py` 保留为单个任务的轻量入口（CPU 或 CUDA），`tools/benchmark_cuda.py` 运行完整任务矩阵。

## CUDA 结果（开箱即用：Jittor 默认 vs PyTorch eager）

单卡 NVIDIA GeForce RTX 4090；Jittor 2.0.2（集成分支 `dca98cfee`，CUDA 13.0 后端）与 PyTorch 2.11.0+cu126 在同一 Slurm 作业、同一张 GPU 上依次执行。单位为毫秒；比值 = Jittor 默认 / PyTorch eager，大于 1 表示 Jittor 更慢。

| 任务 | Jittor 中位数 | Jittor p90 | PyTorch eager 中位数 | PyTorch eager p90 | 比值 |
|---|---:|---:|---:|---:|---:|
| `accuracy` | 0.242 | 0.270 | 0.598 | 0.629 | 0.40 |
| `precision` | 0.237 | 0.246 | 0.592 | 0.622 | 0.40 |
| `recall` | 0.238 | 0.248 | 0.643 | 0.671 | 0.37 |
| `f1` | 0.253 | 0.259 | 0.607 | 0.616 | 0.42 |
| `confusion_matrix` | 0.115 | 0.122 | 0.180 | 0.190 | 0.64 |
| `auroc` | 1.400 | 1.436 | 12.621 | 13.513 | 0.11 |
| `mse` | 0.081 | 0.089 | 0.079 | 0.086 | 1.02 |
| `mae` | 0.082 | 0.086 | 0.081 | 0.091 | 1.01 |
| `perplexity` | 0.361 | 0.373 | 0.650 | 0.661 | 0.56 |
| `psnr` | 0.116 | 0.127 | 0.328 | 0.333 | 0.35 |
| `ssim` | 3.280 | 3.294 | 3.517 | 3.525 | 0.93 |

指标在 CUDA 上走融合快路径：`accuracy` / `precision` / `recall` / `f1` / `confusion_matrix` 在 float32、`top_k=1`、`ignore_index=None`、`multidim_average="global"`、`average="macro"` 时，由一次 argmax+confusion 内核替代逐行格式化、`argmax`、`bincount` 与多次归约；`mean_squared_error` / `mean_absolute_error` / `peak_signal_noise_ratio` 在 float32、同 shape、连续、`num_outputs=1`（PSNR 还要求数值 `data_range`、`base=10`、`elementwise_mean`、`dim=None`）时走一次逐元素归约内核；`multilabel_auroc(average="macro", thresholds=None, ignore_index=None)` 在 float32 二元目标上改用一次排序+gather+cumsum 的向量化 ROC 面积计算；`perplexity` 在 [batch, seq, vocab] float32、int64 target、无 ignore_index 时用一次单遍 online-softmax 内核计算交叉熵。其他参数、CPU、其他 dtype 或非连续输入回退原实现；相邻等分超过 0.1% 的 tie-heavy AUROC 输入也回退，避免平均秩近似误差。指标与回退路径逐项一致（`np.allclose`）；PSNR 因 float32 归约顺序差异在 5e-4 内。host 契约 137 passed、runtime 指标测试 18 passed。

两侧结果数值一致：多数指标相对误差 < 1e-5，SSIM 完全一致，AUROC 相差约 6e-8。原始 JSON 在检出目录之外保存。

## PyTorch 编译参考（单独对比）

同一组输入与计时协议；`default` / `reduce-overhead` 均为 `torch.compile(fullgraph=True)`。防伪校验：`compiled_calls` 6/18/16/58（mse/perplexity/psnr/ssim），冷 Inductor 缓存下生成的 Triton 内核数 16/64/16/96。

| 任务 | eager 中位数 | compile default | compile reduce-overhead |
|---|---:|---:|---:|
| `mse` | 0.080 | 0.105 | 0.132 |
| `perplexity` | 0.652 | 0.423 | 0.945 |
| `psnr` | 0.325 | 0.122 | 0.187 |
| `ssim` | 3.507 | 2.765 | 2.860 |
| `accuracy` / `precision` / `recall` / `f1` / `confusion_matrix` | — | 不适用（`Unsupported method call`） | 不适用（同左） |
| `auroc` / `mae` | — | 不适用（`Data-dependent branching`） | 不适用（同左） |

编译在 `default` 模式下让 perplexity/psnr/ssim 明显变快、`mse` 变慢；`reduce-overhead`（CUDA 图重放）对这批小算子调用反而比 `default` 慢。

## 说明与限制

- **曾经的阻塞与修复**：AUROC 和 SSIM 在旧 pin（`cba7134`）上不是慢，而是真实缺陷：AUROC 的 `cub_where` 在 CUDA 13 下无法编译（CCCL 3 移除了 `cub::CountingInputIterator` / `cub::TransformInputIterator`），SSIM 的 11×11 depthwise 卷积以 `cudaErrorLaunchOutOfResources` 失败。两者已在集成分支修复（`8ceccd977` 与 `48f7cba04`），本表是修复后的 head `dca98cfee` 上、没有 overlay 的直接测量。
- **depthwise 反向**：本表只测前向指标。`depthwise_backward` 的 CUDA 13 编译修复是后续 PR（fork #23），不影响本表中的 SSIM / 前向卷积；其整模型数值残差仍在调查中。
- **冷启动**：每个任务记录其在进程内的首次调用。空 JIT 缓存下，`accuracy` 首次调用约 100.9 秒、`auroc` 约 162.9 秒、`ssim` 约 62.1 秒；同一缓存内其它任务只支付自己新增算子的编译时间（`f1` 48.8 秒、`perplexity` 46.0 秒、`psnr` 43.1 秒、`mse` 8.2 秒、`mae` 4.1 秒）。共享算子已由前面的任务编译，因此 `precision`、`recall`、`confusion_matrix` 的首次调用接近零。参考侧冷启动均小于 1 秒。稳态中位数不受冷启动影响。
- **性能定位**：加入融合指标内核后，Jittor 在 accuracy（2.5×）、precision（2.5×）、recall（2.7×）、f1（2.4×）、confusion_matrix（1.6×）、AUROC（9.0×）、perplexity（1.8×）、PSNR（2.8×）和 SSIM（1.07×）上快于 PyTorch eager，MSE/MAE 基本持平（1.02×/1.01×）。剩余成本是逐算子派发与内核启动；融合指标路径是真实内核改动，不是基准覆盖层。

## CPU

```bash
python tools/benchmark.py --backend jittor --device cpu --task accuracy --samples 4096 --classes 10 \
  --warmup 3 --iterations 10 --output "$STATE/benchmark.json"
```

Jittor 即使在 CPU 上也会同步，防止把惰性图构建当成执行速度；CUDA 在计时边界同步。工具目前仅接入 CPU/CUDA。
