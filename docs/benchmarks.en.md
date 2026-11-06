# Common workload benchmarks

[中文](benchmarks.md)

## Workloads

| Task | Workload |
|---|---|
| `accuracy` | Multiclass macro accuracy |
| `precision` / `recall` / `f1` | Multiclass macro precision / recall / F1 |
| `confusion_matrix` | Multiclass confusion matrix (unnormalized) |
| `auroc` | Multilabel (20 labels) macro AUROC |
| `mse` / `mae` | Regression mean squared / absolute error |
| `perplexity` | Language-model perplexity (8×128 tokens, vocab 50257) |
| `psnr` / `ssim` | Image peak signal-to-noise ratio / structural similarity (32×3×256×256) |

## Comparison modes

Every main row is **default vs default**: Jittor's default execution (JIT fusion, zero backend fallback) against PyTorch's default eager execution; both float32, neither compiled. Jittor has no `torch.compile` counterpart, so the compiled column is a PyTorch-only reference.

The `torch.compile` reference wraps the same torchmetrics call in `torch.compile(fullgraph=True)` and records the steady-state median. Tasks that Dynamo rejects are marked "not applicable"; there is no silent fallback to eager. Among the compiled tasks, `mse` is slower than eager while `perplexity` / `psnr` / `ssim` are faster.

## Method

```bash
python tools/benchmark_cuda.py --backend jittor --device cuda --output "$STATE/jittor.json"
python tools/benchmark_cuda.py --backend torch --device cuda --compile --output "$STATE/torch-compile.json"
```

The reference side uses `--backend torch` in an independent environment. Both sides fix torchmetrics 1.7.4, float32, seed 7 and identical workload sizes; inputs come from the same NumPy generator so each side scores byte-identical data. The Jittor side enables the CUDA backend with `JT_CUDA_KERNEL_MATH=strict`, and its runtime context verifies at exit that the backend fallback counter did not move. The reference disables TF32 and sets `float32_matmul_precision=highest`.

Each task performs one cold call recorded separately (cold start includes JIT compilation), then discards 5 warmup iterations and times 20 synchronized iterations, reporting median and p90. Timing excludes model loading, input creation and warmup; it does not measure peak memory or training throughput. Throughput counts samples / tokens / images.

`python tools/benchmark.py` remains the lightweight single-task entry point (CPU or CUDA); `tools/benchmark_cuda.py` runs the full task matrix.

## CUDA results

One NVIDIA GeForce RTX 4090; Jittor 2.0.2 (integration branch `dca98cfee`, CUDA 13.0 backend) and PyTorch 2.11.0+cu126 run back to back in the same Slurm job on the same GPU. Times are milliseconds; ratio = Jittor default / PyTorch eager, so a value above 1 means Jittor is slower.

| Task | Jittor median | Jittor p90 | PyTorch eager median | PyTorch eager p90 | PyTorch torch.compile median | Ratio (Jittor / eager) |
|---|---:|---:|---:|---:|---:|---:|
| `accuracy` | 0.788 | 0.829 | 0.594 | 0.612 | not applicable¹ | 1.33 |
| `precision` | 0.770 | 0.799 | 0.584 | 0.590 | not applicable¹ | 1.32 |
| `recall` | 0.770 | 0.788 | 0.585 | 0.593 | not applicable¹ | 1.32 |
| `f1` | 0.806 | 0.826 | 0.604 | 0.611 | not applicable¹ | 1.34 |
| `confusion_matrix` | 0.270 | 0.293 | 0.175 | 0.187 | not applicable¹ | 1.54 |
| `auroc` | 27.470 | 27.624 | 12.612 | 12.644 | not applicable² | 2.18 |
| `mse` | 0.100 | 0.118 | 0.077 | 0.088 | 0.103 | 1.31 |
| `mae` | 0.103 | 0.114 | 0.081 | 0.091 | not applicable² | 1.26 |
| `perplexity` | 0.921 | 0.946 | 0.649 | 0.656 | 0.419 | 1.42 |
| `psnr` | 0.494 | 0.510 | 0.318 | 0.329 | 0.121 | 1.55 |
| `ssim` | 3.295 | 3.336 | 3.500 | 3.508 | 2.806 | 0.94 |

¹ `torch.compile(fullgraph=True)` rejected the graph with `Unsupported method call`; no silent fallback. ² Same, with `Data-dependent branching`.

Both sides agree numerically: most metrics within 1e-5 relative error, SSIM exactly, AUROC within about 6e-8. Raw JSON records are kept outside the checkout.

## Notes and limitations

- **Previously blocked, now fixed**: AUROC and SSIM were not merely slow on the old pin (`cba7134`) — they were real bugs. AUROC's `cub_where` did not compile on CUDA 13 (CCCL 3 removed `cub::CountingInputIterator` / `cub::TransformInputIterator`), and SSIM's 11×11 depthwise convolution failed to launch with `cudaErrorLaunchOutOfResources`. Both were fixed on the integration branch (`8ceccd977` and `48f7cba04`). The rows above are direct measurements on the fixed head `dca98cfee` with no overlay.
- **Depthwise backward**: this table measures forward metrics only. The CUDA 13 compile fix for `depthwise_backward` is a follow-up (fork PR #23) and does not affect the SSIM / forward-convolution rows; its whole-model numerical residual is still under investigation.
- **Cold start**: each task records its first call in the process. Against an empty JIT cache, `accuracy` takes about 100.9 s, `auroc` about 162.9 s and `ssim` about 62.1 s; later tasks in the same cache pay only their own operators (`f1` 48.8 s, `perplexity` 46.0 s, `psnr` 43.1 s, `mse` 8.2 s, `mae` 4.1 s). Shared operators were already compiled by earlier tasks, so the first call of `precision`, `recall` and `confusion_matrix` is near zero. Reference cold starts are all below 1 s. Steady-state medians do not depend on the cold start.
- **Where the time goes**: on default execution Jittor is mostly 1.26–2.18× slower than PyTorch eager; the exception is SSIM, where it is 0.94× (faster). The cost is per-operator dispatch and kernel launch, not this repository's adapter patches; candidate rewrites of the adapter's `_bincount` / `_safe_divide` were neutral or slower in interleaved A/B runs, so no semantics were changed for speed.

## CPU

```bash
python tools/benchmark.py --backend jittor --device cpu --task accuracy --samples 4096 --classes 10 \
  --warmup 3 --iterations 10 --output "$STATE/benchmark.json"
```

Jittor is synchronized even on CPU to measure execution rather than lazy graph construction; CUDA is synchronized at timing boundaries. Tools currently support CPU/CUDA only.
