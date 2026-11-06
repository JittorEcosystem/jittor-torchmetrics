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

## Method

```bash
python tools/benchmark_cuda.py --backend jittor --device cuda --output "$STATE/jittor.json"
```

The reference side uses `--backend torch` in an independent environment. Both sides fix torchmetrics 1.7.4, float32, seed 7 and identical workload sizes; inputs come from the same NumPy generator so each side scores byte-identical data. The Jittor side enables the CUDA backend with `JT_CUDA_KERNEL_MATH=strict`, and its runtime context verifies at exit that the backend fallback counter did not move. The reference disables TF32 and sets `float32_matmul_precision=highest`.

Each task performs one cold call recorded separately (cold start includes JIT compilation), then discards 5 warmup iterations and times 20 synchronized iterations, reporting median and p90. Timing excludes model loading, input creation and warmup; it does not measure peak memory or training throughput. Throughput counts samples / tokens / images.

`python tools/benchmark.py` remains the lightweight single-task entry point (CPU or CUDA); `tools/benchmark_cuda.py` runs the full task matrix.

## CUDA results

One NVIDIA GeForce RTX 4090; Jittor 2.0.2 (commit `cba71342`, CUDA 13.0 backend) and PyTorch 2.11.0+cu126 run back to back in the same Slurm job on the same GPU. Times are milliseconds; ratio = Jittor / PyTorch, so a value above 1 means Jittor is slower.

| Task | Jittor median | Jittor p90 | PyTorch median | PyTorch p90 | Ratio | Cold start J / T (s) |
|---|---:|---:|---:|---:|---:|---:|
| `accuracy` | 0.858 | 0.912 | 0.692 | 0.722 | 1.24 | 112.5 / 10.1 |
| `precision` | 0.840 | 0.958 | 0.684 | 0.699 | 1.23 | <0.01 / <0.01 |
| `recall` | 0.850 | 0.874 | 0.680 | 0.686 | 1.25 | <0.01 / <0.01 |
| `f1` | 0.892 | 0.912 | 0.708 | 0.716 | 1.26 | 54.9 / <0.01 |
| `confusion_matrix` | 0.285 | 0.298 | 0.203 | 0.214 | 1.41 | <0.01 / <0.01 |
| `auroc` (see notes) | 28.84 | 29.11 | 14.98 | 15.26 | 1.93 | 3.3 / 15.7 |
| `mse` | 0.105 | 0.124 | 0.091 | 0.110 | 1.16 | 9.2 / <0.01 |
| `mae` | 0.110 | 0.127 | 0.094 | 0.115 | 1.17 | 4.6 / 0.4 |
| `perplexity` | 0.967 | 0.985 | 0.679 | 0.692 | 1.42 | 54.3 / 1.5 |
| `psnr` | 0.558 | 0.579 | 0.358 | 0.375 | 1.56 | 53.0 / 2.7 |
| `ssim` | not measured (see notes) | — | 3.557 | 3.666 | — | — |

Both sides agree numerically (relative error < 1e-5; AUROC < 1e-7). Raw JSON records are kept outside the checkout.

## Notes and limitations

- **Cold start**: each task records its first call in the process. The matrix runs in table order, so `accuracy` is first and its 112.5 s covers nvcc JIT compilation of the operators it needs against an empty cache; the tens of seconds under `f1`, `perplexity` and `psnr` are those tasks' additional operators. Shared operators were already compiled by earlier tasks, so the first call of `precision`, `recall` and `confusion_matrix` is near zero. The reference side's cold start only covers CUDA context and kernel loading. Steady-state medians do not depend on the cold start.
- **AUROC**: the pinned Jittor build cannot compile `cub_where` with CUDA 13 — it uses the removed `cub::CountingInputIterator` / `cub::TransformInputIterator`. The AUROC row was measured with a task-scoped overlay that replaces only those two iterators with their thrust equivalents and changes nothing else; without the patch the task fails to compile. Do not read this row as out-of-the-box support before the upstream fix.
- **SSIM**: this Jittor build's depthwise `conv2d` (`groups=channel`) fails on CUDA with `cudaErrorLaunchOutOfResources`, reproducible at 1×1×32×32, so SSIM cannot be measured. PSNR does not use convolution and runs; plain `groups=1` convolution also works.
- **BLEU / ROUGE**: the upstream implementations are string-based Python/NLTK code, not GPU workloads, so they are not listed.
- **Where the time goes**: Jittor is 1.16–1.93× slower on this matrix. The cost is per-operator dispatch and kernel launch (a 64k-sample metric is only 6–20 operators), not this repository's adapter patches. Candidate rewrites of the adapter's `_bincount` / `_safe_divide` were measured with interleaved A/B runs: the `reindex_reduce` form of `_bincount` is 0.031 ms vs 0.053 ms in isolation but 8–38% slower once used inside `accuracy`/`precision`/`f1` (only `confusion_matrix` is ~9% faster); the scalar-fill `_safe_divide` is not faster in the metric path either. No semantics were changed for speed.

## CPU

```bash
python tools/benchmark.py --backend jittor --device cpu --task accuracy --samples 4096 --classes 10 \
  --warmup 3 --iterations 10 --output "$STATE/benchmark.json"
```

Jittor is synchronized even on CPU to measure execution rather than lazy graph construction; CUDA is synchronized at timing boundaries. Tools currently support CPU/CUDA only.
