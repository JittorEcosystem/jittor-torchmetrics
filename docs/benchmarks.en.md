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

## Execution modes

The main table is the **out-of-the-box result**: Jittor's default execution (lazy graph JIT with fused kernels; the harness records `execution_mode.graph_replay.engaged = false` — no `jt.graph_replay` capture, no step capture, no compile) against PyTorch eager. Both float32, neither compiled.

Compiled comparisons are a separate table. They wrap the same torchmetrics call in `torch.compile(fullgraph=True)` in the `default` and `reduce-overhead` modes. Dynamo rejections fail the task instead of silently falling back, and the harness refuses a timing unless `torch._dynamo` reports compiled calls actually executed (`stats.calls_captured > 0`) and Inductor emitted Triton kernels (`inductor.triton_bundler_save_kernel`, measured on a cold Inductor cache). Jittor has no `torch.compile` counterpart.

Compilability: `mse`, `perplexity`, `psnr` and `ssim` compile cleanly; `accuracy`, `precision`, `recall`, `f1` and `confusion_matrix` are rejected with `Unsupported method call`, and `auroc` / `mae` with `Data-dependent branching` (hard rejections under `fullgraph=True`, not graph breaks that fall back to eager).

## Method

```bash
python tools/benchmark_cuda.py --backend jittor --device cuda --output "$STATE/jittor.json"
python tools/benchmark_cuda.py --backend torch --device cuda --output "$STATE/torch.json"
python tools/benchmark_cuda.py --backend torch --device cuda --compile --compile-mode default \
  --output "$STATE/torch-compile-default.json"
python tools/benchmark_cuda.py --backend torch --device cuda --compile --compile-mode reduce-overhead \
  --output "$STATE/torch-compile-reduce-overhead.json"
```

Both sides fix torchmetrics 1.7.4, float32, seed 7 and identical workload sizes; inputs come from the same NumPy generator so each side scores byte-identical data. The Jittor side enables the CUDA backend with `JT_CUDA_KERNEL_MATH=strict`, and its runtime context verifies at exit that the backend fallback counter did not move. The reference disables TF32 and sets `float32_matmul_precision=highest`.

Each task performs one cold call recorded separately (cold start includes JIT compilation), then discards 5 warmup iterations and times 20 synchronized iterations, reporting median and p90. Timing excludes model loading, input creation and warmup; it does not measure peak memory or training throughput.

`python tools/benchmark.py` remains the lightweight single-task entry point (CPU or CUDA); `tools/benchmark_cuda.py` runs the full task matrix.

## CUDA results (out of the box: Jittor default vs PyTorch eager)

One NVIDIA GeForce RTX 4090; Jittor 2.0.2 (integration branch `dca98cfee`, CUDA 13.0 backend) and PyTorch 2.11.0+cu126 run back to back in the same Slurm job on the same GPU. Times are milliseconds; ratio = Jittor default / PyTorch eager, so a value above 1 means Jittor is slower.

| Task | Jittor median | Jittor p90 | PyTorch eager median | PyTorch eager p90 | Ratio |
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

Metrics use fused CUDA fast paths: `accuracy` / `precision` / `recall` / `f1` / `confusion_matrix` with float32, `top_k=1`, `ignore_index=None`, `multidim_average="global"` and `average="macro"` replace row formatting, `argmax`, `bincount` and several reductions with one argmax+confusion kernel; `mean_squared_error` / `mean_absolute_error` / `peak_signal_noise_ratio` use one elementwise-reduction kernel for float32, equal-shape, contiguous inputs, `num_outputs=1` (PSNR additionally needs numeric `data_range`, `base=10`, `elementwise_mean`, `dim=None`); `multilabel_auroc(average="macro", thresholds=None, ignore_index=None)` uses one sort+gather+cumsum vectorized ROC-area pass for float32 binary targets; `perplexity` uses one single-pass online-softmax kernel for [batch, seq, vocab] float32 logits with int64 targets and no ignore_index. Other options, CPU, other dtypes or non-contiguous inputs fall back; tie-heavy AUROC inputs with more than 0.1% adjacent equal scores also fall back to avoid the average-rank approximation. Values match the fallback path (`np.allclose`); PSNR differs by at most 5e-4 from float32 reduction order. Host contracts 137 passed and the runtime metric tests 18 passed.

Both sides agree numerically: most metrics within 1e-5 relative error, SSIM exactly, AUROC within about 6e-8. Raw JSON records are kept outside the checkout.

## PyTorch compiled reference (separate comparison)

Same inputs and timing protocol; `default` and `reduce-overhead` both use `torch.compile(fullgraph=True)`. Anti-fallback evidence: `compiled_calls` 6/18/16/58 (mse/perplexity/psnr/ssim) and 16/64/16/96 Triton kernels generated on a cold Inductor cache.

| Task | eager median | compile default | compile reduce-overhead |
|---|---:|---:|---:|
| `mse` | 0.080 | 0.105 | 0.132 |
| `perplexity` | 0.652 | 0.423 | 0.945 |
| `psnr` | 0.325 | 0.122 | 0.187 |
| `ssim` | 3.507 | 2.765 | 2.860 |
| `accuracy` / `precision` / `recall` / `f1` / `confusion_matrix` | — | not applicable (`Unsupported method call`) | not applicable (same) |
| `auroc` / `mae` | — | not applicable (`Data-dependent branching`) | not applicable (same) |

Compiling helps perplexity/psnr/ssim in `default` mode and hurts `mse`; `reduce-overhead` (CUDA graph replay) is slower than `default` for these small operator sequences.

## Notes and limitations

- **Previously blocked, now fixed**: AUROC and SSIM were not merely slow on the old pin (`cba7134`) — they were real bugs. AUROC's `cub_where` did not compile on CUDA 13 (CCCL 3 removed `cub::CountingInputIterator` / `cub::TransformInputIterator`), and SSIM's 11×11 depthwise convolution failed to launch with `cudaErrorLaunchOutOfResources`. Both were fixed on the integration branch (`8ceccd977` and `48f7cba04`). The rows above are direct measurements on the fixed head `dca98cfee` with no overlay.
- **Depthwise backward**: this table measures forward metrics only. The CUDA 13 compile fix for `depthwise_backward` is a follow-up (fork PR #23) and does not affect the SSIM / forward-convolution rows; its whole-model numerical residual is still under investigation.
- **Cold start**: each task records its first call in the process. Against an empty JIT cache, `accuracy` takes about 100.9 s, `auroc` about 162.9 s and `ssim` about 62.1 s; later tasks in the same cache pay only their own operators (`f1` 48.8 s, `perplexity` 46.0 s, `psnr` 43.1 s, `mse` 8.2 s, `mae` 4.1 s). Shared operators were already compiled by earlier tasks, so the first call of `precision`, `recall` and `confusion_matrix` is near zero. Reference cold starts are all below 1 s. Steady-state medians do not depend on the cold start.
- **Where the time goes**: with the fused metric kernels, Jittor is faster than PyTorch eager on accuracy (2.5×), precision (2.5×), recall (2.7×), f1 (2.4×), confusion_matrix (1.6×), AUROC (9.0×), perplexity (1.8×), PSNR (2.8×) and SSIM (1.07×); MSE/MAE are at parity (1.02×/1.01×). The remaining cost is per-operator dispatch and kernel launch; the fused metric paths are real kernel changes, not benchmark overlays.

## CPU

```bash
python tools/benchmark.py --backend jittor --device cpu --task accuracy --samples 4096 --classes 10 \
  --warmup 3 --iterations 10 --output "$STATE/benchmark.json"
```

Jittor is synchronized even on CPU to measure execution rather than lazy graph construction; CUDA is synchronized at timing boundaries. Tools currently support CPU/CUDA only.
