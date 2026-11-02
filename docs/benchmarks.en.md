# Common workload benchmarks

[中文](benchmarks.md) · [English](benchmarks.en.md)

| Task | Workload |
|---|---|
| `accuracy` | Multiclass macro accuracy |
| `f1` | Multiclass macro F1 |
| `mse` | Regression mean squared error |

```bash
python tools/benchmark.py --backend jittor --device cpu --task accuracy --samples 4096 --classes 10 \
  --warmup 3 --iterations 10 --output "$STATE/benchmark.json"
```

The reference command uses `--backend torch` in an independent environment. Fix upstream version, device, dtype, seed and workload sizes on both sides. Transformers additionally requires the same local checkpoint/revision; classification requires a classification checkpoint. No weights are downloaded.

The script records identity/versions, configuration, warmup count, synchronized iteration latencies, median/p95 and units per second. Jittor is synchronized even on CPU to measure execution rather than lazy graph construction. CUDA is synchronized at timing boundaries; Jittor fallback causes failure. Failed runs contain no valid aggregate speed claim.

Measurements exclude model loading, input creation and warmup. They do not measure peak memory, cold compilation, quality or full training throughput. Token throughput for prefill/classification counts input tokens; generation counts new tokens. Metric throughput counts samples. Tools currently support CPU/CUDA only; no performance numbers are claimed here.
