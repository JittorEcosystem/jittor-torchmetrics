# 常用任务测速

[中文](benchmarks.md) · [English](benchmarks.en.md)

| 任务 | 工作负载 |
|---|---|
| `accuracy` | 多分类宏平均准确率 |
| `f1` | 多分类宏平均 F1 |
| `mse` | 回归均方误差 |

```bash
python tools/benchmark.py --backend jittor --device cpu --task accuracy --samples 4096 --classes 10 \
  --warmup 3 --iterations 10 --output "$STATE/benchmark.json"
```

参考侧在独立环境使用 `--backend torch`。两侧固定上游版本、设备、精度、随机种子与工作负载尺寸；Transformers 还需相同本地 checkpoint/revision，分类任务需分类模型权重。不自动下载权重。

脚本记录运行时/版本、配置、预热次数、同步后的单次耗时、中位数/p95 和每秒处理量。Jittor 即使在 CPU 上也会同步，防止把惰性图构建当成执行速度；CUDA 在计时边界同步，Jittor 回退会失败。失败记录不保留有效的汇总速度声明。

计时不含模型加载、输入创建和预热，不测峰值显存、首次编译、质量或完整训练吞吐。prefill/分类的 token 吞吐统计输入 token，生成统计新 token，指标统计样本数。工具目前仅接入 CPU/CUDA；此处不提供未经测量的性能数字。
