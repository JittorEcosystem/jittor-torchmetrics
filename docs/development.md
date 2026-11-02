# 开发与测试

[中文](development.md) · [English](development.en.md)

本仓只负责库私有策略。通用算子修回 Jittor，公开 Torch 语义和插件机制修回 jittor-compat。保留版本/源码校验以及回滚所有权约束。

```bash
python -m pip install pytest==7.4.4 build setuptools wheel
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_package.py "$ARTIFACT_DIR"
```

host 测试读取已安装的 `jittor-compat` 文件，不导入原生 Jittor。也可显式设置 `JITTOR_COMPAT_SOURCE` 指向兼容层包源码，不猜测同级主仓目录。fixtures 是受控输入，不是完整官方测试。CI 仅执行 host 和打包检查。

迁移的数值回归在 `tests/runtime/test_torchmetrics_compat.py`；安装 Jittor 前端和 TorchMetrics 后运行 `python -m pytest tests/runtime -q`。host 执行器在收集前排除该目录。缺少前置会失败，原生 PyTorch 不能冒充候选端；本次迁移未执行此数值回归。

原始日志、产物和 JIT 缓存放仓外。候选/参考使用独立解释器，设备使用独立缓存；只有在声明硬件上的真实执行才能更新设备支持。

当前 host 验证：**7 项通过**，零跳过，Python 3.11、pytest 7.4.4 与固定的兼容层源码。运行 `python tools/run_host_tests.py` 复现；数量包含打包/导入与边界契约，不仅是下游行为测试。
