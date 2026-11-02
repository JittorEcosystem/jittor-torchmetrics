# 测试来源

[English](README.en.md)

host 契约来自 Jittor 提交 `0a23c2410cf3571e15200466b4caf4019f90d8cf` 的适配器测试，
属于受控集成测试，不是官方上游测试全集。

源码：[Jittor adapters](https://github.com/Jittor/jittor/tree/0a23c2410cf3571e15200466b4caf4019f90d8cf/adapters)。

数值回归来自同一提交的 `compat/tests/torch/test_torchmetrics_compat.py`；候选框架断言阻止原生 PyTorch 冒充 Jittor。
