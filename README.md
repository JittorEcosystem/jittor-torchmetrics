# Jittor TorchMetrics

[中文](README.md) · [English](README.en.md)

通过 **Jittor + jittor-compat** 使用固定版本的 **TorchMetrics** 官方 API。本仓维护库专属集成、官方测试输入、验收记录与常用任务测速。

| 组件 | 版本 |
|---|---|
| torchmetrics | 1.7.4 |
| Jittor / jittor-compat | 2.0.2 |
| jittor-torchmetrics | 2.0.0.dev1 |

已检查 host/工具契约。官方测试与测速均有执行入口，但当前没有已验收的候选端设备运行或性能数字；使用功能前请查看[支持表](docs/support.md)。

- [安装](docs/quickstart.md)
- [支持范围](docs/support.md)
- [测试](docs/testing.md)
- [测速](docs/benchmarks.md)
- [官方教程](docs/upstream-guide.md)
- [维护](docs/development.md)

```text
jittor_torchmetrics/  运行集成
tests/                host 与运行时回归
upstream/             官方原件、来源锁与发现目录
support/              范围、证据与场景模板
examples/             官方 API 示例
tools/                测试、测速与一致性检查
docs/                 使用与维护
```

[支持表](docs/support.md) 先展示自动发现的官方能力分组及可展开的完整来源条目，本仓 adapter/工具场景另列附表。发现功能不等于验收通过。
