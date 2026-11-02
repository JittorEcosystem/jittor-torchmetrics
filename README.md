# Jittor TorchMetrics

[English](README.en.md)

为 Jittor 前端提供固定版本的 TorchMetrics 接入，继续使用官方 `torchmetrics` API，通过公开的 `jittor.module_patches` 插件机制注册。

安装包：`jittor-torchmetrics`；Python 模块：`jittor_torchmetrics`；开发版本：`2.0.0.dev1`。配套 Jittor/jittor-compat 2.0.2，源码提交固定在 `compatibility.json`。

host 测试验证版本/源码拒绝、注册与生命周期行为，不代表整库、模型、硬件或性能验收。

- [安装与使用](docs/quickstart.md)
- [功能与芯片支持](docs/support.md)
- [开发与测试](docs/development.md)
- [官方教程](docs/upstream-guide.md)

```text
jittor_torchmetrics/  运行适配代码
tests/                 契约测试与 fixtures
docs/                  使用与维护文档
support/               验收场景模板
tools/                 host 执行器与打包检查
```
