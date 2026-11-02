# Jittor TorchMetrics

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **TorchMetrics** 提供 **Jittor + jittor-compat** 集成。安装并启用 Jittor 前端后，在已注明的支持范围内继续使用官方 `torchmetrics / torchmetrics.functional` API。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| TorchMetrics | 1.7.4 |
| Jittor / jittor-compat | 2.0.2 |
| 本 adapter | 2.0.0.dev1 （开发版） |

已通过 **49 项 host 契约与工具测试**。当前尚无已记录的官方候选端运行测试、设备数值验收或性能结果。[功能与芯片支持](docs/support.md) 将单测汇总为一行，与可执行示例并列；列入表格不等于支持通过。

## 开始使用

1. 按[安装与使用](docs/quickstart.md)安装配套依赖并启用 Jittor 前端。框架依赖自动安装，无需手动补丁。
2. 参考[固定版本的官方教程](docs/upstream-guide.md)与本仓最小示例，保持官方 API。
3. 确认功能边界后，按[测速指南](docs/benchmarks.md)测量常用任务。

## 文档

| 我要做什么 | 入口 |
|---|---|
| 安装并尝试运行 | [安装与使用](docs/quickstart.md) |
| 查询某功能、某芯片是否支持 | [功能与芯片支持](docs/support.md) |
| 查看选定配置与执行证据 | [验证记录](docs/validation.md) |
| 运行测试、查看当前验收 | [测试与验证](docs/testing.md) |
| 比较延迟与吞吐 | [测速](docs/benchmarks.md) |
| 升级适配或创建其他库的 adapter | [开发与维护](docs/development.md) |

## 仓库结构

```text
jittor_torchmetrics/  TorchMetrics 专属适配代码
upstream/             固定版本的官方测试、文档与来源校验
tests/                adapter 自身测试
examples/             最小官方 API 示例
support/              支持声明、当前测试证据及场景模板
tools/                测试、测速和维护工具
docs/                 面向使用者与维护者的文档
```

每个下游项目独立维护一个仓库；通用计算能力修回 Jittor，Torch 公共语义修回 compat。本仓的目录职责与维护方式可作为其他 adapter 的参考，支持声明必须由各项目自己的测试产生。

[许可证](LICENSE.txt) · [官方 TorchMetrics](https://github.com/Lightning-AI/torchmetrics)
