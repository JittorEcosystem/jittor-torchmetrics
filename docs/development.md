# 开发与维护

[中文](development.md) · [English](development.en.md)

本仓维护下游私有策略；通用数学和 Torch 语义修回 Jittor/compat。保留版本/源码校验与所有权回滚，复用官方 API。

```bash
python tools/upstream_inventory.py
python tools/support_matrix.py
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_package.py "$ARTIFACT_DIR"
```

host 执行器读取已安装的 `jittor-compat` 或显式的 `JITTOR_COMPAT_SOURCE`，不初始化原生框架。新工具包含快照篡改、运行时/设备错误、回退、缺少实际执行和无效证据的负向测试，CI 检查工具与 wheel/sdist 边界。

已有数值回归为 `tests/runtime/test_torchmetrics_compat.py`，host 在收集前明确排除。安装候选环境后用 `python -m pytest tests/runtime -q` 单独运行；此处未授予数值支持。

升级上游时从确切提交导入原件，保留许可证头和 fixtures，重建 SHA-256 lock、发现目录并使受影响支持记录失效。`python tools/upstream_inventory.py --update` 仅在逐文件字节校验后重建目录。原始报告和测速产物放仓外。

更新测试快照时同时导入完整官方 `examples/`，保留原文字节及摘要。Gallery 脚本在模块顶层执行，不要求包含 `__main__`。音频、图像、文本任务名称在 `support/tasks.json` 维护，支持表与验证页一起生成。

`support/tasks.json` 的键顺序是唯一维护的任务优先级：单测第一，随后是核心常用链路，再到专项集成和性能任务。两种语言的支持表与验证页遵循同一顺序。新增任务需在审查时明确排位，不按路径、译名或验证状态排序。
