# 测试与验证

[中文](testing.md) · [English](testing.en.md)

## 三种检查

- host 契约：受控 fixtures、注册/源码拒绝、所有权和工具负向测试，不执行原生框架。
- 官方测试：选择原始文件，保留原 conftest、fixtures 和断言；快照范围大于默认测试选择。
- 真实工作负载：模型/指标数值、设备和性能分别实际运行；导入成功不能代替验收。

```bash
python tools/upstream_inventory.py
python -m pip install -r requirements/upstream.txt
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite smoke --evidence "$STATE/official-smoke.json"
```

可选套件：`smoke`, `regression`, `aggregation`.

可在选项后传入快照内测试路径或节点 ID，替换默认选择。`--device cuda` 检查 CUDA 身份和真实设备探针，但原始测试仍可能使用 CPU 或其他设备，需逐节点确认。探针通过不代表整套测试都在指定设备执行。ROCm/昇腾执行器尚未实现。

参考侧在独立环境中使用同版本上游库、原生 Torch 依赖和 `--backend torch`。执行器拒绝 shim 混入、版本或源码不匹配，不改上游断言。为了显式文件选择，清除官方可选 pytest addopts（doctest/插件选项），保留 conftest 和 fixtures。选中文件需要的离线资源、可选依赖需另行准备；缺前置仍显示错误/跳过，不能算支持。

证据记录收集节点、各阶段结果、运行时身份和父进程回退计数。全部跳过/xfail 会使执行门禁失败。退出码成功不会自动更新支持，需审查结果并按 [support 说明](../support/README.md) 更新。本次模板完善没有授予官方运行时测试验收。

## 本地 adapter 检查

以下受控场景只检查私有 adapter 与工具边界，不授予官方设备支持。

- `accuracy`: 分类准确率
- `f1`: 精确率、召回率与 F1
- `regression`: 回归误差
- `aggregation`: 流式聚合
- `distributed`: 分布式指标
- `audio-image-text`: 音频、图像、文本指标

**代表配置验收**：每项任务在运行前选择当前硬件可执行的代表脚本、模型/checkpoint、dtype、device、容差及目标验收等级，并与相同配置的独立原生 PyTorch 参考比较。指标任务可不涉及模型/checkpoint，但须声明具体指标、输入和状态。无需跑通整个目录的所有脚本或模型；未选择或缺少硬件的配置保持未验证，不记为失败，也不阻塞已选代表配置的验收。通过结论仅覆盖记录的配置，不外推其他模型。“部分”表示任务覆盖范围有限，不表示代表配置验收失败。
