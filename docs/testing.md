# 测试与验证

[中文](testing.md) · [English](testing.en.md)

## 三种检查

- host 契约：受控 fixtures、注册/源码拒绝、所有权和工具负向测试，不执行原生框架。
- 官方测试：选择原始文件，保留原 conftest、fixtures 和断言；快照范围大于默认测试选择。
- 真实工作负载：模型/指标数值、设备和性能分别实际运行。

```bash
python tools/upstream_inventory.py
python -m pip install -r requirements/upstream.txt
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite smoke --evidence "$STATE/official-smoke.json"
```

可选套件：`smoke`, `regression`, `aggregation`.

可在选项后传入快照内测试路径或节点 ID，替换默认选择。`--device cuda` 检查 CUDA 身份和真实设备探针，但原始测试仍可能使用 CPU 或其他设备，需逐节点确认。ROCm/昇腾执行器尚未实现。

参考侧在独立环境中使用同版本上游库、原生 Torch 依赖和 `--backend torch`。执行器拒绝 shim 混入、版本或源码不匹配，不改上游断言。为了显式文件选择，清除官方可选 pytest addopts（doctest/插件选项），保留 conftest 和 fixtures。选中文件需要的离线资源、可选依赖需另行准备；缺失的前置条件记录为错误或跳过。

证据记录收集节点、各阶段结果、运行时身份和父进程回退计数。全部跳过/xfail 会使执行门禁失败。审查结果并按 [support 说明](../support/README.md) 更新。

## 代表性任务示例

每项支持任务由 `examples/` 下的代表脚本执行，脚本输出 `RESULT_JSON` 断言。候选记录必须与独立原生 PyTorch 环境用同一脚本、同一 checkpoint、输入与 seed 生成的参考记录在声明容差内一致：

```bash
python tools/run_example.py --backend jittor --device cpu \
  --script examples/text/rouge.py --upstream-example examples/text/rouge.py \
  --reference "$STATE/reference-rouge.json" --evidence "$STATE/official-rouge.json"
```

参考记录在独立参考环境中用 `--backend torch` 生成。执行器拒绝脚本字节、设备、后端或上游提交不匹配的记录；模型脚本从 `HF_HOME` 本地缓存加载。

执行器在运行前把所选设备设为默认设备；需要显式设备的脚本读取执行器发布的 `TASK_DEVICE`。因此 CPU 与 CUDA 配置使用同一份脚本字节。

## 本地 adapter 检查

以下受控场景检查私有 adapter 与工具边界。

- `accuracy`: 分类准确率
- `f1`: 精确率、召回率与 F1
- `regression`: 回归误差
- `aggregation`: 流式聚合
- `distributed`: 分布式指标
- `audio-image-text`: 音频、图像、文本指标

**代表配置验收**：每项任务在运行前选择当前硬件可执行的代表脚本、模型/checkpoint、dtype、device、容差及目标验收等级，并与相同配置的独立原生 PyTorch 参考比较。指标任务可不涉及模型/checkpoint，但须声明具体指标、输入和状态。以选定配置为验收范围。其他配置保持未验证；部分验证记录已覆盖的配置。

## 完整固定组件协议

原 Jittor 主仓组件门禁现在由本仓独立维护：MSE/MAE，2 个输入梯度；base 与 seed-7 扰动共 6 个张量、4 个独立进程。

```bash
python tools/provision_component.py --state-root "$STATE/component" \
  --jittor-source "$JITTOR_SOURCE" --run
```

准备工具固定官方源码提交与 wheel 字节，创建独立 candidate/oracle 环境，解析并保存
依赖锁，再运行 `tools/run_component_gate.py`。协议保留固定权重、完整输出和参数/输入
梯度比较、实际设备观察、零 fallback、源码哈希与独立真实 PyTorch 二进制身份。产物必须位于两个仓库之外。显式 Jittor 源码是被测框架，
不加载主仓私有测试文件；两个源码仓库必须干净且已提交。`--source-cache` 可复用精确
匹配的干净上游 Git checkout；依赖准备仍需访问包索引，数值执行阶段离线。

已准备好的 CPU/CUDA 解释器可直接运行：

```bash
python tools/run_component_gate.py --jittor-source "$JITTOR_SOURCE" \
  --candidate-python "$CANDIDATE_PYTHON" --oracle-python "$ORACLE_PYTHON" \
  --device cpu --checkout "$UPSTREAM_SOURCE" --wheel "$UPSTREAM_WHEEL" \
  --output "$STATE/evidence" --cache-root "$STATE/benchmark-cache"
```

`component.yml` 定时/手工工作流执行 CPU 验收。CUDA 要求明确分配一张卡并使用匹配的
CUDA oracle；该协议尚不接受 ROCm/NPU。完整协议通过后更新支持证据。

### 重新核验已保存的组件证据

在原始集成与核心提交的干净 checkout 中，保留原始数组、JSON、固定上游 checkout、wheel 与两个解释器的实际安装目录：

```bash
python tools/protocol/collect_component_scorecard.py --jittor-source "$JITTOR_SOURCE" \
  --upstream "torchmetrics=$UPSTREAM" --wheel "torchmetrics=$WHEEL" \
  --run "torchmetrics=$MEASUREMENTS" --platform "cpu=$PLATFORM_JSON" \
  --baseline "$INTEGRATION_SHA" --report docs/testing.md \
  --command "$ORIGINAL_COMMAND" --output "$STATE/revalidated.json"
```

该入口重新校验来源、原始数值、完整阶段与独立进程；缺文件、重复输入、错误提交或损坏数据均失败，且不覆盖旧输出。结果只接受本仓固定组件，使用真实的 `evidence.gate.entrypoint` / `case` / `device` 标识，不是官方 pytest 节点，也不自动升级支持表。

## 验收标准与状态含义

**未验证**表示所需深度的证据待完成。**失败**表示实际执行违反了声明的断言；**阻塞**表示前置条件阻止执行；**不适用**必须写明场景理由（例如纯推理声明不要求反向）。

| 深度 | 所需证据 |
|---|---|
| Host | 仅工具、fixture、元数据与打包契约，不是数值或设备验收。 |
| L1：可执行 | 在声明设备上真实调用官方 API，完成且无错误。 |
| L2：数值一致 | 独立原生 PyTorch 参考使用相同上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype 和设备。按场景比较前向输出/logits/loss；指标库比较输出与累积状态。可微或训练声明还必须比较全部相关输入梯度与参数梯度，包括 None/零/NaN/Inf 语义一致。逐 dtype 声明 atol/rtol，不要求逐位相等；纯推理的反向可注明理由后标为不适用。 |
| L3：可训练 | 在 L2 基础上比较多步 loss、参数与优化器状态轨迹；声明保存/恢复能力时，还需验证 save/reload 后继续训练。单次前向反向或仅 loss 下降不足。 |
| L4：性能验收 | 满足所需正确性深度，再用真实规模任务、同步预热测量、峰值内存、独立基线和预先声明的阈值验收；只有计时结果不足。 |

**各适用等级都要求真实设备 placement 与零 fallback。**CPU 对比原生 CPU；CUDA、ROCm、Ascend 分别绑定具体实测硬件。记录每个测试节点及子进程的真实设备。

`bounded_pass` 表示记录中的节点通过其官方断言。
