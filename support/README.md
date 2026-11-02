# 支持记录

[中文](README.md) · [English](README.en.md)

`scope.json` 定义场景及设备声明；`results.json` 保存当前 host 和已接收的官方执行证据；`case.template.json` 用于新增场景；`upstream-suites.json` 选择常用官方测试文件，选择不等于验收。

审查真实结果后，导入对应场景并填写具体硬件：

```bash
python tools/support_matrix.py --record "$STATE/official-smoke.json" \
  --case CASE_ID --device cpu --hardware HARDWARE_MODEL
```

导入器要求 Jittor 身份、匹配的上游/框架源码和集成包版本、非空实际 call 通过节点、成功的 setup/teardown、无跳过/xfail/收集错误且回退计数不变。支持表只声明记录的节点通过。仍需审查每个测试的实际 placement；父进程探针不能证明整套测试都在指定设备执行，不能把 CPU 测试改标成 GPU 支持。

使用模板添加未验证场景，再运行 `python tools/support_matrix.py --update`。不手改生成的 `docs/support*.md`。历史由 Git 保存，原始结果放仓外。

`--hardware` 必须与执行记录实际采集的 `hardware` 字段完全一致；导入器同时绑定探针设备、框架版本及集成源码哈希。

`upstream_features` 是官方能力范围；`cases` 保留 adapter/工具附表。`--update` 将新条目设为未验证，保留已有证据与限制。来源消失的条目必须显式审查删除；普通 CI 拒绝缺行及过期表。只有文档/注册表依据的条目，需先添加审查过的原始测试路径再导入证据。节点通过不代表所有模型、精度或设备组合通过。
