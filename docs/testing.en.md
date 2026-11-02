# Testing and validation

[中文](testing.md) · [English](testing.en.md)

## Three different checks

- Host contracts: controlled fixtures, registration/source rejection, ownership and tool negative cases. No native framework execution.
- Official tests: selected original files with original conftest, fixtures and assertions. The snapshot is broader than the selected suites.
- Real workloads: model/metric numerics, devices and performance require independent executions; importing a library proves none of them.

```bash
python tools/upstream_inventory.py
python -m pip install -r requirements/upstream.txt
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite smoke --evidence "$STATE/official-smoke.json"
```

Available suites: `smoke`, `regression`, `aggregation`.

Pass explicit snapshot paths/node IDs after options to replace the selection. `--device cuda` verifies the CUDA runtime and a real device probe, but original tests may still use CPU or other devices; inspect each accepted node. GPU probe success is not whole-suite placement proof. ROCm/Ascend runners are not implemented.

Run reference tests with `--backend torch` in a separate environment containing the same upstream version. Install its native Torch requirements independently. The runner rejects shim contamination and package-version/source mismatches. It does not modify upstream assertions. Optional upstream pytest addopts (doctests/plugins) are cleared for explicit file selection; conftest and fixtures remain active. Offline assets or optional packages required by a chosen file must be prepared; missing prerequisites remain errors/skips, never support.

Evidence records collected nodes, per-phase outcomes, runtime identity and parent fallback counters. An all-skipped/xfail run fails the execution gate. A successful exit alone does not update support; review results and follow [support records](../support/README.en.md). No official runtime suite has been accepted by this template update.

## Local adapter checks

These controlled cases validate private adapter and tooling boundaries only; they do not grant official device support.

- `accuracy`: Classification accuracy
- `f1`: Precision/recall/F1
- `regression`: Regression errors
- `aggregation`: Streaming aggregation
- `distributed`: Distributed metrics
- `audio-image-text`: Audio/image/text metrics
