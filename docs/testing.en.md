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

**Representative-configuration acceptance**: Before execution, choose a representative script, model/checkpoint, dtype, device, tolerances and target acceptance level that the current hardware can run, then compare against an independent native PyTorch reference with the same configuration. Metric tasks may omit a model/checkpoint but must identify the metric, inputs and state. Passing every script or model in a directory is not required. Unselected configurations or those without suitable hardware remain unverified, are not failures and do not block acceptance of the selected representative configuration. A pass applies only to the recorded configuration, not other models. “Partial” describes limited task coverage, not failure of the representative configuration.

## Complete fixed component protocol

The former Jittor main-repository component gate is now self-contained here:
MSE/MAE and both input gradients: 6 tensor comparisons across base and seed-7 perturbation, in 4 independent workers. This scope does not imply whole-library coverage.

```bash
python tools/provision_component.py --state-root "$STATE/component" \
  --jittor-source "$JITTOR_SOURCE" --run
```

The provisioner pins official upstream Git and wheel identities, creates separate
candidate/oracle environments, resolves and saves their package locks, and runs
`tools/run_component_gate.py`. It preserves fixed weights, full output and
parameter/input gradient checks, actual device observations, zero fallback,
source hashes, independent binary PyTorch identity and the TensorDict training
trajectory. Output must be outside both checkouts. The explicit Jittor source is
the framework under test; no Jittor private test files are loaded. Both source
checkouts must be clean and committed. `--source-cache` accepts an exact clean
upstream checkout for offline Git reuse; package provisioning still needs the
package indexes. Runtime measurement is offline.

For already provisioned CPU/CUDA interpreters:

```bash
python tools/run_component_gate.py --jittor-source "$JITTOR_SOURCE" \
  --candidate-python "$CANDIDATE_PYTHON" --oracle-python "$ORACLE_PYTHON" \
  --device cpu --checkout "$UPSTREAM_SOURCE" --wheel "$UPSTREAM_WHEEL" \
  --output "$STATE/evidence" --cache-root "$STATE/benchmark-cache"
```

The scheduled/manual `component.yml` workflow runs CPU acceptance. CUDA requires
one explicitly allocated device and a matching CUDA oracle. ROCm/NPU are not
accepted by this protocol yet. Host tests validate evidence rejection, not
numerical/device support. Migration does not relabel old results as fresh runs;
update support evidence only after the complete protocol succeeds.

### Revalidate retained component evidence

Use clean checkouts at the original integration and core commits. Retain raw arrays/JSON, the fixed upstream checkout and wheel, and the actual installed prefixes of both interpreters:

```bash
python tools/protocol/collect_component_scorecard.py --jittor-source "$JITTOR_SOURCE" \
  --upstream "torchmetrics=$UPSTREAM" --wheel "torchmetrics=$WHEEL" \
  --run "torchmetrics=$MEASUREMENTS" --platform "cpu=$PLATFORM_JSON" \
  --baseline "$INTEGRATION_SHA" --report docs/testing.en.md \
  --command "$ORIGINAL_COMMAND" --output "$STATE/revalidated.json"
```

The command rechecks source identity, raw numerical fields, every phase and independent processes. Missing files, duplicate inputs, wrong commits and corrupt data fail; existing output is never overwritten. Acceptance covers only this repository's fixed component. `evidence.gate.entrypoint` / `case` / `device` identify the actual launcher and scenario, not an official pytest node or an automatic support-table upgrade.
