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

Evidence records collected nodes, per-phase outcomes, runtime identity and parent fallback counters. An all-skipped/xfail run fails the execution gate. A successful exit alone does not update support; review results and follow [support records](../support/README.en.md).

## Local adapter checks

These controlled cases validate private adapter and tooling boundaries only.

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
accepted by this protocol yet. Update support evidence after the complete protocol succeeds.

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

## Acceptance criteria and status meanings

**Unverified** means matching evidence is absent or does not reach the required depth; it does not mean unsupported. **Failure** means an executed check violated its stated assertion. **Blocked** means a prerequisite prevented execution. **Not applicable** requires a scenario-specific reason (for example, no backward requirement for a pure inference claim).

| Depth | Required evidence |
|---|---|
| Host | Tool, fixture, metadata and package contracts only; no numerical or device acceptance. |
| L1: execution | The actual official API completes without errors on the claimed device. Import/collection alone is insufficient; successful execution does not establish numerical agreement. |
| L2: numerical agreement | An independent native PyTorch reference uses the same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss as applicable; metrics require outputs and accumulated state. Differentiable/training claims also compare all relevant input and parameter gradients, including matching None/zero/NaN/Inf semantics. Declare per-dtype atol/rtol; agreement need not be bitwise equality. Inference-only backward may be not applicable with a reason. |
| L3: training | L2 plus multi-step loss, parameter and optimizer-state trajectories; include save/reload continuation wherever claimed. A single forward/backward or decreasing loss alone is insufficient. |
| L4: performance | Correctness at the required depth plus realistic workload sizes, synchronized warm measurements, peak memory, independent baselines and declared acceptance thresholds. Merely recording timings is insufficient. |

**Device placement and zero fallback are mandatory at every applicable level**, not a final badge. Compare CPU with native CPU; CUDA, ROCm and Ascend each need separate evidence on exact recorded hardware. A parent-process device probe cannot prove every node or subprocess placement. Host-only checks cannot claim any device level.

`bounded_pass` means the recorded nodes passed their official assertions.
