# Testing and validation

[中文](testing.md) · [English](testing.en.md)

## Three different checks

- Host contracts: controlled fixtures, registration/source rejection, ownership and tool negative cases. No native framework execution.
- Official tests: selected original files with original conftest, fixtures and assertions. The snapshot is broader than the selected suites.
- Real workloads: model/metric numerics, devices and performance require independent executions.

```bash
python tools/upstream_inventory.py
python -m pip install -r requirements/upstream.txt
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite smoke --evidence "$STATE/official-smoke.json"
```

Available suites: `smoke`, `regression`, `aggregation`.

Pass explicit snapshot paths/node IDs after options to replace the selection. `--device cuda` verifies the CUDA runtime and a real device probe, but original tests may still use CPU or other devices; inspect each accepted node. ROCm/Ascend runners are not implemented.

Run reference tests with `--backend torch` in a separate environment containing the same upstream version. Install its native Torch requirements independently. The runner rejects shim contamination and package-version/source mismatches. Upstream assertions remain unchanged. Optional upstream pytest addopts (doctests/plugins) are cleared for explicit file selection; conftest and fixtures remain active. Offline assets or optional packages required by a chosen file must be prepared; missing prerequisites are recorded as errors or skips.

Evidence records collected nodes, per-phase outcomes, runtime identity and parent fallback counters. An all-skipped/xfail run fails the execution gate. Review results and follow [support records](../support/README.en.md).

## Representative task examples

Each support task runs through a representative script under `examples/`, which prints `RESULT_JSON` assertions. A candidate record must agree within the declared tolerance with a reference record produced by the same script, checkpoint, inputs and seed in an independent native-PyTorch environment:

```bash
python tools/run_example.py --backend jittor --device cpu \
  --script examples/text/rouge.py --upstream-example examples/text/rouge.py \
  --reference "$STATE/reference-rouge.json" --evidence "$STATE/official-rouge.json"
```

Generate the reference record in the separate reference environment with `--backend torch`. The runner rejects records whose script bytes, device, backend or upstream commit differ; model scripts load from the local `HF_HOME` cache.

Before executing, the runner makes the measured device the default; scripts that need an explicit device read the `TASK_DEVICE` it publishes. CPU and CUDA configurations therefore share the same script bytes.

## Local adapter checks

These controlled cases validate private adapter and tooling boundaries only.

- `accuracy`: Classification accuracy
- `f1`: Precision/recall/F1
- `regression`: Regression errors
- `aggregation`: Streaming aggregation
- `distributed`: Distributed metrics
- `audio-image-text`: Audio/image/text metrics

**Representative-configuration acceptance**: Before execution, choose a representative script, model/checkpoint, dtype, device, tolerances and target acceptance level that the current hardware can run, then compare against an independent native PyTorch reference with the same configuration. Metric tasks may omit a model/checkpoint but must identify the metric, inputs and state. The selected configuration defines the acceptance scope. Other configurations remain unverified; partial verification records the covered configurations.

## Complete fixed component protocol

The former Jittor main-repository component gate is now self-contained here:
MSE/MAE and both input gradients: 6 tensor comparisons across base and seed-7 perturbation, in 4 independent workers.

```bash
python tools/provision_component.py --state-root "$STATE/component" \
  --jittor-source "$JITTOR_SOURCE" --run
```

The provisioner pins official upstream Git and wheel identities, creates separate
candidate/oracle environments, resolves and saves their package locks, and runs
`tools/run_component_gate.py`. It preserves fixed weights, full output and
parameter/input gradient checks, actual device observations, zero fallback,
source hashes and independent binary PyTorch identity. Output must be outside both checkouts. The explicit Jittor source is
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

**Unverified** means evidence is pending at the required depth. **Failure** means an executed check violated its stated assertion. **Blocked** means a prerequisite prevented execution. **Not applicable** requires a scenario-specific reason (for example, no backward requirement for a pure inference claim).

| Depth | Required evidence |
|---|---|
| Host | Tool, fixture, metadata and package contracts only; no numerical or device acceptance. |
| L1: execution | The actual official API completes without errors on the claimed device. |
| L2: numerical agreement | An independent native PyTorch reference uses the same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss as applicable; metrics require outputs and accumulated state. Differentiable/training claims also compare all relevant input and parameter gradients, including matching None/zero/NaN/Inf semantics. Declare per-dtype atol/rtol; agreement need not be bitwise equality. Inference-only backward may be not applicable with a reason. |
| L3: training | L2 plus multi-step loss, parameter and optimizer-state trajectories; include save/reload continuation wherever claimed. A single forward/backward or decreasing loss alone is insufficient. |
| L4: performance | Correctness at the required depth plus realistic workload sizes, synchronized warm measurements, peak memory, independent baselines and declared acceptance thresholds. Merely recording timings is insufficient. |

**Every applicable level requires device placement and zero fallback.** Compare CPU with native CPU; CUDA, ROCm and Ascend each need separate evidence on exact recorded hardware. Record placement for each node and subprocess.

`bounded_pass` means the recorded nodes passed their official assertions.
