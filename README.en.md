# Jittor TorchMetrics

[中文](README.md) · [Documentation](docs/index.en.md)

Integrate a pinned **TorchMetrics** release with **Jittor + jittor-compat**. After installing and activating the Jittor frontend, retain the official `torchmetrics / torchmetrics.functional` APIs within the documented support scope.

## Versions and status

| Component | Compatible version |
|---|---|
| TorchMetrics | 1.7.4 |
| Jittor / jittor-compat | 2.0.2 |
| Adapter | 2.0.0.dev1 (development release) |

**49 host contract and tool tests pass**. No official candidate runtime tests, numerical device acceptance or performance results have been recorded. The [feature and hardware support matrix](docs/support.en.md) combines one unit-test summary with executable examples; listing does not establish support.

## Getting started

1. Follow [installation and usage](docs/quickstart.en.md) to install pinned dependencies and activate the Jittor frontend. Framework dependencies install automatically; no manual patches are required.
2. Use the [pinned official tutorials](docs/upstream-guide.en.md) and the local example, retaining the official APIs.
3. After checking the support scope, measure common tasks with the [benchmark guide](docs/benchmarks.en.md).

## Documentation

| Task | Guide |
|---|---|
| Install and try the integration | [Installation and usage](docs/quickstart.en.md) |
| Check a feature or chip | [Feature and hardware support](docs/support.en.md) |
| Inspect selected configurations and execution evidence | [Validation records](docs/validation.en.md) |
| Run tests and inspect current acceptance | [Testing](docs/testing.en.md) |
| Compare latency and throughput | [Benchmarks](docs/benchmarks.en.md) |
| Maintain this integration or start another | [Development](docs/development.en.md) |

## Repository layout

```text
jittor_torchmetrics/  TorchMetrics-specific integration
upstream/             Pinned official tests, documentation and source checks
tests/                Integration-owned tests
examples/             Minimal official API examples
support/              Support claims, current evidence and scenario template
tools/                Test, benchmark and maintenance tools
docs/                 User and maintainer documentation
```

Maintain one repository per downstream project. General computation belongs in Jittor; public Torch semantics belong in compat. Other adapters can reuse this layout and maintenance approach, but must establish their own support claims through testing.

[License](LICENSE.txt) · [Official TorchMetrics](https://github.com/Lightning-AI/torchmetrics)
