# Jittor TorchMetrics

[中文](README.md) · [English](README.en.md)

Use pinned **TorchMetrics** APIs with **Jittor + jittor-compat**. This repository owns library-specific integration, official test inputs, validation records and common workload benchmarks.

| Component | Version |
|---|---|
| torchmetrics | 1.7.4 |
| Jittor / jittor-compat | 2.0.2 |
| jittor-torchmetrics | 2.0.0.dev1 |

Host/tool contracts are checked. Official tests and benchmarks have executable entry points, but there are no accepted candidate device runs or performance numbers yet. Consult [support](docs/support.en.md) before using a feature.

- [Installation](docs/quickstart.en.md)
- [Support](docs/support.en.md)
- [Tests](docs/testing.en.md)
- [Benchmarks](docs/benchmarks.en.md)
- [Official tutorials](docs/upstream-guide.en.md)
- [Maintenance](docs/development.en.md)

```text
jittor_torchmetrics/  Integration runtime
tests/                Host and runtime regressions
upstream/             Official files, source lock and discovery
support/              Scope, evidence and scenario template
examples/             Official API examples
tools/                Tests, benchmarks and consistency checks
docs/                 Usage and maintenance
```

The [support matrix](docs/support.en.md) starts with the complete discovered official capability groups and expandable source-backed entries; local adapter/tool scenarios are a separate appendix. Discovery is not acceptance.
