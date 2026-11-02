# Jittor TorchMetrics

[中文](README.md) · [English](README.en.md)

Version-pinned TorchMetrics integration for the Jittor frontend. Retain official `torchmetrics` APIs; registration uses the public `jittor.module_patches` plugin group.

Installable distribution: `jittor-torchmetrics`; Python package: `jittor_torchmetrics`; development version: `2.0.0.dev1`. Framework: Jittor/jittor-compat 2.0.2 at the commit pinned in `compatibility.json`.

Host tests cover version/source rejection, registration and lifecycle behavior. They do not establish full-library, model, hardware or performance support.

- [Installation](docs/quickstart.en.md)
- [Support](docs/support.en.md)
- [Development and tests](docs/development.en.md)
- [Official tutorials](docs/upstream-guide.en.md)

```text
jittor_torchmetrics/  Runtime integration
tests/                 Contracts and fixtures
docs/                  User and maintainer documentation
support/               Scenario template
tools/                 Host runner and packaging checks
```
