# Pinned upstream inputs

[中文](README.md) · [English](README.en.md)

This directory contains original upstream files and machine-readable provenance, not an installed library. `lock.json` fixes repository/version/commit and SHA-256 for every snapshot file; `catalog.json` is generated discovery. Run `python tools/upstream_inventory.py` to verify, or `--update` to regenerate discovery after verification. No upstream tests have been rewritten or marked as passing.

The snapshot retains original test files, fixtures, configuration, requirements, documentation and licenses. Runtime code comes from the separately installed pinned package; the small static registry inputs are for discovery only. Some official tests require optional dependencies or external assets absent from the archive. Read their requirements before choosing a suite.
