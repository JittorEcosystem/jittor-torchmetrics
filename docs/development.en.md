# Development and maintenance

[中文](development.md) · [English](development.en.md)

Runtime/private library policies belong here; generic math and Torch semantics belong in Jittor/compat. Keep version/source guards and ownership rollback. Use the official API.

```bash
python tools/upstream_inventory.py
python tools/support_matrix.py
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_package.py "$ARTIFACT_DIR"
```

The host runner uses installed `jittor-compat`, or an explicit `JITTOR_COMPAT_SOURCE`, without native initialization. New tools have negative tests for snapshot corruption, wrong runtime/device, fallback, missing test execution and invalid evidence. CI checks these tools and built wheel/sdist boundaries.

The existing numerical regression is `tests/runtime/test_torchmetrics_compat.py`, intentionally excluded before host collection. Run it separately in the installed candidate environment with `python -m pytest tests/runtime -q`; its numerical support remains unverified here.

Upgrade upstream by importing original files from an exact commit, preserving license headers and fixtures, rebuilding the SHA-256 lock and discovery catalog, then invalidating affected support records. `python tools/upstream_inventory.py --update` only rebuilds the catalog after byte verification. Reports and benchmark artifacts stay outside this checkout.

Refresh the complete official `examples/` directory with the test snapshot, preserving original bytes and hashes. Gallery scripts execute at module level and need not contain a `__main__` guard. Keep audio, image and text task names in `support/tasks.json`; regenerate support and validation pages together.

`support/tasks.json` key order is the single maintained task priority: unit tests first, then core/common workflows, followed by specialized integrations and performance work. Both languages of the support and validation pages follow this order. Place new tasks explicitly during review; do not sort by path, translated title or verification status.
