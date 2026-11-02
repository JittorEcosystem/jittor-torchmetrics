# Development and tests

[中文](development.md) · [English](development.en.md)

Only library-private policy belongs here. General operators belong in Jittor, public Torch semantics and plugin mechanisms in jittor-compat. Preserve version/source hashes and rollback ownership.

```bash
python -m pip install pytest==7.4.4 build setuptools wheel
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_package.py "$ARTIFACT_DIR"
```

Host tests locate installed `jittor-compat` without importing native Jittor. An explicit `JITTOR_COMPAT_SOURCE` may select its package source; no sibling checkout is guessed. Fixtures are controlled inputs, not original upstream test suites. CI runs only host and packaging checks.

The migrated numerical regression is `tests/runtime/test_torchmetrics_compat.py`; run it only in an installed Jittor frontend environment with TorchMetrics: `python -m pytest tests/runtime -q`. It is excluded before collection by the host runner. Missing prerequisites fail; passing against native PyTorch is rejected. This migration did not run it.

Keep raw logs, artifacts and JIT caches outside the checkout. Separate candidate/reference interpreters and device caches; only real execution on the named hardware can update device support.

Current host validation: **7 passed**, zero skips, Python 3.11 with pytest 7.4.4 and the pinned compatibility source. Reproduce with `python tools/run_host_tests.py`; this count includes packaging/import and boundary contracts, not just downstream behavior.
