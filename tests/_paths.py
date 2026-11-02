"""Resolve the explicit frontend dependency without importing its runtime."""
import os
from importlib import metadata
from pathlib import Path


def compat_source():
    override = os.environ.get("JITTOR_COMPAT_SOURCE")
    if override:
        path = Path(override).expanduser().resolve()
    else:
        path = Path(metadata.distribution("jittor-compat").locate_file("jittor/compat")).resolve()
    if not (path / "module_patcher.py").is_file() or not (path / "transaction.py").is_file():
        raise RuntimeError("Install jittor-compat or set JITTOR_COMPAT_SOURCE to its package directory")
    return path
