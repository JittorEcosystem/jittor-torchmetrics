"""Version and import-guard contracts, using only controlled fake packages."""
import builtins
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from _paths import compat_source
from jittor_torchmetrics import adapter as torchmetrics
from jittor_torchmetrics._common import UnsupportedAdapterVersion, require_version

# Load the actual registration mechanism without importing the native runtime.
native = types.ModuleType("jittor")
native.__path__ = []
torch_frontend = types.ModuleType("torch")
torch_frontend.__torch_version__ = "2.11.0"
compat = types.ModuleType("_adapter_tests_compat")
compat.__path__ = [str(compat_source())]
sys.modules[compat.__name__] = compat
patcher = importlib.import_module(compat.__name__ + ".module_patcher")

class AdapterContracts(unittest.TestCase):
    def setUp(self):
        self.modules = mock.patch.dict(sys.modules, {
            "jittor": native, "jittor.compat": compat,
            "jittor.compat.module_patcher": patcher,
            "torch": torch_frontend,
        })
        self.modules.start()
        # These cases build *fake* `transformers`/`torchmetrics` packages, and a
        # real one already in `sys.modules` wins over the fake however the temp
        # directory is put on `sys.path`: `importlib.import_module` returns the
        # cached module. Whether one is there depends on which other file the
        # session collected first -- measured, a module that imports the real
        # package at collection time made `..._npu_probe_rejects_real_pytorch_extension`
        # fail with `module transformers has no attribute probe_result` and
        # `..._unsupported_transformers_version_fails_real_import` fail with
        # `UnsupportedAdapterVersion not raised`, while the same file ran green on
        # its own. Evicted for the duration; `self.modules.stop()` restores them.
        for name in tuple(sys.modules):
            if name in ("transformers", "torchmetrics") or name.startswith(
                    ("transformers.", "torchmetrics.")):
                sys.modules.pop(name)
        self.import_function = builtins.__import__
        self.saved_registry = dict(patcher._REGISTRY)
        patcher._REGISTRY.clear()

    def tearDown(self):
        patcher.uninstall_module_patches()
        patcher._REGISTRY.clear()
        patcher._REGISTRY.update(self.saved_registry)
        for name in tuple(sys.modules):
            if name in ("transformers", "torchmetrics") or name.startswith(("transformers.", "torchmetrics.")):
                sys.modules.pop(name)
        self.assertIs(builtins.__import__, self.import_function)
        self.modules.stop()

    #: The shape transformers 5.x ships: the version is assigned while the
    #: package executes, then the module is handed to a ``_LazyModule`` and the
    #: namespace entry is dropped. Once the import is over the value is only
    #: reachable through ``__getattr__`` -- which is the state that was read.

    def test_torchmetrics_version_guard_and_existing_bound_aliases(self):
        root = types.ModuleType("torchmetrics")
        root.__version__ = "1.7.4"
        data = types.ModuleType("torchmetrics.utilities.data")
        alias = types.ModuleType("torchmetrics.functional.classification")
        original = lambda value, minlength=None: ("original", minlength)
        data._bincount = alias._bincount = original
        data.dim_zero_cat = lambda value: value
        sys.modules.update({module.__name__: module for module in (root, data, alias)})
        torchmetrics.register(patcher.register_module_patch)
        patcher.install_module_patches(load_entry_points=False)
        self.assertIs(alias._bincount, data._bincount)
        self.assertIsNot(data._bincount, original)
        self.assertEqual(data._bincount(object()), ("original", None))
        root.__version__ = "2.0.0"
        with self.assertRaisesRegex(UnsupportedAdapterVersion, "2.0.0"):
            torchmetrics.patch_data(data)

    def test_compute_policy_preserves_fallback_aliases_and_rollback(self):
        root = types.ModuleType("torchmetrics")
        root.__version__ = "1.7.4"
        compute = types.ModuleType("torchmetrics.utilities.compute")
        alias = types.ModuleType("torchmetrics.functional.classification.accuracy")
        original = lambda num, denom, zero_division=0.0: (num, denom, zero_division)
        compute._safe_divide = alias._safe_divide = original
        sys.modules.update({module.__name__: module for module in (root, compute, alias)})
        torchmetrics.register(patcher.register_module_patch)
        patcher.install_module_patches(load_entry_points=False)
        replacement = compute._safe_divide
        self.assertIs(alias._safe_divide, replacement)
        self.assertIsNot(replacement, original)
        self.assertEqual(replacement(1, 0, zero_division="warn"), (1, 0, "warn"))
        self.assertFalse(torchmetrics.patch_compute(compute))
        patcher.uninstall_module_patches()
        self.assertIs(compute._safe_divide, original)
        self.assertIs(alias._safe_divide, original)

    def test_missing_data_helper_rejects_before_mutating_first_helper(self):
        root = types.ModuleType("torchmetrics")
        root.__version__ = "1.7.4"
        sys.modules["torchmetrics"] = root
        module = types.SimpleNamespace(_bincount=lambda value: value)
        original = module._bincount
        with self.assertRaisesRegex(UnsupportedAdapterVersion, "dim_zero_cat"):
            torchmetrics.patch_data(module)
        self.assertIs(module._bincount, original)

    def test_missing_compute_helper_is_an_error(self):
        root = types.ModuleType("torchmetrics")
        root.__version__ = "1.7.4"
        sys.modules["torchmetrics"] = root
        with self.assertRaisesRegex(UnsupportedAdapterVersion, "_safe_divide"):
            torchmetrics.patch_compute(types.SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
