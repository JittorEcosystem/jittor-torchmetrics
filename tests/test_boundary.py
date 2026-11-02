from pathlib import Path
from _adapter_boundary import boundary_errors


def test_runtime_uses_public_framework_contracts():
    root = Path(__file__).resolve().parents[1] / "jittor_torchmetrics"
    for path in root.rglob("*.py"):
        assert not boundary_errors(path.read_text()), path


def test_boundary_guard_rejects_mutation_and_private_imports():
    for source in ("from jittor._core import Var", "torch.is_meta = True", "setattr(torch, 'device', object)"):
        assert boundary_errors(source), source
