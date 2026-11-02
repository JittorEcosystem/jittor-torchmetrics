"""Check metadata and optionally wheel/sdist boundaries without importing Jittor."""
import argparse
import ast
from pathlib import Path
import tarfile
import tomllib
import zipfile

root = Path(__file__).resolve().parents[1]
config = tomllib.loads((root / "pyproject.toml").read_text())
assert config["project"]["name"] == "jittor-torchmetrics"
assert config["project"]["entry-points"]["jittor.module_patches"] == {"jittor_torchmetrics": "jittor_torchmetrics:register"}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("artifacts", nargs="?", type=Path)
args = parser.parse_args()
if args.artifacts:
    wheel, = args.artifacts.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        files = archive.namelist()
        assert not any(n.startswith(("tests/", "tools/", "docs/")) or "/tests/" in n for n in files)
        assert "jittor_torchmetrics/__init__.py" in files
        expected = {p.relative_to(root).as_posix() for p in (root / "jittor_torchmetrics").rglob("*.py")}
        assert {n for n in files if n.endswith(".py")} == expected
    sdist, = args.artifacts.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        files = {"/".join(n.split("/")[1:]) for n in archive.getnames()}
        for directory in ("tests", "tools", "docs", "support", "upstream", "examples", "requirements"):
            for path in (root / directory).rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    assert path.relative_to(root).as_posix() in files, path
print("Metadata and requested artifact boundaries verified")
