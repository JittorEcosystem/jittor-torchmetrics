"""Import safety and actual entry-point callback registration."""
import os
from pathlib import Path
import subprocess
import sys


def test_package_import_and_registration_do_not_initialize_framework():
    root = Path(__file__).resolve().parents[1]
    program = "import sys; import jittor_torchmetrics; hooks=[]; jittor_torchmetrics.register(lambda *args: hooks.append(args)); assert hooks; assert not {'jittor','torch','torchmetrics'} & set(sys.modules)"
    env = dict(os.environ)
    env.pop("JITTOR_TRANSFORMERS_MATERIALIZED_INIT", None)
    result = subprocess.run([sys.executable, "-c", program], cwd=root, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
