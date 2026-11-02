# Installation and usage

[中文](quickstart.md) · [English](quickstart.en.md)

Use an isolated Python 3.11 environment. Run from this checkout:

```bash
python3.11 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install .
export PATH="$VENV_DIR/bin:$PATH"
python -m pip check
python -m jittor.compat.shim.deploy --target "$STATE/shim"
export PYTHONPATH="$STATE/shim${PYTHONPATH:+:$PYTHONPATH}"
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1
export JITTOR_HOME="$STATE/jittor"
```

Set `VENV_DIR` and `STATE` to directories outside the checkout before running. Installation resolves the pinned framework and downstream dependencies. Select a real device through the framework configuration; this recipe makes no hardware acceptance claim.

Use the upstream library normally after activating the frontend; the installed plugin is discovered automatically.
