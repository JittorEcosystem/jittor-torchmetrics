# 安装与使用

[中文](quickstart.md) · [English](quickstart.en.md)

使用 Python 3.11 和独立环境，在本仓目录、同一个终端执行。已有环境变量可以覆盖默认值；模型、缓存与结果均放仓外。

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-torchmetrics}"
VENV_DIR="${VENV_DIR:-$STATE/venv}"
export JITTOR_HOME="$STATE/jittor"
export TMPDIR="$STATE/tmp"
mkdir -p "$JITTOR_HOME" "$TMPDIR"
python3.11 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install .
export PATH="$VENV_DIR/bin:$PATH"
python -m pip check
python -m jittor.compat.shim.deploy --target "$STATE/shim"
export PYTHONPATH="$STATE/shim${PYTHONPATH:+:$PYTHONPATH}"
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export JT_BACKEND=cpu
```

安装自动取得固定的框架源码和上游版本，插件自动发现。默认先使用 CPU；CUDA 需要完整配套 SDK，并在导入前设置 `JT_BACKEND=cuda`、`CUDA_HOME`、`JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"` 及分配给你的 `CUDA_VISIBLE_DEVICES`。配置步骤不等于硬件验收。

```bash
python examples/metrics.py --backend jittor --device cpu
```

API 用法见[官方教程](upstream-guide.md)，当前边界见[支持表](support.md)。原生 PyTorch 参考侧必须使用另一套环境，不继承候选的 shim 路径。
