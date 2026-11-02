# 安装与使用

[中文](quickstart.md) · [English](quickstart.en.md)

使用独立 Python 3.11 环境，在本仓目录执行：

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

执行前将 `VENV_DIR`、`STATE` 设为仓外目录。安装会取得固定版本的框架与下游依赖。设备通过框架配置选择；此配置步骤本身不授予硬件支持。

启用前端后照常使用官方库，已安装的插件会被自动发现。
