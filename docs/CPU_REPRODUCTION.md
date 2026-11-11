# T02 固定 CPU 环境准备

参考环境为 macOS arm64、Python 3.12.14、CPU，vLLM v0.32.0 精确 commit `5df63a7203cdb9328d824a27b682e77c7b9928be`。**不要在 910B 环境执行此页依赖安装或 CPU 补丁。**

需要 Git、uv、Xcode Command Line Tools、Apple Clang/SDK、联网构建条件。固定源码的 [macOS 安装说明](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/docs/getting_started/installation/cpu.apple.inc.md)列出要求；其他 CPU 使用对应平台原生构建要求，本机验证不代表所有 CPU 已验证。

从项目仓库根目录执行，新目录不能已存在：

```sh
export DEMO_ROOT="$PWD"
uv venv --python 3.12.14 .venv
export PY="$DEMO_ROOT/.venv/bin/python"
mkdir -p artifacts
git clone --depth 1 --branch v0.32.0 https://github.com/vllm-project/vllm.git artifacts/vllm-src
export VLLM_SRC="$DEMO_ROOT/artifacts/vllm-src"
test "$(git -C "$VLLM_SRC" rev-parse HEAD)" = 5df63a7203cdb9328d824a27b682e77c7b9928be
uv pip install --python "$PY" \
  -r "$VLLM_SRC/requirements/cpu.txt" \
  -r "$VLLM_SRC/requirements/build/cpu.txt" \
  -r "$VLLM_SRC/requirements/lint.txt" \
  -r requirements-task02.txt
```

每条命令失败先处理再继续；已有环境先核验版本，不重复创建。vLLM 源码的 pre-commit 安装要求用子 shell 执行，避免改变后续命令的工作目录：

```sh
(cd "$VLLM_SRC" && "$DEMO_ROOT/.venv/bin/pre-commit" install)
```

```sh
git -C "$VLLM_SRC" apply --check "$DEMO_ROOT/patches/vllm-0.32.0-cpu-slot-mapping.patch"
git -C "$VLLM_SRC" apply "$DEMO_ROOT/patches/vllm-0.32.0-cpu-slot-mapping.patch"
git -C "$VLLM_SRC" diff --name-only HEAD
VLLM_TARGET_DEVICE=cpu MAX_JOBS=2 \
  uv pip install --python "$PY" --no-build-isolation --no-deps -e "$VLLM_SRC"
uv pip install --python "$PY" --no-build-isolation --no-deps -e .
```

差异应只有 `vllm/utils/cpu_triton_utils.py`。补丁已应用时不要重复应用；核验差异后继续。它修复 CPU fallback 的 13 参数绑定及未使用尾部 PAD_ID，仅 Python 代码，两路同时应用。

```sh
"$PY" - <<'PY'
import mixed_tokenizer
from importlib.metadata import entry_points, version
for name in ('vllm', 'torch', 'transformers', 'tokenizers', 'Jinja2', 'safetensors'):
    print(name, version(name))
print(mixed_tokenizer.__file__)
print([ep.name for ep in entry_points(group='vllm.general_plugins')])
PY
```

参考版本：vLLM `0.32.0+cpu`、torch `2.13.0`、transformers `5.19.0`、tokenizers `0.23.2`、Jinja2 `3.1.6`、safetensors `0.8.0`，插件包含 `mixed_bytes`。然后继续 [README](../README.md) 第 2 节。

macOS 若 editable 安装成功但仍 `No module named mixed_tokenizer/vllm`，执行 `"$PY" -v -c 'pass'` 检查是否出现 `Skipping hidden .pth file`。本机交付复查发现这两个 editable `.pth` 被置为 Finder hidden，Python 3.12 跳过读取；仅清除这两个环境文件的 hidden 标志即可，不需要改运行代码：

```sh
chflags nohidden \
  "$DEMO_ROOT/.venv/lib/python3.12/site-packages/__editable__.mixed_tokenizer_demo-0.1.0.pth" \
  "$DEMO_ROOT/.venv/lib/python3.12/site-packages/__editable__.vllm-0.32.0+cpu.pth"
```

这只适用于出现该诊断的 macOS 环境，Linux/NPU 不执行。仍须安装项目以提供 entry point，不能只用 `PYTHONPATH` 代替。

若本地文件管理环境反复恢复 hidden 标志，可在**已完成两项 editable 安装**的前提下，显式补充这两个已固定源码目录的导入路径；设置会由实际服务子进程继承：

```sh
export PYTHONPATH="$DEMO_ROOT/src:$VLLM_SRC${PYTHONPATH:+:$PYTHONPATH}"
```

历史环境报告内的 `/Users/chuwenjie/...` 仅用于证据追踪，复现不需要这些路径。新报告写 `artifacts/`。E2E 读取实际 vLLM Git checkout，因此必须 editable 源码安装，单独 wheel 不满足此检查。所有 T02 测试必须启用 Python assertions，不使用 `-O` 或 `PYTHONOPTIMIZE`。
