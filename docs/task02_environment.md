# T02 本机环境与复现

实际平台为macOS arm64、Python 3.12.14、CPU，未使用MPS、GPU或NPU。vLLM固定到v0.32.0的commit `5df63a7203cdb9328d824a27b682e77c7b9928be`；安装包版本为`0.32.0+cpu`。Torch 2.13.0、Transformers 5.19.0、tokenizers 0.23.2、Jinja2 3.1.6、safetensors 0.8.0。环境与依赖只装在项目隔离目录。

## 构建与CPU补丁

从prototype目录执行，`VLLM_SRC`指定独立vLLM源码目录，`UV`指定uv可执行文件，`VENV_PY`指定本项目.venv/bin/python的绝对路径。先按固定源码AGENTS.md准备构建工具，使用其CPU及build/cpu依赖；不要对其他工作目录的vLLM主干直接应用补丁。

```sh
git -C "$VLLM_SRC" rev-parse HEAD
"$UV" pip install --python "$VENV_PY" \
  -r "$VLLM_SRC/requirements/cpu.txt" \
  -r "$VLLM_SRC/requirements/build/cpu.txt" \
  -r requirements-task02.txt
git -C "$VLLM_SRC" apply --check "$PWD/patches/vllm-0.32.0-cpu-slot-mapping.patch"
git -C "$VLLM_SRC" apply "$PWD/patches/vllm-0.32.0-cpu-slot-mapping.patch"
VLLM_TARGET_DEVICE=cpu MAX_JOBS=2 \
  "$UV" pip install --python "$VENV_PY" --no-build-isolation --no-deps -e "$VLLM_SRC"
"$UV" pip install --python "$VENV_PY" --no-deps -e .
```

补丁只修改一个Python CPU fallback，无需重编C++；以上先应用再构建也成立。若补丁已经应用，`git apply --check`会拒绝重复应用，不能忽略失败继续覆盖。使用`git -C "$VLLM_SRC" diff`检查只能出现该CPU文件。源码构建需要读取CPU特性；本机执行环境最初因沙箱禁止sysctl失败，允许该构建后成功，没有伪造硬件检测结果。

CPU首个原生请求曾因过期fallback参数签名失败。补丁修复当前kernel的13参数绑定及尾部PAD_ID；两路测试使用同一补丁。它与字节混淆业务代码分开，NPU环境是否需要其他平台适配在T04核对。

## 生成启动资产

按README的tiny_model和service build命令生成两个目录。固定源资产目录必须包含完整五文件，SHA和revision由reference.py核验。原生目录保留原tokenizer用于测试对照；混淆服务目录仅含同一权重、模型配置和混淆制品。不要将trusted私有表复制到服务目录。

`service serve`使用原生API server入口、mixed_bytes模式及middleware。环境固定为CPU KV cache 1 GiB、OMP线程2、spawn、离线HF模式；启动参数为FP32、最大上下文512、并发上限4、eager。CPU平台原生关闭async_scheduling，MTP未配置。服务仅绑定127.0.0.1。

## 验收与版本记录

README提供完整分段和端到端命令。最终报告分别为`docs/task02_segmented_results.json`和`docs/task02_e2e_results.json`。后者冷启动两个服务，使用真实模型、sampler和HTTP请求；退出时只清理其创建的进程组。报告记录实际源码、引擎修改及日志SHA，执行期间源码变化会使E2E失败。

分段回归可在隔离环境直接运行；本机真实服务的CPU硬件探测和localhost监听需要相应执行权限。不要用预计算prompt ID、mock model runner或HF forward替代真实服务验收。运行时长仅用于复现诊断，本项不作为TTFT/吞吐评估。
