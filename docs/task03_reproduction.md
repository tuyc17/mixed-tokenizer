# T03 集中式方案 3 复现指南

本页复现“原生语义前端 → 序列化 Grammar 字节转译 → 原生缓存重建”，并使用保留目标完整词表和 Token ID 的随机权重小模型运行真实 vLLM API。它不验证 27B 训练权重、910B3、混合注意力完整架构、多模态、thinking、MTP 或边云性能。

以下命令从项目仓库根目录执行。使用包含 T03 代码和补丁的待审版本；**T02 标签不含这些新增功能**。新建独立环境与 vendor checkout，保留 T02 检查点，不从方案 3.1 拷贝制品。此页写的是操作步骤与预期判读，实际执行结果以相应 JSON 报告为准。

T03 校验优化增补默认使用已加载制品的不可变快照。`MIXED_GRAMMAR_DEBUG_VALIDATION=1` 用于 Demo 排错，恢复每次重新读盘和额外深层检查；未设置或为 `0` 时关闭。开关和制品目录在 tokenizer 首次加载时冻结，运行中不能更改。默认已加载文件的磁盘修改不会替换内存快照；更新 Grammar 使用新内容摘要句柄，更新 profile 需启动新服务。详细测试和性能复现见 [校验优化增补](task03_validation_optimization.md)。

当前使用`MIXED_GRAMMAR_MAX_THREADS=8`（默认），启动前可设置1–8。V3在线规则缓存默认`MIXED_GRAMMAR_RULE_CACHE=0`，显式设1开启；历史V2脚本仍显式关闭。本机大图8线程实测未见收益，因此默认保持关闭，部署可按实际schema族对照。旧profile/handle的canonical `max_threads=1, cache_enabled=False`属于准备参考合同，无需重新导出。所有运行配置首次加载registry时冻结，修改需新服务，不能通过请求覆盖。

规则缓存总预算默认`MIXED_GRAMMAR_CACHE_LIMIT_BYTES=67108864`，原生约三分之一用于规则缓存；`-1`无限、`0`零容量。`MIXED_GRAMMAR_CACHE_DIAGNOSTICS=1`可在完整句柄未命中的成功编译记录真实rule hit/miss，默认0不读取统计。它与默认关闭的深层制品验证开关独立。启动、不同Grammar实测、冷热口径及恢复边界见 [跨规则缓存增补](task03_rule_cache.md)；历史线程1/8结果见 [多线程编译增补](task03_multithreading.md)。

跨规则缓存专用复现命令为`test_task03_rule_cache_native`、`test_task03_rule_cache`、`scripts/run_task03_rule_cache_e2e.py`和`scripts/benchmark_task03_rule_cache.py`；具体前置、案例、预期及实际结果见上述增补。默认关闭的是规则缓存，快照和完整上下文LRU继续启用。本机E2E驱动使用macOS dyld核对真实库，其他平台需先移植库加载证据，不能直接据此宣称910B已通过。

## 1. 固定源码与独立环境

| 依赖 | 固定依据 |
|---|---|
| vLLM 0.32.0 | `5df63a7203cdb9328d824a27b682e77c7b9928be` |
| XGrammar 0.2.8 | `97787376faee5ed8466cfad57c99855e4ce2f6aa`；serializer `v16` |
| Qwen3.8-27B tokenizer | `Qwen/Qwen3.8-27B` revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`；五文件 SHA 由 `reference.py` 检查 |
| 本机 CPU 依赖 | Python 3.12.14、Torch 2.13.0、Transformers 5.19.0、tokenizers 0.23.2、Jinja2 3.1.6、safetensors 0.8.0 |

本节安装用于已验证类型的 macOS arm64 CPU 环境，需要 Git、uv、Xcode 命令行工具、CMake/Ninja。其他 CPU 平台按其原生构建条件准备；**910B 不执行本节 CPU 依赖安装或 CPU 补丁**，应保留现场匹配的 CANN、Torch、torch_npu、vllm-ascend，单独开展 T04 适配验证。

```sh
export DEMO_ROOT="$PWD"
uv venv --python 3.12.14 .venv-t03
export T03_PY="$DEMO_ROOT/.venv-t03/bin/python"
export VLLM_SRC="$DEMO_ROOT/artifacts/t03/vendor/vllm"
export XGRAMMAR_SRC="$DEMO_ROOT/artifacts/t03/vendor/xgrammar"
mkdir -p artifacts/t03/vendor

git clone https://github.com/vllm-project/vllm.git "$VLLM_SRC"
git -C "$VLLM_SRC" checkout --detach 5df63a7203cdb9328d824a27b682e77c7b9928be
git clone https://github.com/mlc-ai/xgrammar.git "$XGRAMMAR_SRC"
git -C "$XGRAMMAR_SRC" checkout --detach 97787376faee5ed8466cfad57c99855e4ce2f6aa
git -C "$XGRAMMAR_SRC" submodule update --init --recursive
```

已有目录时先核验 commit 和修改清单，不重复 clone/apply。T03 两个业务补丁：

```sh
git -C "$VLLM_SRC" apply --check "$DEMO_ROOT/patches/vllm-0.32.0-scheme3-grammar-handle.patch"
git -C "$VLLM_SRC" apply "$DEMO_ROOT/patches/vllm-0.32.0-scheme3-grammar-handle.patch"
git -C "$XGRAMMAR_SRC" apply --check "$DEMO_ROOT/patches/xgrammar-0.2.8-scheme3-byte-grammar.patch"
git -C "$XGRAMMAR_SRC" apply "$DEMO_ROOT/patches/xgrammar-0.2.8-scheme3-byte-grammar.patch"
```

已应用 V1 XGrammar 补丁的环境，不要重复应用以上累计补丁。使用本轮三文件增量，然后按下文重新构建库：

```sh
git -C "$XGRAMMAR_SRC" apply --check "$DEMO_ROOT/patches/xgrammar-0.2.8-scheme3-threads.patch"
git -C "$XGRAMMAR_SRC" apply "$DEMO_ROOT/patches/xgrammar-0.2.8-scheme3-threads.patch"
```

增量 SHA256 为 `2daa694a7e6a4728d365ca298efbf54c4d26633fe96cdbf9c03224f70465712f`；只适用于已确认 V1 补丁。累计和增量二选一，不是依次应用。

CPU 历史补丁保持独立，仅完整复现本机 CPU E2E 时应用：

```sh
git -C "$VLLM_SRC" apply --check "$DEMO_ROOT/patches/vllm-0.32.0-cpu-slot-mapping.patch"
git -C "$VLLM_SRC" apply "$DEMO_ROOT/patches/vllm-0.32.0-cpu-slot-mapping.patch"
```

XGrammar 补丁 SHA 为 `b849c2dadffb654eaaf581df9ac8e484f236fc8b63dd73d39d25b7856811ca71`，清单位于同目录 `.manifest.json`。补丁作用和六个文件见 [补丁说明](task03_xgrammar_patch.md)。校验补丁后安装：

```sh
uv pip install --python "$T03_PY" \
  -r "$VLLM_SRC/requirements/cpu.txt" \
  -r "$VLLM_SRC/requirements/build/cpu.txt" \
  -r "$VLLM_SRC/requirements/lint.txt" -r requirements-task02.txt
uv pip install --python "$T03_PY" \
  scikit-build-core==1.1.2 setuptools-scm==10.3.4 \
  apache-tvm-ffi==0.1.15.post2 jsonschema==4.26.0 regex==2026.11.9
(cd "$VLLM_SRC" && "$DEMO_ROOT/.venv-t03/bin/pre-commit" install)
VLLM_TARGET_DEVICE=cpu MAX_JOBS=2 uv pip install \
  --python "$T03_PY" --no-build-isolation --no-deps -e "$VLLM_SRC"
CMAKE_BUILD_PARALLEL_LEVEL=2 uv pip install \
  --python "$T03_PY" --no-build-isolation --no-deps -e "$XGRAMMAR_SRC" \
  --config-settings cmake.define.XGRAMMAR_ENABLE_CPPTRACE=OFF
uv pip install --python "$T03_PY" --no-build-isolation --no-deps -e .
export PYTHONPATH="$DEMO_ROOT/src:$DEMO_ROOT/tests:$VLLM_SRC:$XGRAMMAR_SRC/python${PYTHONPATH:+:$PYTHONPATH}"
```

必须安装本项目以注册 `mixed_bytes` entry point；仅设置 PYTHONPATH 不够。E2E 脚本检查实际 Git checkout 与源码摘要，单独 wheel 不满足该复现检查。XGrammar editable 包的显示版本可能由 setuptools-scm 生成为 `0.2.9.dev0+g97787376f...`；以固定源码 SHA、补丁 SHA 和 serializer 为依据。

```sh
"$T03_PY" - <<'PY'
from importlib.metadata import entry_points
import vllm, xgrammar
print(vllm.__file__)
print(xgrammar.__file__)
assert hasattr(xgrammar.GrammarCompiler, 'compile_optimized_byte_grammar')
assert 'mixed_bytes' in [e.name for e in entry_points(group='vllm.general_plugins')]
PY
```

macOS 若出现 hidden `.pth` 导致 import 失败，按 [CPU 环境说明](CPU_REPRODUCTION.md)处理本次环境中的对应文件。显式源码导入时，可加 `export DYLD_LIBRARY_PATH="$XGRAMMAR_SRC/build/install/platlib/xgrammar${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"` 指向本次库。不要使用 Python `-O` 或 `PYTHONOPTIMIZE`。

## 2. 原资产与完整词表小模型

原 tokenizer 来源、归档 SHA 和下载步骤见 [README 第 2 节](../README.md#2-安装项目并准备原资产)。已有固定快照时：

```sh
"$T03_PY" scripts/prepare_source_assets.py \
  --source-dir /absolute/path/to/pinned-Qwen3.8-27B-assets \
  --output-dir artifacts/t03/source-qwen38-27b
export SOURCE_DIR="$DEMO_ROOT/artifacts/t03/source-qwen38-27b"
"$T03_PY" -m mixed_tokenizer.tiny_model \
  --source-dir "$SOURCE_DIR" --output-dir artifacts/t03/tiny-model
export TINY_MODEL="$DEMO_ROOT/artifacts/t03/tiny-model"
```

已有通过 SHA 校验的 T02 原资产和 tiny checkpoint 可以直接设置变量引用，**不要再生成另一套权重作为对照**。tiny 保留 248,077 个真实词项、248,320 个模型输出槽与原控制 ID，采用原生 Qwen full-attention 实现的一层 block；不是裁剪词表，也不是真实 27B 模型。它验证加载、分词、采样、mask 与 API 路径，不评价语言质量或设备性能。

## 3. 离线 profile 与单个 Grammar 的完整 CLI

下面创建独立随机 profile，展示每一步输入输出。目录必须是新目录。

```sh
"$T03_PY" -m mixed_tokenizer build \
  --source-dir "$SOURCE_DIR" --output-dir artifacts/t03/manual-bundle
export RUNTIME_ARTIFACT="$DEMO_ROOT/artifacts/t03/manual-bundle/runtime/mixed_tokenizer.json"
export TRUSTED_MAP="$DEMO_ROOT/artifacts/t03/manual-bundle/trusted/byte_permutation.json"
export T03_DEPLOYMENT="$DEMO_ROOT/artifacts/t03/manual-service"
"$T03_PY" -m mixed_tokenizer.service build \
  --model "$TINY_MODEL" --artifact "$RUNTIME_ARTIFACT" --output "$T03_DEPLOYMENT"
"$T03_PY" -m mixed_tokenizer.grammar_build profile \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" \
  --trusted-map "$TRUSTED_MAP" --tokenizer-dir "$T03_DEPLOYMENT/tokenizer"
```

可信端创建有限输出示例并导出混淆 Grammar：

```sh
"$T03_PY" - <<'PY'
from pathlib import Path
Path('artifacts/t03/manual.ebnf').write_text('root ::= "a" | "ab" | "ac"\n')
PY
export MIXED_GRAMMAR_DIRECTORY="$DEMO_ROOT/artifacts/t03/manual-grammars"
"$T03_PY" -m mixed_tokenizer.grammar_build grammar \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" --trusted-map "$TRUSTED_MAP" \
  --profile "$T03_DEPLOYMENT/tokenizer/grammar_profile.json" \
  --kind ebnf --source-file artifacts/t03/manual.ebnf \
  --output-dir "$MIXED_GRAMMAR_DIRECTORY" \
  --dumps-dir artifacts/t03/manual-trusted-dumps > artifacts/t03/manual-build.json
```

输出中 `handle` 是 `mgram_` 加 64 位 SHA；服务请求只传该 handle。`grammar_profile.json` 与 mixed tokenizer 配套；`manual-grammars` 保存混淆 Grammar/plan；源 schema、原 tokenizer、完整双射及 `manual-trusted-dumps` 留在可信构建侧。后者包含混淆前后 Grammar/plan 和原始/gzip9 尺寸，适合评审可视化，不能当作服务输入目录。

`--kind` 还支持 `regex`、`json_schema`，均先使用原生语义前端，不对 schema 语法字符直接置换。正常构建会拒绝已登记的 F13/F14 缺陷族及原 vLLM 不支持的 JSON 特性。`--diagnostic-only` 仅用于可信测试，产物标记会被在线导入器拒绝，不能用于服务请求。

## 4. 启动真实服务、构造请求与还原

终端 A 使用上面的变量启动。现有 `service serve` CLI 没有 T03 结构化配置参数，因此这里调用其真实命令构造函数再追加原生参数：

```sh
"$T03_PY" - <<'PY'
import os
from pathlib import Path
from mixed_tokenizer.service import service_command, service_environment
command = service_command(Path(os.environ['T03_DEPLOYMENT']), 8129)
command += ['--structured-outputs-config', '{"backend":"xgrammar","disable_any_whitespace":true}']
environment = service_environment()
environment['MIXED_GRAMMAR_DIRECTORY'] = os.environ['MIXED_GRAMMAR_DIRECTORY']
os.execve(command[0], command, environment)
PY
```

终端 B 设置相同路径变量。T02 API 示例默认 `ignore_eos=true`，T03 约束请求必须改为 `false`；不能原样发送。

```sh
"$T03_PY" scripts/api_example.py prepare \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" --trusted-map "$TRUSTED_MAP" \
  --text '按约束输出一个结果。' --max-tokens 16 --output artifacts/t03/manual-request-base.json
"$T03_PY" - <<'PY'
import json
from pathlib import Path
request = json.loads(Path('artifacts/t03/manual-request-base.json').read_text())
handle = json.loads(Path('artifacts/t03/manual-build.json').read_text())['handle']
request['ignore_eos'] = False
request['skip_special_tokens'] = True
request['structured_outputs'] = {'serialized_grammar_handle': handle}
Path('artifacts/t03/manual-request.json').write_text(json.dumps(request, ensure_ascii=True))
PY
curl --fail-with-body --max-time 180 http://127.0.0.1:8129/v1/completions \
  -H 'Content-Type: application/json' --data-binary @artifacts/t03/manual-request.json \
  --output artifacts/t03/manual-response.json
"$T03_PY" scripts/api_example.py decode \
  --artifact "$RUNTIME_ARTIFACT" --trusted-map "$TRUSTED_MAP" \
  --response artifacts/t03/manual-response.json --output artifacts/t03/manual-restored.json
```

预期：HTTP 200；服务端 `choices[].text` 为混淆字节载体；可信端还原正文属于 `{a, ab, ac}` 且停止正常。输入/输出 ID 保持原数值。该有限例用于快速演示完成状态，一般 FSM 循环、Unicode 和多规则由下面测试覆盖。移除 `structured_outputs` 即为无约束请求，仍发送混淆 prompt envelope。SSE 需对每个 `choices[].text` chunk 增量还原，不能逐 token 独立做 UTF-8 replacement；完整 runner 已包含 SSE 验证。

## 5. 一键准备 P4/P6 真实 E2E 输入

停止手工服务后执行，避免多服务争用本机内存。P4/P6 是公开 S3 测试双射，不能作为生产秘密。

```sh
"$T03_PY" scripts/prepare_task03_e2e.py \
  --source-dir "$SOURCE_DIR" --model "$TINY_MODEL" --output artifacts/t03/e2e-inputs
export MIXED_GRAMMAR_TEST_INPUTS="$DEMO_ROOT/artifacts/t03/e2e-inputs"
export MIXED_TOKENIZER_SOURCE_DIR="$SOURCE_DIR"
```

脚本分别为 P4、P6 生成 tokenizer、profile、五个正向案例的 Grammar、一个 F13 诊断负例及 `e2e-manifest.json`。`artifact-measurements.json` 保存共享 profile 和各 schema 制品的实测原始/gzip9 尺寸。已有产物不会被覆盖；前端门禁或实现发生变化时应换新输出目录并重新生成，不沿用旧 measurements 作为新版本证明。

## 6. 单元测试、quick/full 与真实 E2E

每项都使用实际固定 XGrammar；unit/quick 不加载模型权重。

```sh
# 四处编译适配、一般FSM、已知缺陷门禁、vLLM输入桥和故障注入。
"$T03_PY" -m unittest -v \
  test_task03_grammar test_task03_gate test_task03_vllm_bridge test_task03_faults

# 需要第5节制品：完整词表/补齐槽、导入绑定、缓存隔离与原生准入回归。
"$T03_PY" -m unittest -v test_task03_build_runtime

# 较短预检，保留实际Grammar/plan/trace。
"$T03_PY" scripts/run_task03_consistency.py \
  --source-dir "$SOURCE_DIR" --suite quick \
  --report artifacts/t03/repro-quick.json --artifacts artifacts/t03/repro-quick-artifacts

# 原S3完整配额程序；运行量较大，不能用quick结果代替。
"$T03_PY" scripts/run_task03_consistency.py \
  --source-dir "$SOURCE_DIR" --suite full \
  --report artifacts/t03/repro-full.json --artifacts artifacts/t03/repro-full-artifacts

# 自动启动原生、P4、P6真实CPU服务并逐请求重放全mask。
"$T03_PY" scripts/run_task03_e2e.py \
  --manifest "$MIXED_GRAMMAR_TEST_INPUTS/e2e-manifest.json" \
  --logs artifacts/t03/repro-e2e-logs --report artifacts/t03/repro-e2e.json
```

E2E 运行期间不要修改 demo Python 源码、两个 vendor 或运行脚本；结束时会重新比较源码摘要。该 runner 要求固定源码 checkout、两个 T03 补丁和独立 CPU 补丁；不能在 NPU 环境删除这些断言后声称复现了本机验收。

| 验证项 | 预期如何判读 |
|---|---|
| unit/build-runtime | unittest 无 failure/error。uniqueItems、F13/F14、错误 profile/版本和 diagnostic-only 必须拒绝。修改已加载文件后，Debug 后续校验必须拒绝不一致；默认模式继续使用原快照，淘汰后重新导入再次校验。 |
| quick | 全部执行组通过时状态为 `QUICK_PREFLIGHT_PASS_NOT_FULL_ACCEPTANCE`；只表示预检，不表示完成 S3。 |
| full | 检查实际 143 对 fixture/profile、14,300 条操作轨迹及至少 114,400 次完整 mask 配额；成功状态仍注明范围限制。任何 FAIL/BLOCKED 均需解释和评审。 |
| E2E | 核心包含 48 条约束请求和 16 条无约束请求，另有有限完成例、SSE、负例及并发检查。按实际候选历史重放原生/混淆 mask，不能用 native 输出替代候选真实执行。 |
| 随机模型长循环 | 到达 max_tokens 的合法前缀记 `VALID_PREFIX_TRUNCATED`；即使功能一致性通过，也不是完整 schema 成功。报告可能为 `PASS_WITH_TRUNCATED_OUTPUTS`，应同时保留 `schema_completion_status=INCOMPLETE`。 |
| 已发现原生缺陷 | COMPAT、SEMANTIC、GUARD 分列。F13/F14/F15 等诊断冲突不能改写为语义通过；正常服务拒绝对应范围。原 S3 catalog 不为得到 PASS 而改动。 |

本页规定操作步骤与判读；本轮实际结果见 [审阅摘要](task03_review.md) 与 `docs/results/task03/`。报告中的 `NOT_CLAIMED`、`BLOCKED`、有效前缀截断与语义冲突必须保留。正式 27B 权重和 910B3 验证属于 T04；MTP 设计/证明/实现另行评审。边云拆分与性能评估应在集中式功能验证后，使用这里导出的实测序列化尺寸继续推进。

### 真实引擎并发补充

主矩阵包含并发提交，但短约束可能很快结束，不能仅凭四个 HTTP 请求同时提交就断言引擎同时运行四个请求。独立补充使用同一 F11 Grammar、每请求 256 个 token 上限；先做一个真实单 token warm-up，再同步提交四条真实请求，读取引擎 running-request 峰值并逐步重放完整 mask。

```sh
"$T03_PY" scripts/run_task03_concurrency.py \
  --manifest "$MIXED_GRAMMAR_TEST_INPUTS/e2e-manifest.json" \
  --logs artifacts/t03/repro-concurrency-logs \
  --report artifacts/t03/repro-concurrency.json
```

只有两个 profile 的实际峰值均达到 4 才计 `PASS_CONCURRENCY_4`；低于 4 应保留实际观测，不修改结果阈值。长输出仍按完成 schema 或合法前缀截断分别记账，不因并发成功而改变语义结论。
