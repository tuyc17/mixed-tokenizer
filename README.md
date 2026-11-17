# 混淆 tokenizer 与 vLLM 集中式 Demo

**最新修复：字符预算 `max_chars` 在混淆字节下保持原生计数。** 本轮同时发布空白配置对齐和未证明范围实际编译测试入口。升级需重建XGrammar，重新生成旧字符预算Grammar；tokenizer制品可复用。请先读[本轮交付与复现](docs/CHAR_BUDGET_HANDOFF.md)、[设计与一致性增补](docs/task04_char_budget_fix.md)。下文既有测试数字及T04标签为历史检查点。

前轮诊断增补（本次一并发布）：在基线 `431f482` 上完成[空白配置修复与未证明范围实际编译对照](docs/task04_unproven_compile.md)。JSON 制品可显式对齐原生空白参数；实验开关允许未证明约束进入真实编译比较，不代表扩大生产支持承诺。修复前结果见[历史实际编译复测](docs/task04_unproven_results.md)。此增补更新了 XGrammar 补丁，需按文档重建库；严格模式默认不变，实验模式必须关闭跨规则缓存。以下 T04 交付信息描述已发布检查点，不包含此次字符预算及实验编译增补；最新版本以上方交付说明为准。

历史T04交付：2026-11-16 用户已确认 T04 性能优化，授权先本地 commit，再发布至既有远端默认分支 `demo/scheme3`。T04 实现已提交为 `695014e937988d3ab8d2e9a345a1b5c03fdb506c`（`demo-t04-optimized`），完整交付固定为 `demo-t04-handoff`；三个仓库的配套版本及安装关系见 [T04 交付说明](docs/T04_HANDOFF.md)。本地与远端继续使用 `demo/scheme3`，不新建 prototype 分支或更改默认分支。旧 Word/JSON 中的待审或未推送状态保留为生成时记录。

优化前基线为 `ee648c7ced3be2679b978ab4312fda2c31d4b505`（`demo-t04-performance-baseline`）。当时性能优化的生产改动仅在独立模块 `bpe.py` 和 `grammar_runtime.py`，没有新增 vLLM/XGrammar 补丁。最终回归为 219 项单元、180 条功能请求和 82 次生命周期调用均按预期通过。结果入口为[性能归因与优化回归报告](docs/design/混淆字节约束解码_方案3_T04性能归因与优化回归报告.docx)和[本轮证据清单](docs/results/task04opt/review-manifest.json)。异步模型调度仍仅分析与时序模拟，不新增 CPU 异步平台代码。

历史性能优化实现包括短段精确BPE与有界结果复用、冷制品规范化字符串复用、完整文法热查询与冷构建锁隔离。设计、等价证明和测试规格分别见[输入优化](docs/task04opt_input_design.md)及[冷导入与锁隔离](docs/task04opt_grammar_design.md)，性能原因见[逐请求时序分析](docs/task04opt_trace_analysis.md)。已有固定T03环境继续使用同一vLLM/XGrammar及动态库，当时无需重建第三方库，本次字符预算修复需要重建XGrammar；测试探针只在显式测试配置中启用。

针对性能批注的结果见[TTFT与TPOT归因补充](docs/task04_latency_analysis.md)和[组件测量](docs/task04_latency_components.md)。旧T04-E长请求主组混合了首次冷导入与后续热请求；补充组42.953/118.507ms对应相同3500输入、并发1/4。固定schema显式预热的补测已完成，旧样本保持冻结；该检查点仅新增测试和报告，没有相对T04-A的生产源码修改。后续优化以此为基线，历史报告中的未提交状态不重写。

已确认的[长度解耦增补](docs/task04a_context_length.md)包含163个不同单元测试方法、11次真实小模型服务启动和142个请求。新v2制品不绑定上下文长度，同一制品已在512/2048/8192服务配置加载。B–F不新增生产源码修改，其优化前统一回归200项通过；本轮优化后的统一回归为上文219项。正式27B/910B3、设备异步与MTP仍未验证；本机数据不能判定目标硬件性能达标。

本仓库已确认并提交 **T01 离线 tokenizer 混淆**和 **T02 无约束文本真实 vLLM 推理及输出还原**。T02 在 macOS arm64 CPU 上完成 66 项分段回归、12 组真实服务端到端验证。

当前仓库包含 **T03 方案3 Grammar 序列化转译与 vLLM 集成实现**，独立于方案3.1演进。用户已确认校验优化检查点，按 `demo-t03-validation` 固化基础实现和本项增补；多线程与跨规则缓存均已分别审阅确认。T03 的环境、两个业务补丁、离线制品、标准 API 和测试命令见 [T03 复现指南](docs/task03_reproduction.md)，实现原理见 [T03 设计增补](docs/task03_design.md)。**下文第 2–8 节仍用于固定 T02 复现，不会自动开启约束解码。910B、27B 正式权重及 MTP 尚未验证。**

T03 按三个独立审阅项补充：制品校验优化 → 单 Grammar 多线程 → 原生跨规则缓存。第一项提交为 `05cb99a44d89eebbd1a18a6e9b5007cb2cc78ea5`（`demo-t03-validation`）；第二项已按 2026-11-12 的确认补齐报告并提交为 `6d50d84993358b716e098b352509a751ddd3e545`（`demo-t03-threading`）。用户随后确认 V3 及累计 T03，以 `demo-t03-rule-cache` 和 `demo-t03-grammar` 固化本地检查点。这些历史阶段当时仅获本地提交授权；本次 T04 发布包含其累计实现。设计、证明、测试和复现说明见 [跨规则缓存增补](docs/task03_rule_cache.md)，原始证据见 [审阅清单](docs/results/task03-rule-cache/review-manifest.json)。历史多线程证据见 [多线程增补](docs/task03_multithreading.md)。

V3 最终全量单元测试为 143 项通过。8 个真实小模型服务完成 100 个正例（52 个完整合法结果、48 个合法前缀截断）、32 个预期拒绝负例和 16 次恢复检查（8 次旧句柄、8 次全新 Grammar 编译）。跨 Grammar 缓存命中已实际发生，但本机大约束在 8 线程下编译仍比关闭缓存慢，因此默认不启用规则缓存；不能将功能一致性通过写成性能普遍提升。

校验行为延续 [校验优化增补](docs/task03_validation_optimization.md)：默认只在首次导入时校验制品及绑定，随后复用服务实例内的不可变快照；启动前设置 `MIXED_GRAMMAR_DEBUG_VALIDATION=1` 可启用逐请求读盘及深层诊断检查。此开关不是请求参数，运行中不能切换。默认模式下，改写或删除磁盘文件不会更新已加载快照；新约束使用新内容摘要句柄，profile 更新需要重启服务。

启动配置 `MIXED_GRAMMAR_MAX_THREADS=1..8` 默认 `8`，控制单个 Grammar 编译中状态缓存计算的工作线程上限；同一个编译器实例仍串行处理不同 schema。原有制品中的 `max_threads=1, cache_enabled=False` 保留为离线准备/参考合同，旧制品无需重建。V3 在线 `MIXED_GRAMMAR_RULE_CACHE=0` 默认关闭规则缓存；设为 `1` 可显式启用已验证的跨规则复用。本机大约束在8线程下暂未获得加速，默认关闭可避免这一测量场景的性能退化；`MIXED_GRAMMAR_CACHE_LIMIT_BYTES=67108864` 为原生总预算，其中约三分之一分给规则缓存，另有八项完整编译上下文 LRU。参数在实例创建后冻结，不能由请求更改。`MIXED_GRAMMAR_CACHE_DIAGNOSTICS=1` 可记录实际冷编译的规则缓存统计，默认关闭，与深层制品校验开关独立。

全新环境应用当前累计 XGrammar 补丁；以下V1/V2步骤只升级到V3，之后还需按最新交付说明追加unproven与char-budget增量。已安装 V2 的环境应用 [V3 增量补丁](patches/xgrammar-0.2.8-scheme3-rule-cache.patch) 后重建。仍停留 V1 的环境先应用 [V2 增量补丁](patches/xgrammar-0.2.8-scheme3-threads.patch)，再应用 V3 增量。累计和增量安装路径不能重复使用。具体命令及能力限制见 [T03 复现指南](docs/task03_reproduction.md)。本轮复用原生分片 LRU，以完整混淆语义键缓存最终状态结果；未复用原生 basic 缓存按不同 lookahead 二次适配的优化。

| 检查点 | commit | tag |
|---|---|---|
| T01 | `fc1e3b4e463709d2fc26c3a7e3ae93d46d891c41` | `demo-t01-tokenizer` |
| T02 | `9b1aa25b6954b49e2985ed7b7963af797a7c25b1` | `demo-t02-unconstrained` |

T02 tag 保存审阅通过的代码和证据；本 README、辅助脚本和文档归档由后续交付提交补齐。**只复现原 T02 时使用交付标签 `demo-t02-handoff`**。当前 T04 的远端发布分支为 `demo/scheme3`，版本固定与交付进度见 [T04 交付说明](docs/T04_HANDOFF.md)。历史报告中的“待审”是生成时状态，当前批准情况见 [CHECKPOINTS](docs/CHECKPOINTS.md)。

```sh
git clone --branch demo/scheme3 git@github.com:Catherine-Chu/vllm-mixed-tokenizer-demo.git
cd vllm-mixed-tokenizer-demo
git checkout demo-t02-handoff
```

私有仓库需由仓库所有者为同事配置访问权限；无需向同事转发个人 token/SSH 私钥。检出 tag 用于固定版本复现，继续开发时切回开发分支或另建分支。

累计改动归属和逐文件职责见 [系统模块清单](docs/SYSTEM_MODULE_MAP.md)。本轮边云缓存讨论记录在 [后续设计候选](docs/future_edge_cloud_cache.md)，仅供未来拆分阶段细化，没有加入当前运行时代码。

## 1. 选择运行路径

- **完整复现原 T02**：按 [CPU 环境准备](docs/CPU_REPRODUCTION.md)安装固定 vLLM，再执行第 2–7 节。
- **复现最新字符预算修复**：先读[最新交付与复现](docs/CHAR_BUDGET_HANDOFF.md)，使用配套XGrammar及新字符预算Grammar。
- **复现历史 T04**：先按 [T04 交付说明](docs/T04_HANDOFF.md)固定三个仓库版本；补丁方式仍见 [T03 指南](docs/task03_reproduction.md)，已包含修改的 fork 不能重复应用同一补丁。再按 [T04-A](docs/task04a_context_length.md)生成长度中性部署与 8192 模型配置；B–F 命令见 [T04 汇总](docs/task04_summary.md)，本轮性能优化见上方报告。T02 标签不包含 T03/T04 改动。
- **910B 接入验证**：保留现场匹配 vLLM 0.32.0 的 Ascend 环境，执行第 2–4 节准备制品，按第 8 节启动。不要使用 CPU 启动器、CPU 依赖或 CPU 补丁。

以下命令从仓库根目录执行，使用 Bash/Zsh；`PY` 和其他变量均为绝对路径。新开终端时重新设置。参考环境为 Python 3.12.14；T01 核心要求 Python ≥ 3.10。

资产固定为 `Qwen/Qwen3.8-27B` revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`。**当前只支持该快照，不支持任意模型/revision**。五文件 SHA 见 [reference.py](src/mixed_tokenizer/reference.py)，不应删除校验或修改黄金值绕过不匹配。

## 2. 安装项目并准备原资产

完成 CPU 环境安装后：

```sh
export DEMO_ROOT="$PWD"
export PY="$DEMO_ROOT/.venv/bin/python"
uv pip install --python "$PY" --no-deps --no-build-isolation -e .
"$PY" -c 'import mixed_tokenizer; from importlib.metadata import entry_points; print(mixed_tokenizer.__file__); print([e.name for e in entry_points(group="vllm.general_plugins")])'
mkdir -p artifacts
```

插件列表应包含 `mixed_bytes`。仅设置 `PYTHONPATH` 不能代替 entry point 安装。910B 上将 `PY` 设置为现场环境的 Python，用该环境的包管理器执行 `"$PY" -m pip install --no-deps -e .`；**不要整体安装 `requirements-task02.txt`，以免替换 torch/torch_npu 配套依赖。**

资产准备选择下面一种。**推荐使用本仓库发布附件的固定快照**，它与 T01/T02 已验证资产逐字节一致（约 3.53 MB，不含权重或私有双射），并附模型发布方许可证。

已登录且有仓库访问权限的 GitHub CLI 可执行：

```sh
gh release download demo-t02-handoff \
  --repo Catherine-Chu/vllm-mixed-tokenizer-demo \
  --pattern qwen38-27b-t01-t02-source.tar.gz --dir artifacts
"$PY" - <<'PY'
from pathlib import Path
import hashlib
p = Path('artifacts/qwen38-27b-t01-t02-source.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest() == '394ff37af13136077f03d5e059251463f7f59b99a2b9f62c45e5066ec9c6f389'
print('Source archive SHA256 verified')
PY
tar -xzf artifacts/qwen38-27b-t01-t02-source.tar.gz -C artifacts
"$PY" scripts/prepare_source_assets.py \
  --source-dir artifacts/qwen38-27b-t01-t02-source \
  --output-dir artifacts/source-qwen38-27b
```

没有 CLI 时，可登录浏览器从 [Release](https://github.com/Catherine-Chu/vllm-mixed-tokenizer-demo/releases/tag/demo-t02-handoff) 下载同名附件至 `artifacts/`，再执行校验、解压、准备命令。归档 SHA 与逐文件清单见 [source_archive_manifest.json](docs/source_archive_manifest.json)。

也可直接从 HF 固定 revision 下载四个原生文件（不下载权重）：

```sh
"$PY" scripts/prepare_source_assets.py \
  --output-dir artifacts/source-qwen38-27b
```

已有固定 revision 的原生模型目录时使用：

```sh
"$PY" scripts/prepare_source_assets.py \
  --source-dir /absolute/path/to/Qwen3.8-27B \
  --output-dir artifacts/source-qwen38-27b
```

不要先后写同一目标目录。脚本核验全部文件后才创建目标，拒绝覆盖。交付检查曾遇到 HF 返回截断 tokenizer，脚本会校验完整长度与 SHA 并重试；持续失败时使用上面的已核验归档，不放宽黄金 SHA。

```sh
export SOURCE_DIR="$DEMO_ROOT/artifacts/source-qwen38-27b"
```

四个原生文件是 `tokenizer.json`、`tokenizer_config.json`、`config.json`、`generation_config.json`。第五个 [model_info.json](docs/assets/model_info.json)由脚本从仓库复制，是固定来源快照，**不是模型标准运行文件**，不能从当前 HF API 重新生成。原生文件使用条件随模型发布方；仓库不包含原词表或训练权重。

## 3. 离线生成双射及混淆 tokenizer

```sh
"$PY" -m mixed_tokenizer build \
  --source-dir "$SOURCE_DIR" --output-dir artifacts/task01
export RUNTIME_ARTIFACT="$DEMO_ROOT/artifacts/task01/runtime/mixed_tokenizer.json"
export TRUSTED_MAP="$DEMO_ROOT/artifacts/task01/trusted/byte_permutation.json"
export MIXED_TOKENIZER_TEST_BUNDLE="$DEMO_ROOT/artifacts/task01"
"$PY" -m mixed_tokenizer inspect "$RUNTIME_ARTIFACT"
```

每次新构建生成随机双射与独立 `profile_id`，文件摘要不必与历史报告相同。一次实验中客户端和服务必须使用配套制品。预期真实词项 `248077`、模型词表槽 `248320`，Token ID 不变。

| 制品 | 作用及放置位置 |
|---|---|
| `task01/runtime/mixed_tokenizer.json` | 混淆 bytes、原 ID、merge/rank 与配置绑定；用于服务部署 |
| `task01/trusted/byte_permutation.json` | 完整双射；仅可信端输入混淆/输出还原使用，不能复制进服务目录 |
| 原 `SOURCE_DIR` | 离线构建、可信模板/正规化/预切分、原生对照使用 |

混淆制品不是 HF tokenizer 协议，不能仅重命名后交给 AutoTokenizer；通过下面的 `mixed_bytes` 插件加载。隐私目标是“常规服务链路不呈现明文”，不提供密码学保密性：ID 不变且原词表可对照。

## 4. 生成小模型及可加载服务目录

```sh
"$PY" -m mixed_tokenizer.tiny_model \
  --source-dir "$SOURCE_DIR" --output-dir artifacts/task02-tiny-model
"$PY" -m mixed_tokenizer.service build \
  --model artifacts/task02-tiny-model --artifact "$RUNTIME_ARTIFACT" \
  --output artifacts/task02-service
```

一个原生 Qwen full-attention block：hidden/head_dim=32、Q/KV head=1、FP32、最大上下文 512，保留全部 248320 输出槽。约 61 MiB 权重、15,903,904 参数，只验证管线、不验证语言质量。原生与混淆两路必须复用此次生成的相同权重 SHA；固定种子不能替代校验。原环境权重 SHA：`160210b9333bd9c516c3d3828fcdb20f95889cf5b583260d53b722072f12a50c`。

```text
artifacts/task02-tiny-model/       # 原生对照：小模型及原 tokenizer
artifacts/task02-service/
  launch.json                     # CPU 参考参数、模型 SHA
  model/                          # 相同权重、config、generation_config
  tokenizer/
    mixed_tokenizer.json           # 混淆 BPE 输入制品
    tokenizer.json                # 输出载体的 ID lookup，不是输入 BPE
    tokenizer_config.json         # 控制 ID、混淆协议
    deployment.json               # profile、文件 SHA
```

服务目录不含原词表、模板、双射。`bos/eos/pad` 保持原数值与配置角色；不能把全部 special token 当作 EOS，也不能手改制品后跳过摘要校验。本节 T02 业务插件不修改 scheduler、sampler、模型 forward 或 XGrammar；另附一个原生 CPU 平台补丁。T03 则另需应用前述指南中的 vLLM 与 XGrammar 两个业务补丁。

## 5. 启动 CPU 服务并运行可信客户端

终端 A：

```sh
"$PY" -m mixed_tokenizer.service serve \
  --deployment artifacts/task02-service --port 8127
```

启动器使用原生 `vllm.entrypoints.openai.api_server`、`--tokenizer-mode mixed_bytes` 和 `MixedRequestGuard`。固定 CPU 环境、FP32、eager、上下文 512、最大并发 4，绑定 `127.0.0.1`。**910B 不用这个启动器。**

终端 B 设置相同变量后：

```sh
curl --fail http://127.0.0.1:8127/v1/models
"$PY" -m mixed_tokenizer.client \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" \
  --trusted-map "$TRUSTED_MAP" --base-url http://127.0.0.1:8127 \
  --text '你好，请输出一个词。' --max-tokens 12
"$PY" -m mixed_tokenizer.client \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" \
  --trusted-map "$TRUSTED_MAP" --base-url http://127.0.0.1:8127 \
  --text '你好，请输出一个词。' --chat --stream --max-tokens 12
```

`--chat` 在可信端应用原模板并关闭 thinking，仍调用标准 `/v1/completions`。普通 BPE 由服务实际加载的混淆 tokenizer 执行，客户端不预计算普通 prompt ID。随机模型输出没有语言质量意义，可能很快输出 EOS。

## 6. 构造混淆 prompt 并直接调用标准 API

在可信端准备请求文件；`prompt` 是以 `mixed-input-v1:` 开头的字符串，内含 profile、摘要、普通段混淆 bytes 的 Base64 和显式 added/control ID。不是裸原文，也不是普通文本的 ID 数组。

```sh
"$PY" scripts/api_example.py prepare \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" \
  --trusted-map "$TRUSTED_MAP" --text '你好，测试混淆推理。' \
  --output artifacts/request.json
curl --fail-with-body --max-time 120 http://127.0.0.1:8127/v1/completions \
  -H 'Content-Type: application/json' \
  --data-binary @artifacts/request.json --output artifacts/response.json
"$PY" scripts/api_example.py decode \
  --artifact "$RUNTIME_ARTIFACT" --trusted-map "$TRUSTED_MAP" \
  --response artifacts/response.json --output artifacts/restored.json
```

`restored.json` 包含还原文本、输入/输出 ID。`prepare` 默认 temperature=0、seed=19、max_tokens=12、ignore_eos=true、skip_special_tokens=false、return_token_ids=true、stream=false；加 `--chat` 可先应用可信模板。脚本拒绝覆盖输出文件，重复测试换文件名。

API 的 `choices[].text` 是 U+E000～U+E0FF 字节载体，显示为私用字符属正常现象。还原顺序为 `carrier_to_bytes → 逆置换 → 增量 UTF-8 解码`。SSE 使用第 5 节客户端，每个 chunk 增量还原，在 `[DONE]` 后 `finish()`，不能逐 token 单独做 UTF-8 replacement。

## 7. 完整复现验收

使用固定 CPU 环境，先停止手动服务，避免多实例占用内存。新结果写 `artifacts/`，保留历史证据不变。

```sh
export MIXED_TOKENIZER_TEST_BUNDLE="$DEMO_ROOT/artifacts/task01"
"$PY" scripts/run_task02_tests.py \
  --source-dir "$SOURCE_DIR" --report artifacts/retest-segmented.json
"$PY" scripts/run_task02_e2e.py \
  --source-dir "$SOURCE_DIR" --native-model artifacts/task02-tiny-model \
  --deployment artifacts/task02-service --trusted-map "$TRUSTED_MAP" \
  --logs artifacts/retest-e2e-logs --report artifacts/retest-e2e.json
```

分段报告应 `status=PASS`、66 tests、零失败/错误/跳过；端到端报告应 `status=PASS`、12 组 PASS。真实冷启动两路服务，比较完整输入 ID、生成 ID、输出 bytes/text，覆盖 SSE、batch、并发隔离、special 过滤、EOS、数字 stop 和负例；不使用 mock 或普通 prompt IDs 绕过分词。

E2E 脚本要求固定 vLLM Git checkout 且恰好应用所附 CPU 补丁，**不能直接用于任意 wheel/NPU 环境，也不能删断言后冒称原验收通过**。参考 [审阅摘要](docs/task02_review.md)、[分段结果](docs/task02_segmented_results.json)、[E2E 结果](docs/task02_e2e_results.json)。跨平台数值差异应定位并记录，不自动豁免。

## 8. 910B 接入验证

### 8.1 软件栈与插件

先确认现场原生 vLLM 0.32.0 能运行，记录 CANN、torch、torch_npu、vllm、vllm-ascend 版本/commit。驱动、CANN、框架、插件按对应版本的[官方兼容矩阵](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html)配套，不能用网页最新版本直接替换项目固定版本。本项目尚无已通过 910B 验证的完整镜像。

运行时需兼容 tokenizers=0.23.2、transformers=5.19.0；可信 chat 前端还核验 Jinja2=3.1.6。若现场不兼容，先记录并适配；不要强制覆盖 NPU 软件栈。也可在 CPU 可信构建机生成制品，再复制小模型/服务目录至设备。

```sh
"$PY" - <<'PY'
from importlib.metadata import entry_points, version, PackageNotFoundError
for name in ('vllm', 'vllm-ascend', 'torch', 'torch-npu', 'transformers', 'tokenizers', 'Jinja2'):
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, 'NOT INSTALLED')
for group in ('vllm.platform_plugins', 'vllm.general_plugins'):
    print(group, [(ep.name, ep.value) for ep in entry_points(group=group)])
PY
```

`VLLM_PLUGINS` 同时过滤 platform/general 插件。**不能只设置 `mixed_bytes`**；已有白名单中保留现场 Ascend 插件名并追加 `mixed_bytes`，以实际 entry point 名称为准。专用受控环境也可 `unset VLLM_PLUGINS`，让 vLLM 自动发现全部已安装插件。不要照搬 `service_environment()` 的 CPU 环境。

### 8.2 原生小模型先行，随后只替换 tokenizer 入口

先单卡 TP=1（小模型 Q/KV head=1，不适合直接 4 卡 TP），保留现场设备可见性及已验证的 NPU 参数。下面 FP32/head_dim32 是与 T02 一致的**待验证起点**，不保证现场算子支持；原生路即失败时先处理平台支持。

```sh
# 先启动原生对照，采集结果后停止，再启动混淆路。
"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$DEMO_ROOT/artifacts/task02-tiny-model" \
  --served-model-name mixed-tiny --host 127.0.0.1 --port 8126 \
  --dtype float32 --tensor-parallel-size 1 \
  --max-model-len 512 --max-num-seqs 4 --max-num-batched-tokens 512 \
  --enforce-eager
```

另一个终端在原生服务运行时保存对照响应（原文只发给这条可信测试基线）：

```sh
curl --fail-with-body --max-time 120 http://127.0.0.1:8126/v1/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"mixed-tiny","prompt":"你好，测试混淆推理。","max_tokens":12,"temperature":0,"seed":19,"ignore_eos":true,"skip_special_tokens":false,"return_token_ids":true,"stream":false}' \
  --output artifacts/native-response.json
```

停止原生服务后，启动混淆服务：

```sh
"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$DEMO_ROOT/artifacts/task02-service/model" \
  --tokenizer "$DEMO_ROOT/artifacts/task02-service/tokenizer" \
  --tokenizer-mode mixed_bytes \
  --middleware mixed_tokenizer.service_guard.MixedRequestGuard \
  --served-model-name mixed-tiny --host 127.0.0.1 --port 8127 \
  --dtype float32 --tensor-parallel-size 1 \
  --max-model-len 512 --max-num-seqs 4 --max-num-batched-tokens 512 \
  --enforce-eager
```

用第 5–6 节客户端测试。远程可用 SSH 端口转发，无需把服务公开。两路对同一原 prompt 使用相同采样参数，比较 `prompt_token_ids`、`token_ids`、还原文本；原生请求仅用于可信对照。若需改变 head_dim/dtype，应另建配置和证据、同步改变两路，不能手改已有 manifest 或复用历史 PASS。

执行第 6 节的固定示例（不加 `--chat`），得到 `restored.json` 后比较：

```sh
"$PY" - <<'PY'
import json
from pathlib import Path
native = json.loads(Path('artifacts/native-response.json').read_text())
mixed = json.loads(Path('artifacts/restored.json').read_text())
a, b = native['choices'][0], mixed['choices'][0]
assert a.get('prompt_token_ids', native.get('prompt_token_ids')) == b['prompt_token_ids']
assert a['token_ids'] == b['token_ids']
assert a['text'] == b['text']
assert a['finish_reason'] == b['finish_reason']
print('PASS: prompt IDs, output IDs, restored text and finish reason')
PY
```

如果仅文本尾部不同，须按 T02 设计中的“最终不完整 UTF-8”边界检查原始 bytes；不能直接忽略文本断言。这条 smoke test 不替代完整的 12 组端到端用例在 NPU 上重新适配和执行。

### 8.3 后续正式 27B 模型的集成入口

`service build` 只接受 tiny 模型。正式模型单独打包混淆 tokenizer：

```sh
"$PY" -m mixed_tokenizer.deployment \
  --artifact "$RUNTIME_ARTIFACT" --output artifacts/tokenizer-deployment
```

原生 `--model` 指向正式权重，`--tokenizer` 指向该目录，保留 `--tokenizer-mode mixed_bytes`、middleware 和当前客户端使用的 `--served-model-name mixed-tiny`。T04-A之后的新v2 tokenizer制品不绑定服务长度，旧v1按只读兼容加载；服务长度仍须满足模型配置及vLLM原生检查。本机已验证8192上下文下3500个输入ID和实际1000步生成。**正式27B权重、混合注意力、910B平台算子、四卡、MTP和目标性能仍待验证**，不能由本机结果外推。

## 9. 模块、文档与边界

| 模块 | 功能 |
|---|---|
| `build.py` / `permutation.py` / `bpe.py` | 双射、混淆词表/merge、保留 ID 的段内 BPE |
| `frontend.py` | 可信模板、正规化、预切分、added 识别、混淆/还原 |
| `deployment.py` | 可直接加载的 tokenizer 目录及摘要 |
| `vllm_plugin.py` / `vllm_tokenizer.py` / `vllm_renderer.py` | 原生插件注册、服务分词和输出解码 |
| `service_guard.py` | 拒绝未适配入口 |
| `tiny_model.py` / `service.py` / `client.py` | 小模型、CPU 启动器、可信客户端 |
| `patches/vllm-0.32.0-cpu-slot-mapping.patch` | CPU fallback 参数绑定/PAD 尾部修复，两路同时应用，不是 NPU 补丁 |

方案三 S1/S2/S3、测试规格、T01/T02 代码增补和 SHA 见 [文档索引](docs/DOCUMENTS.md)。实现理由、配置修改及反例见 [T02 设计增补](docs/task02_design.md)和对应 DOCX。

| 能力 | 当前状态 |
|---|---|
| 无约束文本、完整 prompt ID、输出还原 | CPU 已验证 |
| 可信 chat（thinking 关闭）、SSE、batch、低并发 | CPU 已验证 |
| 数字 stop、EOS、special/non-special added 过滤 | CPU 已验证 |
| 文本 stop、服务端 chat、echo、logprobs 文本、裸 ID、embedding、多模态输入 | Demo 拒绝，未完成适配 |
| Grammar/schema/XGrammar/bitmap | 本节 T02 流程不能开启；当前 T03 实现和验证范围见专用指南 |
| thinking 分段约束、工具文本解析 | 尚未适配 |
| MTP/其他投机、27B 正式权重、混合注意力/视觉、910B、设备异步调度 | 尚未验证，CPU 原生关闭异步调度 |
| 长输入与输出 | 本机已验证3500个实际输入ID及1000步生成；更长序列与正式模型另行验收 |
| 边云拆分、目标TTFT/吞吐 | 未实现边云拆分，本机测量不构成目标性能结论 |

常见失败：来源 SHA 错误→检查 revision/五文件；插件未发现→同一 Python 安装及 `VLLM_PLUGINS`；profile/摘要不匹配→两端是否混用不同构建；输出私用字符→执行还原；NPU 原生路失败→平台支持；CPU slot mapping→固定 CPU 补丁，不能盲目用于 NPU。

原资产、实际随机双射、模型、制品、请求和日志放在忽略的 `artifacts/`，不进入 Git 历史。远端代码仓库仅含必要代码、固定来源元数据和文档证据；Release 另附公开的固定原 tokenizer/config 快照及许可证用于复现，不含权重或实际双射。
