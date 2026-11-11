# 混淆字节约束解码集中式 Demo

**T01 已通过用户检查并提交**：`fc1e3b4e463709d2fc26c3a7e3ae93d46d891c41`，tag `demo-t01-tokenizer`。

当前已完成实现和验证、等待用户检查 **T02：27B 完整 tokenizer 分段验证＋固定随机权重最小模型真实 vLLM 集成验证**。实现范围、验收和限制见 `docs/task02_design.md`；66项分段回归与12组真实服务验收全部通过，详见T02测试报告。27B 正式权重及 910B3 验证移至 T04。

## T01 运行环境与历史边界

- T01 核心实现：Python ≥ 3.10；段内 BPE 运行时只使用标准库。T02 的 vLLM 集成另需下文列出的环境。
- 差分测试：`tokenizers==0.23.2`，调用其原生 Rust BPE。
- 模型资产：固定 `Qwen/Qwen3.8-27B` revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`。
- 源文件列表与 SHA-256 在 `src/mixed_tokenizer/reference.py`。源码适配器验证完整文件内容，不能只修改文件名冒充相同版本。
- 仅需 tokenizer/config 五个小文件，不需要模型权重或 NPU。

可以在隔离环境安装测试依赖：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-test.txt
```

## 输入格式与云侧加载目标

离线输入是模型发布目录配套的 `tokenizer.json`、`tokenizer_config.json`、`config.json` 和 `generation_config.json`。当前适配器还核验 S1 保存的 `model_info.json` 来源快照；该快照不是 HF tokenizer 的标准运行文件。本项不读取 `.safetensors` 等模型权重文件，不修改 embedding 或输出 head。

输出 `runtime/mixed_tokenizer.json` 使用本项目的 `mixed-byte-bpe-v1` 格式。它与原 `tokenizer.json` 都采用 JSON 容器，但不是相同协议，不能只改文件名交给未修改的 HF `AutoTokenizer` 或 vLLM。当前已实现的直接加载入口是 `MixedTokenizer.from_file()`。

接入目标是：**vLLM 服务启动时直接导入离线混淆制品，不先加载原词表再做混淆**。T01 交付段内 BPE 制品；T02 新增 tokenizer 加载器、renderer 和可信前处理，见文末部署说明。原模板、NFC、预切分和 added-token 识别仍归可信前处理。

第 2 项必须交付可部署的离线制品目录、配置和启动命令，从服务未启动状态启动目标 vLLM，并通过完整文本请求验证真实模型推理与输出还原。独立 tokenizer 测试或测试脚本预计算 prompt IDs、绕过服务分词入口的运行，均不能代替此验收。字段处理与证据要求见 `docs/CHECKPOINTS.md`。

## 导出与加载

下面命令从本仓库根目录运行；`SOURCE_DIR` 指向包含五个固定资产的目录。输出目录必须不存在，其父目录必须已存在。

```sh
mkdir -p artifacts
PYTHONPATH=src .venv/bin/python -m mixed_tokenizer build \
  --source-dir "$SOURCE_DIR" --output-dir artifacts/task01
PYTHONPATH=src .venv/bin/python -m mixed_tokenizer inspect \
  artifacts/task01/runtime/mixed_tokenizer.json
```

导出为两个职责不同的目录：

- `runtime/mixed_tokenizer.json`：混淆普通词表、混淆 added-token bytes、原 ID merge 边与 rank、配置绑定和表摘要。运行时不需要原始 tokenizer 或置换表。
- `trusted/byte_permutation.json`：完整字节双射，仅可信前处理/输出还原端读取。目录权限 0700、文件权限 0600。不要把整个导出根目录复制给推理 worker。

`profile_id` 是独立随机 UUID4；不是映射表的编码。`permutation_commitment` 是带 profile 域分隔的 SHA-256 摘要，用于检测私有表与运行制品误配。摘要不是签名；不能防止攻击者同时替换制品与可信期望摘要。

这是自定义 bytes tokenizer，**不能直接交给 HF AutoTokenizer，也不能接受任意 Unicode prompt**。T01 接口要求调用方已经按原 tokenizer 前端生成规范字节分段。T02 通过专用加载器和可信前处理接入 vLLM。

```python
from pathlib import Path
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.build import load_trusted_mapping  # 仅可信端导入

runtime = MixedTokenizer.from_file(Path("artifacts/task01/runtime/mixed_tokenizer.json"))
mapping = load_trusted_mapping(
    Path("artifacts/task01/trusted/byte_permutation.json"),
    profile_id=runtime.profile_id,
    artifact_digest=runtime.artifact_digest,
    permutation_commitment=runtime.permutation_commitment,
)
# 仅演示单段 bytes，不代表完整 prompt 前处理已经实现。
original_segment = b"hello"
ids = runtime.encode_segment(mapping.apply(original_segment))
mixed_output = b"".join(runtime.token_bytes(token_id) for token_id in ids)
assert mapping.restore(mixed_output) == original_segment
```

普通段仅执行 BPE，不重新识别控制标记。可信端已识别的 added token 通过 `accept_added_id` 验证 ID；`token_bytes` 始终返回原始混淆 bytes，不按 HF special 标记跳过内容，不做 UTF-8 replacement。padding ID 没有字节表示，必须报错。

## 复现验证

```sh
PYTHONPATH=src .venv/bin/python scripts/run_tests.py \
  --source-dir "$SOURCE_DIR" --report docs/task01_test_results.json
```

测试包括 P0–P10 映射、全部 248044 普通词项的原生 BPE 差分、全部 248077 真实 ID 的 bytes 对比、全部 247587 merge、243 个 padding ID，以及 rank/tie/stale、段边界、制品负例和私有表误配。随机字节输入只证明段内 BPE 契约，不将其冒称完整规范文本输入。

测试报告必须包含真实结果，不以当前 README 宣称通过。正式评审证据见 `docs/task01_test_results.json` 和 `docs/task01_review.md`。检查结果与代码后，用户确认通过才创建阶段 commit/tag；检查点规则见 `docs/CHECKPOINTS.md`。

## T01 证据边界

T01 证据不证明完整 prompt ID 相等、模型推理结果相等或约束位图相等。前两项由 T02 验证；原生 TokenizerInfo 的分类、排序 σ、trie 及相关布局保留属于 T03，禁止直接对混淆 bytes 重排序来构造替代布局。

当前目标是常规服务链路不呈现明文，且 Token ID 不变；不是加密安全或对拥有原始词表的攻击者保密。生成的实际置换表与 tokenizer 制品均被 `.gitignore` 排除，不进入提交。

## T02 集中式部署与运行

T02 使用 vLLM `0.32.0` 精确提交 `5df63a7203cdb9328d824a27b682e77c7b9928be`。通过 `vllm.general_plugins` 注册 `mixed_bytes` tokenizer/renderer，通过原生 `--middleware` 加载能力校验；不修改 scheduler、sampler、model forward 或 XGrammar。本机另需修复原生CPU slot-mapping参数错位，补丁为`patches/vllm-0.32.0-cpu-slot-mapping.patch`，两路同时应用。固定环境依赖见 `requirements-task02.txt`，构建及补丁复现见 `docs/task02_environment.md`。

以下命令从本仓库目录执行。`SOURCE_DIR` 指向固定 27B 的五份原 tokenizer/config 资产，`RUNTIME_ARTIFACT` 指向 T01 的 `runtime/mixed_tokenizer.json`，`TRUSTED_MAP` 指向配套私有表。三个变量都需要真实存在的绝对路径。

```sh
# 只生成约61 MiB固定随机权重，不下载27B训练权重。
.venv/bin/python -m mixed_tokenizer.tiny_model \
  --source-dir "$SOURCE_DIR" --output-dir artifacts/task02-tiny-model

# 服务目录只有原数值权重、测试模型配置和混淆tokenizer；不复制原词表或私有表。
.venv/bin/python -m mixed_tokenizer.service build \
  --model artifacts/task02-tiny-model --artifact "$RUNTIME_ARTIFACT" \
  --output artifacts/task02-service

# 新进程启动原生vLLM HTTP服务。需先用uv安装本仓库editable包以注册插件。
.venv/bin/python -m mixed_tokenizer.service serve \
  --deployment artifacts/task02-service --port 8127
```

在另一个终端运行可信客户端。原文本的模板、正规化、added提取和预切分在此完成，普通BPE由服务实际加载的混淆tokenizer执行。服务使用标准 `/v1/completions`；Chat请求在可信端渲染后也通过该入口提交。

```sh
.venv/bin/python -m mixed_tokenizer.client \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" \
  --trusted-map "$TRUSTED_MAP" --text '你好，请输出一个词。' --chat --stream
```

测试模型只有一个原生Qwen full-attention block，输出不代表语言能力。普通及added ID、248320输出槽都保留；混淆前后加载相同权重SHA。原生/混淆端到端对照由以下脚本创建两个真实服务器进程执行，不用mock模型或客户端prompt IDs：

```sh
.venv/bin/python scripts/run_task02_tests.py \
  --source-dir "$SOURCE_DIR" --report docs/task02_segmented_results.json
.venv/bin/python scripts/run_task02_e2e.py \
  --source-dir "$SOURCE_DIR" --native-model artifacts/task02-tiny-model \
  --deployment artifacts/task02-service --trusted-map "$TRUSTED_MAP" \
  --logs ../report/work/s4_task02/e2e_logs --report docs/task02_e2e_results.json
```

T02拒绝文本stop、裸prompt ID、embedding、多模态、服务端chat模板、Grammar、工具解析等未适配入口。数字stop ID、EOS、special过滤分别验证；开启MTP及27B正式部署不属于本项。私有输出字节经U+E000到U+E0FF的无损载体经过HTTP/SSE，可信客户端逆置换后增量UTF-8解码。
