# 混淆字节约束解码集中式 Demo

当前完成范围是 **S4–S5 六子任务中的第 1 项：离线字节双射与混淆 tokenizer**。本仓库保持独立模块，尚未修改或运行 vLLM、XGrammar 和模型。

## 运行环境

- 实现：Python ≥ 3.10；运行时只使用标准库。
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

最终接入目标是：**vLLM 服务启动时直接导入离线混淆制品，不先加载原词表再做混淆**。第 2 项需在实际 tokenizer 创建/加载位置加入加载器与接口适配，并覆盖需要 tokenizer 的前端、引擎和 worker。该接入尚未实现；制品加载不会自动完成原模板、NFC、预切分和 added-token 识别，这些仍归可信前处理。

第 2 项必须交付可部署的离线制品目录、配置和启动命令，从服务未启动状态启动目标 vLLM，并通过完整文本请求验证真实模型推理与输出还原。独立 tokenizer 测试或测试脚本预计算 prompt IDs、绕过服务分词入口的运行，均不能代替此验收。字段处理与证据要求见 `docs/CHECKPOINTS.md`；本项代码仍未开始 vLLM 接入。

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

这是自定义 bytes tokenizer，**不能直接交给 HF AutoTokenizer，也不能接受任意 Unicode prompt**。本项接口要求调用方已经按原 tokenizer 前端生成规范字节分段。完整前处理、模板、added-token 提取和 vLLM 接入属于第 2 项。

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

## 边界

本任务不证明完整 prompt ID 相等、模型推理结果相等或约束位图相等。原生 TokenizerInfo 的分类、排序 σ、trie 及相关布局保留属于第 3 项，禁止直接对混淆 bytes 重排序来构造替代布局。

当前目标是常规服务链路不呈现明文，且 Token ID 不变；不是加密安全或对拥有原始词表的攻击者保密。生成的实际置换表与 tokenizer 制品均被 `.gitignore` 排除，不进入提交。
