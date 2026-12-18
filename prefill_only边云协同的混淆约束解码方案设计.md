# prefill-only 边云协同的混淆约束解码方案设计（方案二）

> **方案口径**：本文采用用户口径的“方案二”。可信边侧先在原始语义域完成约束编译，得到可执行中间产物，再对该中间产物施加私有字节置换 σ，发布不可变 mixed artifact；云侧只接收 handle、artifact 元数据和必要的 LWD 控制信息，不把**完整原始** JSON Schema、regex、choice、EBNF、Lark 或 structural-tag 源文档作为 wire 字段上传，也不接收原始 tokenizer 字节或 σ/σ⁻¹。该边界不保证字段名或源片段匿名：lgram artifact 可能保留明文 grammar/symbol/lexeme/capture 名称，其中可能与原 schema 字段名或 structural-tag 名称重合，必须单独做泄露评估。
>
> **总体架构**：保留已修正的 prefill-only LWD 生产链路：边侧完成输入渲染、媒体处理、embedding 和 UP；云侧完成 Transformer、最终 norm、运行时 embedding/head、grammar bitmask、采样和 KV；DOWN 传最终 hidden rows 以及 rank/accepted/finish 元数据；边侧用自己的 `lm_head` 执行 `compute_logits`、raw-rank replay、原始 detokenizer/parser 和最终输出验证。unconstrained request 保留当前 edge stop；Phase 1 的 mixed handle 请求拒绝用户 stop。云侧直接回传 Token ID 仅是诊断旁路，不是生产输出合同。
>
> **重要命名说明**：WSL 中的集中式仓库自述为 `scheme3`/“方案3”，而本项目讨论的是用户所称的“方案二”。下文以“方案二”描述目标设计，以源码中的 `scheme3` 名称标注实现事实；不把命名差异误判为不同技术路线。
>
> **文档性质**：目标设计，不是当前 LWD 源码已经完成的实现。文中使用：
>
> - `[代码事实]`：已在指定源码中看到的事实；
> - `[工作树事实]`：当前 WSL 工作树已有实现，但 §0.3 未找到对应可复现 commit/tag；不等同于已发布版本；
> - `[仓库报告]`：仓库内报告或验收文档的陈述，本次没有重新执行；
> - `[仓库文档]`：仓库内设计/支持列表/说明文档的陈述，不等同于真机验收；
> - `[方案设计]`：本文提出的 LWD 接入设计；
> - `[待实现]`：需要后续移植或新增；
> - `[待验证]`：需要真实运行、真机或安全评审；
> - `[诊断旁路]`：只用于诊断，不属于生产合同；
> - `[安全边界]`：不能被当前实现满足的安全属性。
>
> **版本日期**：2026-12-11。
>
> **关联文档**：`D:\Constrained-Decoding\方案二_完整部署指导.md` 已定稿，本文只引用其 profile、artifact 和部署边界，不修改该文档。
>
> **唯一允许修改的目标文件**：`D:\Constrained-Decoding\prefill_only边云协同的混淆约束解码方案设计.md`。本轮没有修改定稿部署指导，也没有修改任何源码仓库。

---

## 0. 源码事实根目录、版本边界与审计限制

### 0.1 LWD 架构事实根目录

LWD 的分布式推理、模块 ownership、UP/DOWN、rank replay、当前 structured-output 迁移和模型支持事实，只来自以下两个仓库：

- `D:\vllm_v23.0_prefill_only-fix-lwd-scheduler-backports`
- `D:\vllm-ascend_v23.0_prefill_only-fix-lwd-scheduler-backports`

这两个仓库定义的是 prefill-only 边云协同架构，不包含 `mgram`/`lgram` mixed artifact 实现。

### 0.2 集中式方案二事实根目录

集中式穿刺的 handle、双后端、artifact、reasoner、process isolation 和能力集事实，只来自以下 WSL 仓库：

- `\\wsl.localhost\Ubuntu-24.04\home\administrator\Constrained-Decoding2\vllm`
- `\\wsl.localhost\Ubuntu-24.04\home\administrator\Constrained-Decoding2\mixed-tokenizer`
- `\\wsl.localhost\Ubuntu-24.04\home\administrator\Constrained-Decoding2\xgrammar`
- `\\wsl.localhost\Ubuntu-24.04\home\administrator\Constrained-Decoding2\llguidance`

`D:\Constrained-Decoding\mixed-tokenizer-scheme3` 不再作为集中式事实来源；本文不引用该目录中的结论。

### 0.3 集中式仓库版本

| 仓库 | 分支/提交 | 额外边界 |
|---|---|---|
| vLLM | `feature/eight-features`；HEAD `5ebdc2eb1555c42bac75a60dc99422bf74895608` | 仓库 `SCHEME3_DEMO.md` 自述 native base 为 `5df63a7203cdb9328d824a27b682e77c7b9928be`，并报告版本 `0.32.0`；当前工作树洁净度未由本轮 shell 验证 |
| mixed-tokenizer | `feature/eight-features`；HEAD `b82d46dd24d45f9f230c0bbaeb2517581e99b8c2` | reflog 没有新的提交；lgram、process isolation、distribution 等当前工作树改动没有可复现的 commit/tag |
| XGrammar | `demo/scheme3-grammar`；commit `47bd5ed57a5dc8f646e1dd3c617cf3af7fac9793` | `grammar_ir.py` 固定的 native commit 为 `97787376faee5ed8466cfad57c99855e4ce2f6aa`；当前工作树洁净度未由本轮 shell 验证 |
| LLGuidance | `demo/scheme3`；commit `4b1bdd7eaab212dacdbcebcd71ad84d194dfc629` | Scheme-3 的 `derivre/`、`scheme3/` 等工作树内容没有新的提交点；不能把当前工作树当作已发布版本 |

### 0.4 本次审计限制

- 本轮主要是静态源码阅读和仓库内报告核对。
- 多个审计会话中的 PowerShell 以 `[exit code: 3221225794]` 失败，因此没有执行 `git status`、构建、pytest、cargo test 或真机测试。
- 文中出现“测试覆盖”时，表示仓库中存在对应测试/断言，不表示本次已经运行通过。
- 仓库报告中的 S0–S6、P2/P3 等结果必须按其声明范围理解；不能据此宣称正式 27B/910B3/NPU、真实 MTP、生产性能或统一九模型验收。

---

## 1. 结论先行

### 1.1 正确的方案二顺序

方案二不是“对原始约束 JSON 做字节替换”。正确顺序是：

```text
原始约束源
  -> 可信原生语义前端
  -> 原始字节域编译/优化
  -> 可执行中间产物
  -> σ/byte conjugation
  -> 不可变 mgram 或 lgram artifact
  -> 云侧校验、导入并重建 compiled grammar / prepared matcher
  -> 每请求 request-local matcher
  -> bitmask / consume / rollback / reset
```

两种后端的实现形态不同，但语义顺序相同：

#### XGrammar `mgram`

1. 规范化 frontend options，校验 source kind 和 nesting。
2. 用原始 tokenizer 建立 native `TokenizerInfo`，并校验 σ 后 mixed token bytes。
3. 用原始约束源构造 native `xgr.Grammar`；不对 schema 语法本身做 σ。
4. 调用 `prepare_byte_grammar()`，得到 optimized grammar 和 byte compilation plan。
5. 执行 semantic gate；`auto` 模式只对已审查的 typed capability 失败做回退。
6. 对 optimized grammar 和 plan 做 σ 翻译。
7. 以 canonical JSON digest 发布不可变 `mgram_<64hex>.json`。
8. 云侧校验 profile、layout、options、digest 和 capability，再调用 `compile_optimized_byte_grammar()`。
9. 每请求创建 `GrammarMatcher`；compiled context 可共享，matcher 不可跨请求复用。

#### LLGuidance `lgram`

1. 可信前端把 JSON Schema、regex、Lark、EBNF、choice 或 structural tag 序列化到 LLGuidance 原生 grammar。
2. 绑定原始 tokenizer、mixed artifact 和 σ；原始字节域先完成 grammar lowering。
3. 在原始 trie 上建立 slicer，并先把 slicer 的 extra lexemes 加入 lexer。
4. 对 lexer DAG、skip class、int-range 语法字节做一次性原子 byte conjugation；二次共轭被拒绝。
5. 收集 forced suffix tokenization 和 direct-event mask 映射，并做固定点/回放一致性检查。
6. 导出 `llguidance-mixed-prepared-grammar-v1` deployment envelope，包含 native semantics、binding、ABI 和 payload digest。
7. 云侧以 canonical-free mixed environment 导入 prepared bytes；不持有 native tokenizer、σ 或完整原始 grammar 文档，但 prepared artifact 可能保留明文名称/片段。
8. 每请求创建新的 deployed matcher；prepared bytes/environment 可缓存，matcher 不可共享。

`lgram` 的 Rust `prepare_scheme3_grammar()` 在一个可信调用中完成原始域编译、slicer、共轭和 native-semantics 收集；它没有把“共轭前的中间文件”单独持久化。逻辑上仍然是“先编译，再对可执行中间产物做混淆”，不能把 API 形态误写成“云侧重新编译原始约束”。

### 1.2 prefill-only 总体分工

```text
可信边侧：
原 Prompt / 媒体 / 原约束
  -> 原 tokenizer / Chat 模板 / 媒体 processor
  -> 原 Token IDs
  -> 原约束 -> mgram/lgram artifact
  -> 文本与媒体 embedding
  -> UP embeddings + 模型专属路由载荷
  -> 接收 DOWN hidden + rank/accepted/finish
  -> 边侧 lm_head + stable raw-rank replay
  -> 原 Token IDs -> 原 detokenizer / parser（handle Phase 1 无用户 stop）
  -> 原约束最终验证
  -> 文本输出

云侧：
handle + 不可变 mixed artifact
  -> mixed tokenizer/profile/ABI 校验
  -> mixed compiled grammar / prepared matcher
  -> Transformer prefill/decode + KV cache
  -> raw logits
  -> mixed grammar bitmask
  -> 采样
  -> raw-logit rank 编码
  -> DOWN hidden + rank/accepted/finish metadata
```

### 1.3 关键设计结论

1. **边侧是原始约束和 σ 的唯一可信持有者。** 原始约束可以保留在边侧 request-local trusted sidecar，用于最终防御性验证；它不进入 LWD wire。
2. **云侧仍是约束 mask、采样和 matcher 推进的权威执行方。** 边侧不为每个输出 Token 再运行一份 mixed matcher。
3. **边侧必须保留 `lm_head`。** 生产 DOWN 不是 Token ID，而是采样行的最终 hidden；边侧必须自行 `compute_logits()` 并按云侧 rank 回放。
4. **云侧需要 mixed tokenizer runtime，但不需要原始 tokenizer。** 云侧用 mixed deployment/profile 满足 grammar、parser 和 terminal binding 依赖，不对 Prompt 做 mixed BPE。
5. **LWD wire 复用 `LwdRequestNotify.structured_outputs` 字段名，但 v6 中只能承载严格 handle/backend envelope。** 不再发送当前 v5 的全部 structured-output 公共字段。
6. **artifact 分发和 readiness 必须独立于请求消息。** 大 artifact 不进入调度消息，也不复用 UP/DOWN tensor 数据面。
7. **每个云 DP 必须显式声明一个 mixed backend。** 集中式 manager 会锁定首个成功初始化的 backend；LWD 不允许一个 engine 在运行时切换 `mgram`/`lgram`。
8. **边侧 builder 可以使用可信 `auto`，但 fallback 只发生在构建期。** 只有 typed `XGrammarCapabilityError` 的已审查原因可以回退到 Guidance；云侧运行期禁止 fallback。
9. **云侧必须在 generation-config 更新前执行 handle/capability 验证。** 当前 LWD 只用 `{}` 加一个 edge EOS，无法满足 mixed backend 的精确 stop-token binding。
10. **rank 必须定义在 raw logits 上。** grammar mask、penalty、temperature 和其他 sampler 处理只能影响采样，不能改变 rank domain。MRV2 当前捕获可变张量引用，是已确认的 P0 缺陷。
11. **speculative 不是 blanket disable。** 集中式已有 ngram/draft 和 grammar rollback 证据，但 LWD 上线仍须先修复 MRV2 raw-rank 并通过 accepted-row/rank replay 测试；真实 MTP 未验证。
12. **σ 是混淆，不是加密；SHA-256 handle 是完整性/绑定，不是发布者认证。** artifact store 仍需认证发布、ACL、防回滚、不可变文件和 release allowlist。
13. **九模型是目标范围，不是当前 LWD 已验证范围。** 当前 LWD 支持列表只给出 DeepSeek-V4-Flash、实验性 GLM-5.2 和 Qwen3.6-27B；其余 profile 必须逐个验证。
14. **LLGuidance 的隐私边界较弱于“完全匿名”。** prepared wire 不把完整原始 schema/Lark/regex/structural-tag 源文档作为字段上传，但可能保留明文 grammar/symbol/lexeme 名称、capture 名称和 warnings；这些名称或片段可能与原约束重合，不能宣称“没有任何源文本信息”。
15. **当前实现不是生产 rollout。** 集中式报告仍有 P4/P5 in progress、LLGuidance stage4 `NOT_PASSED`、全量回归未绿等限制；本文只给目标设计。
16. **readiness 必须是完整 runtime import/compile。** `validate_mixed_handle()` 只算 Python preflight；mgram 要取得 compiled context，lgram 要经过 Rust import/create-matcher canary，之后才能发布 `ARTIFACT_READY`。
17. **Phase 1 handle 不支持用户 stop。** 文本/numeric stop 都 fail fast；未来 edge-only stop 必须先定义 abort、迟到 C2E、matcher/KV 清理和 partial-output 语义。
18. **空 constrained bitmask 不能交给 sampler。** Phase 1 单 legal bit 仍走 sampler；`apply_bitmask`/non-terminated row 无 legal bit 时返回 `NO_LEGAL_TOKEN`；`EOS_ACCEPTED`、stopped-before-EOS 与 request finish 必须分开，artifact fetch/readiness 使用有界 deadline/retry。

---

## 2. 当前 LWD 基线：必须保留的事实

### 2.1 UP/DOWN 数据面

`[代码事实]` 当前生产链路是：

- UP 是扁平 bf16 payload：`[embeds | Hash-MoE expert-ID bytes | Engram bucket-index bytes]`，大小为 `T * (H + 4*L*K + 4*E*C)`。
- DOWN 只包含 bf16 hidden rows `[R, H]`。
- `LwdC2eNotify` 携带 `top_id_ths`（实际是每请求 rank 段，不是 Token ID）、`num_accepted_tokens`、`req_ids`、`finish_reasons`、`down_seqno`、`prefix_nonces`；`token_ids` 仅诊断旁路使用。
- 直接 Token-ID passthrough 只用于 `DISABLE_DOWN`/`SKIP_SAMPLE` 诊断旁路，不是生产输出合同。

方案二只改变约束 artifact 和 grammar 生命周期，不改变 UP/DOWN tensor 语义、rank 公式或 edge replay 责任。

### 2.2 LWD 模块 ownership

`[代码事实]` `LWD_MODULE_OWNERSHIP` 是权威：

- edge 和 cloud 都保留 `model.embed_tokens` 与 `lm_head`；
- cloud 保留 `model.layers`、`model.norm`、`model.mtp`；
- edge 保留 visual/vision/aligner/image 等输入侧模块；
- cloud 不重跑边侧媒体 encoder。

Scheme 2 不应通过重新切分权重来“隐藏” grammar。云侧需要 runtime embedding/head 和 mixed grammar runtime；边侧仍需要原始 embedding、原始 tokenizer、原始输出解析和 `lm_head`。

### 2.3 当前控制面和 structured-output 迁移

`[代码事实]`：

- 控制面使用双向 ZMQ ROUTER/DEALER；cloud 监听，edge 连接；每个 cloud DP 一条 link。
- 当前 `LWD_MESSAGE_VERSION = 5`，`LWD_LINK_PROTOCOL_VERSION = 1`。
- `LwdRequestNotify` 已有 `structured_outputs`、`reasoning_ended`、`reasoning_parser_kwargs`、`ignore_eos`、`stop_token_ids`、`min_tokens` 和 edge-resolved `eos_token_id`。
- 当前 `lwd_encode_structured_outputs()` 会发送 structured-output 公共字段 `fields`，并把私有 `_backend` 弹出后以 wire key `backend` 发送；`_backend_was_auto` 不上 wire。实际 v5 envelope 是 `{"fields": ..., "backend": ...}`，这正是 Scheme 2 必须替换的 wire。
- cloud 拒绝 `skip_tokenizer_init=True`，因为 grammar runtime 需要 tokenizer。
- cloud 构造 `Request(prompt_token_ids=None, reasoning_ended=..., reasoning_parser_kwargs=...)`，并显式调用 `structured_output_manager.grammar_init(request)`。
- edge picker 的 `lwd_grammar_ready()` 当前读取 native `structured_request.grammar`；当前 native 路径因此会在 edge 编译一份原 grammar，仅用于 picker readiness。Scheme 2 必须改成 artifact/readiness 语义，不能为了 picker 再编译原始约束。实现时不能只替换 `structured_request` 取值：当前函数在 request status 不是 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 时会直接返回 true，而 Scheme 2 绕过 edge native grammar 后通常不会进入该状态；因此 mixed request 必须先无条件检查 artifact readiness，再处理 legacy native status。

### 2.4 当前 sampling/EOS 缺口

当前 `_lwd_build_sampling_params()` 先构造 sampling params、调用 `update_from_generation_config({}, req_notify.eos_token_id)`，之后才 decode/attach `structured_outputs`，没有执行 centralized mixed handle 的显式 `verify()`。这不足以满足 mixed backend：

- mixed backend 要求 `sampling_params.all_stop_token_ids` 与 tokenizer/generation EOS 的有效集合精确相等；
- 当前 wire 的单个 edge EOS 不能替代 mixed tokenizer 与 model generation config 的联合绑定；
- centralized mixed validation 会在 generation-config 更新前拒绝非空用户 `stop_token_ids`、`ignore_eos`、`min_tokens` 等能力外字段；
- 后续 `update_from_generation_config()` 才填充有效 stop union，因此验证顺序必须是“先 verify，再 update”。

### 2.5 当前 reasoning 传输

当前 LWD 已经把 edge 计算的 `reasoning_ended` 和 `reasoning_parser_kwargs` 送到 cloud。当前 edge packer 是从 `request.structured_output_request` 取得这两个值；Scheme 2 若绕过 edge native grammar，就必须用独立 LWD sidecar 保留它们，不能让 reasoning state 随 native structured request 一起消失。当前 `lwd_encode_reasoning_parser_kwargs()`/`lwd_decode_reasoning_parser_kwargs()` 只是通用 JSON 编解码，因此 allowlist、类型和大小限制必须在 trusted frontend/edge 侧显式执行，不能假定 wire codec 已完成过滤。

Scheme 2 必须保留这一事实：

- cloud 没有 Prompt Token IDs；
- mixed tokenizer 不能在 cloud 对明文重新编码；集中式 parser engine 对 mixed tokenizer 要求可信 token 序列，因此“已注册 mixed reasoner”不等于 LWD cloud 可以独立运行它；
- cloud 不得为了运行 mixed reasoner 而重新获得 Prompt Token IDs；
- LWD 只应使用空 reasoner 加 edge state，或使用已证明只依赖 edge `reasoning_ended`/allowlisted kwargs 的 mixed reasoner 路径；其他路径 fail closed；
- edge 继续负责原始 reasoning parser、原始 detokenizer 和输出 parser；
- cloud 只使用 edge 提供且经过 allowlist 的 reasoning state 来决定 grammar 生效边界。

---

## 3. 集中式方案二实现事实

### 3.1 vLLM handle 接入

`[代码事实]` 集中式 vLLM 已实现：

- `StructuredOutputsParams.serialized_grammar_handle`；
- `StructuredOutputOptions.SERIALIZED_GRAMMAR`；
- handle 直接映射为 `(SERIALIZED_GRAMMAR, handle)`；
- `validate_mixed_handle()` 根据 handle/artifact 返回 backend；其 docstring 明确“without invoking its compiler”，因此它是 Python-side artifact/backend preflight，不是 mgram compiled-context 或 lgram Rust import 的完整运行时校验；
- `mgram_` 的 backend 判定在外部 mixed-tokenizer 包中，XGrammar backend 本身不检查 `mgram_` 前缀；
- Guidance backend 另有 `lgram_` 前缀检查；
- mixed backend 只接受 prepared handle，不把 handle 重新解释为 JSON、EBNF、regex 或 choice；
- `StructuredOutputManager` 在首个成功初始化后锁定 mixed backend；
- mixed acceptance 异常终止当前请求，不重试另一个 backend；
- mixed V1 使用纯 PyTorch bitmask application；V2 有自己的 Triton 路径；
- 当前没有 mixed startup capability probe，失败可能延迟到首个请求。
- 集中式 frontend 与 engine-core 可能各自构造 tokenizer；任何执行 handle validation 的进程与任何执行 matcher compile 的进程都必须绑定同一 mixed deployment/profile/artifact digest。

因此 LWD 设计不能写成“vLLM 自己识别 `mgram_`”。正确合同是：请求类型为 `SERIALIZED_GRAMMAR`，外部 `validate_mixed_handle()` 决定 backend，且必须与 cloud 配置和 handle 前缀一致；但该调用只完成 preflight，完整 artifact import/compile 仍由 backend runtime 在 readiness 或 `grammar_init`/matcher creation 阶段完成。

### 3.2 XGrammar `mgram` 事实

`[代码事实 + 工作树事实]` `mgram` 的 payload 包含：

- `format`；
- `backend_commit`；
- `serializer_version`（当前 `v16`）；
- `profile_id`；
- `profile_sha256`；
- `tokenizer_layout_digest`；
- `compile_options_digest`；
- `grammar_json`；
- `plan_json`；
- `capability_manifest`；
- `frontend_options`（可选）；
- `experimental_unproven`、`semantic_risks`（仅显式 experimental 路径可出现）。

导入侧把 `frontend_options`、`experimental_unproven`、`semantic_risks` 三者都视为 optional key，而不是要求 payload key 集合精确相等。LWD production importer 应允许但严格校验 `frontend_options`，并默认拒绝 `experimental_unproven`/`semantic_risks` 的出现；只有显式隔离的 experimental deployment 才可放宽，不能依赖“未知 key 集合相等”代替语义门。

外层 envelope 是 `{payload, sha256}`；handle 是 `mgram_` 加 64 位小写 SHA-256。payload 本身不包含 `backend` 字段，backend 由 handle 前缀和外部 `validate_mixed_handle()` 决定。mgram grammar payload **不直接包含** `tokenizer_artifact_sha256` 或 permutation commitment；它通过 `profile_sha256` 绑定独立的 frozen `grammar_profile.json`。该 profile payload 包含 `tokenizer_artifact_sha256`、`tokenizer_layout_digest`、`tokenizer_info`、`compile_options` 和 `model_vocab_size`；cloud `_load_profile()` 必须验证 profile 的 `tokenizer_artifact_sha256` 与本进程 mixed runtime 的 `artifact_digest` 精确相等。因此 LWD 的 `mixed_tokenizer_artifact_sha256` 对 mgram 不是 edge 单方面断言，而是从该 frozen profile 读取并由 cloud 自身 deployment digest 复核；profile digest/布局仍由 mgram import 校验。lgram 则在 binding 中直接携带 `permutation_commitment` 和 mixed artifact digest。发布使用同目录临时文件、fsync、硬链接/no-replace 的不可变语义；相同 handle 已存在时必须逐字节一致。

当前 companion 硬上限包括 `MAX_RULES = 512`、`MAX_STATES = 100000`、`MAX_EDGES = 500000`，profile/model vocabulary width 最高 `1 << 24`，observer nodes 最高 `10_000_000`，JSON/plan 最大 `64 MiB`。这些上限在 edge prepare/import 阶段 fail closed。

云侧：

- 校验普通文件、路径、symlink、size、重复 JSON key、digest、profile、layout、compile options 和 capability；
- 加载 `profile_sha256` 指向的 frozen profile，并校验其 `tokenizer_artifact_sha256 == cloud mixed runtime.artifact_digest`、`profile_id`、vocab width、layout 与 compile options；
- 使用 profile 中冻结的 `TokenizerInfo`；
- 通过 `compile_optimized_byte_grammar()` 重建 compiled context；
- compiled context 和 snapshot 使用有界 LRU，matcher 仍为 request-local。

**关键实现纠正**：实际 mixed 实现不是“云侧对 mixed bytes 重新排序并重建 TokenizerInfo”。`translate_tokenizer_info()` 只对 decoded bytes 做 σ，保留 sorted Token IDs 和 trie ranges，并断言 `layout_digest(result) == layout_digest(original)`；云侧从 profile 反序列化 `tokenizer_info`，不独立重排。plan 的 `vocab_size`、`sorted_token_ids`、`trie_subtree_nodes_range`、intervals、rule calls 和 stack observers 也不变，只有 byte predicates 和 observer labels 被翻译。optimized grammar 翻译还会移除非必需 AST 源负载，并把 `rule[0]` 改名为 `r{index}`，但 grammar topology、状态/边规模和 mixed labels 仍可被 cloud 观察。

因此 LWD 必须使用 profile 的 frozen TokenizerInfo 作为权威，不能在 cloud 侧自行重建或排序 mixed TokenizerInfo。

### 3.3 LLGuidance `lgram` 事实

`[工作树事实]`：

- 可信 `llguidance_build.py` 不被部署 runtime 导入；
- 只有 trusted builder 读取 source tokenizer、原始 grammar、native special-token data 和 σ；
- deployment format 是 `llguidance-mixed-prepared-grammar-v1`；
- envelope 包含 `format`、`compiler_abi`、`binding`、`grammar`、`guidance`、`payload_sha256`；
- binding 包含 `profile_id`、`artifact_sha256`、`permutation_commitment`；其中 `binding.artifact_sha256` 是 mixed deployment/tokenizer artifact digest，不是 lgram prepared 文件的 handle digest；
- handle 是 prepared 文件原始字节的 SHA-256；`payload_sha256` 则是 `SHA-256("llguidance-mixed-prepared-grammar-digest-v1\0" || serde_json::to_vec(DeploymentPayload{format, compiler_abi, binding, grammar, guidance}))` 的独立 digest。`DeploymentPayload` 不含 `payload_sha256`，字段按 Rust struct 声明顺序 `format, compiler_abi, binding, grammar, guidance` 做 compact typed serialization；它不是 sort-key 的 `canonical_json`。`scheme3/src/json.rs` 的排序-key `canonical_json` 由 `scheme3/src/artifact.rs` 用于 mixed deployment artifact 的 canonical payload digest，不能套用到本 envelope；
- deployment 文件由 `serde_json::to_vec_pretty()` 写出，handle 绑定该 prepared 文件的原始 pretty bytes；`payload_sha256` 绑定的是 domain separator 加 compact typed serialization，二者的字节域不同；
- compiler ABI 是四段字符串，包含 scheme3、llguidance、derivre 版本和一个语义标签；
- parser 内部 wire 是 `llguidance-conjugated-internal-grammar-v2`；
- `PreparedGrammarWire` 使用 `deny_unknown_fields`，包含 `format`、`limits`、`max_tokens`、`grammar`、`lexer`、`slicer`；
- Python `lgram_runtime` 侧当前校验：普通文件/路径/no-symlink、size、strict JSON duplicate key、prepared key 集合、raw handle digest、format、`compiler_abi` 非空、`payload_sha256` 的 lowercase SHA-256 形状、`grammar` 为 object，以及 binding 的 `profile_id`/mixed artifact digest/permutation commitment；
- Rust 入口 `PreparedMixedGrammar::import_deployment_json()` 先 strict parse，再调用内部 `import_deployment_artifact()`：校验 format、`compiler_abi` 与已安装 `crate::compiler_abi()` 精确相等、完整 binding、payload digest 重算和 internal wire import；当前 Python 侧不重算 payload digest，也不把 ABI 与已安装版本精确绑定；
- `LLScheme3Env` 是 canonical-free，支持 `canonical` 与 `stock-hf` terminal policy；
- runtime 只读取 mixed deployment artifact 和 prepared bytes，不读取 source schema、native tokenizer、permutation、XGrammar profile 或 native `LLTokenizer`；
- matcher 是 request-local；immutable snapshot 是 process/directory-bound；
- `create_matcher(handle)` 拒绝初始 matcher error state；
- lexer、forced collector、direct-tail 状态图和 slicer 一次性烘焙在 `grammar`/`guidance` 中，没有独立的 Python lexer/slicer artifact；
- edge prepare 内部固定使用 `StockHf` 收集映射，而 Rust `into_env()` 默认是 `CanonicalUnion`；mixed runtime 会按 tokenizer 类型选择 `canonical` 或 `stock-hf`。LWD 不应发明第三种 policy，而应使用已验证 deployment 的确定性选择并显式通告：native tiktoken profile 使用 `canonical`，HF tokenizer profile 使用 `stock-hf`；任何 edge/cloud 不一致都 fail closed；
- 因此当前 Python hardening gap 主要是：`compiler_abi` 只检查非空而未与已安装 llguidance 精确绑定，且 `payload_sha256` 只检查形状而未重算；binding 已在 Python/Rust 两侧校验，但 LWD 仍应统一错误码和审计语义；
- `lgram` 没有 XGrammar 的 diagnostic/experimental 模式；
- cloud `decode_capture_bytes` 只返回不透明 mixed bytes，native capture restoration 只属于 trusted edge/test oracle，不进入 cloud 数据路径。

native semantics 必须随 deployment 一起传输，包括：

- `special_ids`；
- forced-state map；
- direct-state map；
- 诊断用的 collector 状态。

`Scheme3GuidanceGrammar` 还必须区分 matcher EOS 与外层 generation stop：matcher error 不能被当作 terminated，generation-only EOS 不能被误判为 matcher 接受；任何歧义都 fail closed。

清空或篡改这些映射、修改 `special_ids`、改变 binding 或 ABI 都会 fail closed。

### 3.4 mixed reasoner 与 profile

`[代码事实 + 工作树事实]` 注册的 mixed reasoner 名称包括：

- `mixed_qwen3`
- `mixed_glm47`
- `mixed_deepseek_v4`
- `mixed_deepseek_v41`
- `mixed_kimi_k2`
- `mixed_kimi_k3`
- `mixed_minimax_m3`

profile 映射为：

| P5 alias | profile_id | mixed reasoner |
|---|---|---|
| `qwen36` | `qwen36-27b` | `mixed_qwen3` |
| `qwen38` | `qwen38-27b-current` | `mixed_qwen3` |
| `glm52` | `glm52` | `mixed_glm47` |
| `glm53` | `glm53` | `mixed_glm47` |
| `deepseek-v4-flash` | `deepseek-v4-flash` | `mixed_deepseek_v4` |
| `deepseek41` | `deepseek-v41-flash` | `mixed_deepseek_v41` |
| `kimi26` | `kimi-k26` | `mixed_kimi_k2` |
| `kimi3` | `kimi-k3` | `mixed_kimi_k3` |
| `minimax3` | `minimax-m3` | `mixed_minimax_m3` |

当前代码级校验已经接受空 reasoner 和全部七个已注册 mixed reasoner；`sampling_params.py` 与 XGrammar/Guidance 两个 backend 都按注册名称放行。`S3B_REPORT.md` 中“主要允许空 reasoner 或 `mixed_qwen3`”是 S3b 历史证据范围，不是当前代码白名单。P2/P3 后续扩展仍有 `PASS_WITH_DECLARED_LIMITATIONS`，HTTP 证据主要集中于 Qwen3.8/`mixed_qwen3`。因此 LWD 仍必须使用独立 profile/reasoner allowlist：代码可接受不等于证据已覆盖，更不等于 LWD cloud 在没有 Prompt Token IDs 时可以运行全部 reasoner。

### 3.5 process isolation

`[工作树事实]` `MIXED_GRAMMAR_PROCESS_ISOLATION=1` 时：

- parent 只把 opaque handle 和已验证 mixed deployment directory 交给 worker；
- worker 内重建 tokenizer/compiler/matcher；
- native tokenizer、schema、permutation 和 native matcher 不跨进程边界；
- 默认 startup `30s`、call `5s`、process cap `16`、address space `8 GiB`、CPU `120s`、max call tokens `4096`、max work tokens `8192`；
- parent-death watchdog、fencing envelope 和资源限制保护生命周期；
- worker fatal/timeout 只影响当前 generation。
- `process_isolation_enabled()` 的库级默认值是 `MIXED_GRAMMAR_PROCESS_ISOLATION=0`；仓库 tests（包括 `test_service.py`）会显式设为 `1`。本轮没有定位到一个可引用的生产 launcher 默认值，因此不能声称“集中式 service launcher 默认开启隔离”；
- LWD deployment 必须显式设置并在 capability 中通告 direct/isolated 模式，不能依赖隐式环境默认值；即使选择 isolated，也不代表其生产性能已经证明。

direct 模式与 engine 共享失败域并保留进程内 cache；isolated 模式隔离 native grammar 崩溃和资源消耗，但有进程上限、启动延迟和 IPC 成本。LWD 必须分别描述和验证两种模式，不能把“选择 isolated”直接写成生产结论。

LWD 中需要 readiness 的进程是 cloud engine core 以及可选 grammar worker；普通 TP model worker 只接收 bitmask，不应被要求导入 grammar registry。不要把“每个 TP worker 都必须构造 compiler”误写成需求。

### 3.6 集中式能力集

handle 请求当前硬拒绝：

- `ignore_eos`；
- `min_tokens != 0`；
- `stop`；
- `stop_token_ids`；
- `allowed_token_ids`；
- `bad_words`；
- `logit_bias`；
- `extra_args`；
- logprobs/prompt-logprobs 及 logprob Token-ID 选项；
- `thinking_token_budget`；
- `disable_any_whitespace`；
- `disable_additional_properties`；
- `whitespace_pattern`。

标准 temperature/top-p/top-k/min-p、seed、penalties、reasoning 和 speculative 路径不是 blanket reject。beam search 事实上不兼容，因为其 grammar compile 路径不传 `stop_token_ids`。

### 3.7 集中式证据和成熟度

`[仓库报告]`：

- `docs/eight_features` 的 S0–S6、P2、P3 有范围化结果；其中 P2/P3 状态为 `PASS_WITH_DECLARED_LIMITATIONS`，不能外推为无条件通过；
- P4 六模型多模态和 P5 `9 × 2 × 9 = 162` 统一矩阵仍 in progress；
- P3 包含 Qwen3.8 native/mixed Guidance 的 K=0、ngram、draft HTTP 范围化证据，但不等于真实 MTP 或统一九模型验收；
- S5 验证 ngram 和 synthetic `draft_model`，不是真实 MTP head；
- LLGuidance prepared-wire stage4 报告为 `NOT_PASSED`，`production_rollout_approval=false`；
- LLGuidance handoff 报告的最新全量 mixed-tokenizer pytest 未通过（报告数字为 274 passed、7 failed、64 errors、1 skipped，错误包含缺失环境变量和 mock 失败）；
- XGrammar 仓库没有直接覆盖三个 Scheme-3 Python API 的测试；实现级覆盖主要来自 mixed-tokenizer companion tests、verification scripts 和仓库内私有证据；
- experimental 放行范围不代表字节置换一致性已经证明；仓库报告记录了 65 个未证明主例中 60 例一致、5 个 character-budget mask 反例；
- vLLM 仓库自身对 mixed handle/backend 的测试覆盖很少，mixed-tokenizer 仓库有大量伴随测试，但本次没有执行。

这些事实只支持“集中式工作树实现链路存在”，不支持“已形成可复现发布版本”或“已具备生产 rollout 证据”。

---

## 4. 方案二 artifact 设计：可信边侧编译，混淆后发布

### 4.1 共同原则

`[方案设计]`

1. 原始约束只在可信 frontend/API 进程和 request-local trusted sidecar 中存在。
2. 边侧 builder 读取原始 tokenizer、原始 grammar、σ 和 mixed deployment；cloud 不读取这些可信材料。
3. builder 产出不可变 artifact；handle 是内容寻址标识，不是权限凭证。
4. artifact bytes 通过内容寻址 store 或独立 artifact transfer channel 传输，不进入 `LwdRequestNotify`、UP 或 DOWN。
5. cloud 先验证 artifact，再建立 request-local matcher；验证失败、编译失败和 matcher error 都 fail closed。
6. 原始约束可以在边侧输出交付前做最终验证，但该验证不参与 cloud picker readiness。

### 4.2 边侧可信 builder 的职责

可信 frontend/API 进程负责：

- 接收原始 `response_format`、tools、thinking 或其他约束；
- 规范化 frontend options；
- 选择 `xgrammar`、`guidance` 或可信 `auto`；
- 读取原始 tokenizer/config、σ 表和 mixed deployment；
- 执行 source validation、native compile、semantic gate、σ translation 和 immutable publication；
- 将原始约束放入 request-local trusted sidecar；
- 生成只含 handle/backend 的 `LwdMixedConstraint`；
- 把 `SamplingParams.structured_outputs` 设为 `None`，避免 edge engine 走 native `grammar_init`；
- 在输出阶段用原始 tokenizer/parser 和原始约束做最终验证。

建议的内部 sidecar 状态：

```text
LwdTrustedConstraintState
  request_id
  original_constraint
  original_frontend_options
  profile_id
  handle
  backend
  artifact_path_or_store_key
  handle_digest
  transport_sha256?       # 独立 transfer channel 时校验实际传输 bytes
  build_status
  final_validation_status
```

该 sidecar 不进入 engine-core wire，不进入 cloud，也不写入普通日志。

### 4.3 backend 选择与 cloud routing

#### 边侧选择

- 显式 `xgrammar`：只构建 `mgram`；
- 显式 `guidance`：只构建 `lgram`；
- `auto`：先尝试 XGrammar，只有 typed `XGrammarCapabilityError` 的已审查原因才回退到 Guidance；
- source/profile/permutation/resource/internal error、通用 `ValueError`/`RuntimeError`、artifact binding error 都不允许 fallback；
- fallback 只发生在 artifact 构建期，产物一旦发布就不再改变 backend。

已审查的 XGrammar capability fallback 原因包括 capture metadata、capture/temperature 和 reviewed semantic-gate incompatibility。具体原因集合必须由当前 builder 的 typed error 决定，不能在 LWD 中手写更宽的 fallback。

`auto` 构建前必须先读取候选 cloud pool/DP 的 backend capability。若 XGrammar typed fallback 到 Guidance，必须重新筛选兼容 pool；不能先绑定一个 XGrammar DP 再在构建期切换 backend。若 fallback 后没有兼容 pool，request 在 edge 侧失败，不发布或发送无法路由的 artifact。只有 edge 同时安装两个 patched builder 且存在两类兼容 pool 时才允许启用 `auto`；否则应使用显式 backend。

#### cloud 选择

每个 cloud DP 在 link capability 中显式声明一个 backend：

```text
backend = "xgrammar" | "guidance"
```

不建议一个 cloud engine 同时声明两个 backend。原因是集中式 `StructuredOutputManager` 会在首个成功初始化后锁定 backend；同一 engine 接收两种 artifact 会产生 readiness 与 manager lock 的竞态。需要双后端时，使用独立 engine/pool 或独立 DP 进程。

edge 必须在发送 request 前完成：

```text
artifact.backend == selected_cloud_dp.backend
profile_id == selected_cloud_dp.profile_id
mixed_tokenizer_artifact_sha256 == selected_cloud_dp.mixed_tokenizer_artifact_sha256
backend_abi == selected_cloud_dp.backend_abi
rank_domain == "raw-logit-v1"       # handle 请求必须满足；unsupported 不可路由
artifact_store_id/epoch compatible
```

其中 mgram 的 artifact-side `mixed_tokenizer_artifact_sha256` 来自 `profile_sha256` 绑定的 frozen profile；lgram 来自 `binding.artifact_sha256`。两者都必须由 cloud 再与本 DP 的 mixed runtime/deployment digest 精确比对，不能只信 edge offer。

不满足时请求不进入该 DP；不能把 `mgram` 交给 Guidance backend，也不能把 `lgram` 交给 XGrammar backend。

### 4.4 `mgram` 构建和导入合同

#### 边侧构建

`[代码事实 + 方案设计]`

1. `normalize_frontend_options()`；
2. source nesting/schema 校验；
3. 读取 mixed tokenizer artifact、profile 和 trusted mapping；
4. 用原始 tokenizer 建立 native `TokenizerInfo`；
5. 对 decoded bytes 做 σ 翻译，并逐 Token ID 校验 `σ(native_bytes) == mixed_bytes`；
6. 用原始 `TokenizerInfo` 构造 native `GrammarCompiler(max_threads=1, cache_enabled=False)`；
7. 用原始 source 构造 native `xgr.Grammar`；
8. `prepare_byte_grammar()` 得到 optimized grammar 和 plan；
9. 执行 semantic gate；
10. `auto` 模式若当前 builder 提供 capability precheck，则用原始 grammar/plan 预检；否则只能在实际 build 失败时依赖 typed `XGrammarCapabilityError` 回退，不能扩大异常集合；
11. 翻译 optimized grammar；
12. 翻译 compilation plan；
13. 组装 payload、canonical digest 和 `{payload, sha256}` envelope；
14. 以 `mgram_<64hex>.json` 原子、不可变发布。

#### 云侧导入

1. 校验 handle 形态、路径、普通文件、无 symlink、size 上限、重复 key 和 NaN/Infinity；
2. 校验 envelope digest 等于 handle 中的 SHA-256；
3. 校验 grammar payload 的 `profile_id`、`profile_sha256`、`tokenizer_layout_digest`、`compile_options_digest`；
4. 加载 `profile_sha256` 指向的 frozen profile，校验其 `tokenizer_artifact_sha256 == cloud mixed runtime.artifact_digest`、profile ID、model vocab width、layout 和 compile options；
5. 校验 capability manifest 与服务配置；production importer 默认拒绝 optional `experimental_unproven`/`semantic_risks`，并严格校验 optional `frontend_options`；
6. 校验 grammar/plan 结构和 stack/rule-call sidecar；
7. 从该已验证 profile 反序列化 frozen `TokenizerInfo`；
8. `Grammar.deserialize_json()` 后调用 `compile_optimized_byte_grammar()`；
9. 编译失败时丢弃 snapshot，不驻留坏 context；
10. 每请求创建 `xgr.GrammarMatcher`，传入精确 stop token 集合，并按当前 adapter 合同处理 validation/rollback 状态；不得把 deprecated 的 `max_rollback_tokens` 当作可依赖硬上限。

LWD 不得在 cloud 侧重新排序 mixed bytes、重建 trie 或从 native tokenizer 推导 TokenizerInfo。

### 4.5 `lgram` 构建和导入合同

#### 边侧构建

`[代码事实 + 方案设计]`

1. 规范化 frontend options；
2. 读取 mixed artifact、reference tokenizer 和 trusted permutation；
3. 用 native LLGuidance 序列化原始 grammar；
4. 对 JSON Schema 使用 strict additional-properties 规则；拒绝当前不支持的 whitespace/ordering 选项；
5. 绑定 native tokenizer 与 σ；
6. 设置 direct-tail limits；
7. 调用 `prepare_scheme3_grammar()` 或 tiktoken 变体；
8. 在原始字节域完成 grammar lowering、special direct-ID 处理和 slicer 构造；
9. 在共轭前加入 slicer extra lexemes；
10. 一次性共轭 lexer DAG、skip class 和 int-range 语法字节；
11. 收集 forced suffix fixed point 和 direct mask map；
12. 做回放一致性检查；
13. 导出 deployment envelope；
14. 以 prepared 原始字节的 SHA-256 发布 `lgram_<64hex>.json`，不重序列化、不包额外 envelope。

#### 云侧导入

1. Python preflight 校验 handle、路径、普通文件、size、重复 key、format、`compiler_abi` 非空、`payload_sha256` 形状和 binding；这不等于完整 import；
2. 用 mixed deployment 建立 canonical-free `LLScheme3Env`，并明确选择与 deployment 一致的 terminal policy；
3. 调用 `env.create_matcher(raw_prepared_bytes)`；Python binding 的 `matcher_from_env()` 先进入 Rust `PreparedMixedGrammar::import_deployment_json()`，后者 strict parse 后调用 `import_deployment_artifact()`，精确校验 format、已安装 compiler ABI、完整 binding、payload digest 和 internal wire，再由 `env.create_deployed_matcher()` 创建 canary/request matcher；
4. 同一 Rust 路径安装 `special_ids` OOB、forced/direct native semantics，重建 mixed-trie slicer/parser 并创建 request-local matcher；
5. 初始 matcher error 直接拒绝；
6. `compute_mask()`、`consume_token()`、`validate_tokens()`、`rollback()`、`reset()` 均使用该 request-local matcher。

### 4.6 artifact store

`[方案设计]`

首选内容寻址 store：

```text
store key = handle
bytes     = immutable artifact
metadata  = profile/ABI/format/size/publication record
```

要求：

- 认证发布和读取；
- ACL 限制 edge publisher 与 cloud reader；
- immutable file / no-replace；
- 防回滚 version/epoch；
- release/profile allowlist；
- 审计日志只记录 handle、`handle_digest`、profile、ABI、错误码和延迟；
- cloud 读取后仍必须做完整 digest/binding/ABI 校验；
- store miss 不触发原始约束 fallback。

`[工作树事实]` 集中式 `distribution_auth.py` 已实现 Ed25519 release manifest、trust store 和 anti-rollback state，格式常量仍使用 `scheme3-stage4-*` 命名。它覆盖发布包认证，不自动覆盖运行期每个 handle 的来源认证；LWD 仍需为 artifact store 的运行时 publication/ACL 设计独立策略。

### 4.7 artifact 隐私边界

#### 不应作为直接字段上云

- 完整原始 schema、regex、choice、EBNF、Lark、structural-tag 源文档；
- 原始 tokenizer vocabulary bytes；
- σ/σ⁻¹；
- 原始 prompt、原始媒体和明文 stop；
- trusted builder 的 diagnostic dump；
- native canonical environment；
- 原始 optimized grammar/plan dump。

#### 仍可能上云或被推导

- mixed grammar topology、rule/state/edge 数量；
- mixed byte labels、profile/ABI、serializer/version；
- mgram 的 grammar/plan 结构；
- lgram 的 grammar/symbol/lexeme 名称、capture 名称、grammar warnings；
- lgram native semantics 的 token ID、forced/direct 映射规模；
- embeddings、M-RoPE、block hash、prefix hit、路由数据；
- cloud 自己采样的输出 Token ID；
- rank、accepted count 和 finish reason。

因此只能声称“完整原始约束源文档不作为 wire 字段直接上传、σ 提高逆向成本”，不能声称没有任何源名称/片段上云、完全语义匿名或密码学机密性。

---

## 5. LWD 在线流程设计

### 5.1 推荐时序

```text
API/frontend
  1. 接收原 Prompt、媒体和原约束
  2. 原始 tokenizer/renderer/media processor
  3. builder 生成并发布 mgram/lgram
  4. 保存 trusted sidecar，生成 handle-only LwdMixedConstraint
  5. edge engine add_request（edge SamplingParams.structured_outputs=None）
  6. edge offer artifact，等待 cloud `ARTIFACT_READY`（完整 runtime import/compile）
  7. picker 只选择 artifact-ready 请求
  8. edge 发送 handle-only LwdRequestNotify
  9. cloud 校验 capability/handle/profile/terminal
 10. cloud 构造 handle-only SamplingParams
 11. verify -> generation-config update -> exact stop union
 12. cloud Request(prompt_token_ids=None, reasoning state)
 13. explicit grammar_init
 14. mixed matcher compile/import，等待 grammar ready
 15. Transformer prefill/decode，bitmask，采样
 16. raw-rank 编码，DOWN hidden + metadata
 17. edge compute_logits，raw-rank replay
 18. edge 原 detokenizer/parser；Phase 1 handle 不应用用户 stop
 19. edge 原约束最终验证
 20. 文本输出
```

### 5.2 边侧 API 与 edge engine 的边界

推荐把以下信息作为新的显式 engine-core 字段或 request sidecar，而不是塞入 native `SamplingParams.structured_outputs`：

```text
LwdRequestSidecar
  mixed_constraint?       # handle + backend
  reasoning_ended
  reasoning_parser_kwargs # allowlisted
```

理由：

- edge 不需要、也不应该为 Scheme 2 再编译原始 native grammar；
- `SamplingParams.structured_outputs=None` 可以自然绕过 edge native `grammar_init`；
- 原始约束留在 API/frontend trusted sidecar；
- engine-core 只需要 handle/backend、artifact readiness 和 reasoning state；
- 当前 `_lwd_notify_request()` 从 `request.structured_output_request` 读取 `reasoning_ended`/`reasoning_parser_kwargs`；Scheme 2 绕过 native grammar 后该对象可能不存在，因此必须改为读取独立 LWD sidecar，不能让 reasoning state 随 native structured request 一起丢失；
- cloud 仍可在自己的 `SamplingParams` 中构造 handle-only `StructuredOutputsParams`。
- API output processor 不得仅从 `SamplingParams.structured_outputs is None` 推断“请求无约束”；它必须按 request ID 查询 trusted sidecar，并继续执行原始 parser/最终约束验证。

如果 API 和 engine-core 分进程，handle/backend 可以进入 `EngineCoreRequest`；原始约束、σ 和 native tokenizer 不得进入该消息。trusted sidecar 应以 `(request_id, prefix_nonce)` 或等价 generation identity 索引，并在 finish/abort/error 时清理，不能无限驻留、跨 generation 或跨请求复用。

### 5.3 edge artifact 生命周期

建议状态：

```text
BUILDING
  -> PUBLISHED
  -> OFFERED
  -> READY
  -> REJECTED / TIMED_OUT / STALE
```

- `BUILDING`：builder 尚未发布，request 不可进入 picker；
- `PUBLISHED`：artifact 已不可变发布；
- `OFFERED`：已向一个或多个兼容 cloud DP 发送 offer；
- `READY`：至少一个目标 DP 在当前 boot/store ID/epoch 完成完整 backend runtime import/compile，并发布 `ARTIFACT_READY`；Python preflight 不计入该状态；
- `REJECTED`：所有候选 DP 拒绝，request 失败；
- `TIMED_OUT`：offer/fetch/readiness deadline 到期或重试次数耗尽，request 以稳定 timeout/retry-exhausted 错误失败；
- `STALE`：cloud boot、store ID/epoch、profile 或 ABI 变化，需要重新 offer。

同一 `offer_id` 的重复 offer 必须逐字段幂等；re-offer 必须换新 `offer_id` 并递增 `offer_attempt`。同一 handle 的 artifact/profile/ABI metadata 不一致是硬错误，不允许覆盖。

picker 对 mixed request 的第一判断必须是 sidecar artifact state，而不是 native `RequestStatus`；只有 legacy native structured request 才继续使用现有 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 逻辑。

### 5.4 artifact offer/ready/reject 协议

建议新增 typed messages：

```text
LwdArtifactOfferNotify
  handle
  backend
  handle_digest
  transport_sha256?       # 独立 transfer channel 时校验实际传输 bytes
  profile_id
  mixed_tokenizer_artifact_sha256
  artifact_format
  backend_abi
  size_bytes
  artifact_store_id
  artifact_store_epoch
  offer_id                # 每次新 offer/re-offer 唯一
  offer_attempt           # 同一 handle+目标 DP 的单调递增序号，从 1 开始

LwdArtifactReadyNotify
  offer_id
  offer_attempt           # 必须回显 offer
  handle
  backend
  cloud_id
  dp_idx
  boot_id
  profile_id
  mixed_tokenizer_artifact_sha256
  handle_digest
  transport_sha256?
  backend_abi
  readiness
  artifact_store_id
  artifact_store_epoch

LwdArtifactRejectNotify
  offer_id
  offer_attempt           # 必须回显 offer
  handle
  backend
  cloud_id
  dp_idx
  boot_id
  error_code
  retryable
  sanitized_detail

LwdArtifactFetchRequest
  offer_id
  offer_attempt           # 必须回显被补推的 offer
  fetch_attempt           # 同一 offer 内单调递增，从 1 开始
  handle
  backend
  artifact_store_id
  artifact_store_epoch
  reason

LwdRequestErrorNotify
  request_id
  prefix_nonce?          # pre-ADD 错误可能尚无 nonce；ADD 后错误必须提供
  handle?                # 非约束请求错误可为空
  stage
  error_code
  retryable
  sanitized_detail
  terminal
```

每次 re-offer 必须使用新的 `offer_id` 并递增 `offer_attempt`；ready/reject 必须原样回显二者。同一 `offer_id` 的重复消息只有 metadata 完全一致时才幂等接受；不同 `offer_id` 表示新的尝试。edge 收到已 superseded 的 `(offer_id, offer_attempt)` ready/reject 响应或 fetch request 时必须丢弃，不能计入当前 readiness 或 retry。`fetch_attempt` 只在同一 offer 内计数，不能替代 `offer_attempt`。

控制消息只携带 metadata。artifact bytes 通过 store 或独立 transfer channel 传输，不进入 UP/DOWN。方向为：offer 由 edge→cloud；ready/reject/fetch/request-error 由 cloud→edge。共享 store 场景下 cloud 可直接按 handle 拉取，`fetch` 只在需要 edge 补推或 store miss 时使用。LWD wire 统一使用 `handle_digest` 表示 handle 的 64-hex 部分：mgram 绑定 canonical payload digest，lgram 绑定 prepared 文件原始字节 digest；若 bytes 经独立 transfer channel 传输，另用 `transport_sha256` 校验实际文件 bytes。`mixed_tokenizer_artifact_sha256` 对 mgram 来自 `profile_sha256` 绑定的 frozen profile，对 lgram 来自源 binding 的 `artifact_sha256`；二者都表示 mixed deployment/tokenizer artifact digest，不得与 `handle_digest` 混用。

`LwdRequestErrorNotify` 用于 request 尚未进入 cloud scheduler 的 validation/import 失败，也用于 ADD 之后的 grammar wait/compile/matcher/bitmask 错误。当前 `LwdC2eNotify` 只有 `finish_reasons`，没有 `error_code/stage/retryable/sanitized_detail`，因此不能声称现有 C2E finish-error 能保留稳定错误码。ADD 后错误必须先发送 v6 `LwdRequestErrorNotify`，再发送现有 C2E `FinishReason.ERROR` 完成数据面/调度清理；两者以 `(request_id, prefix_nonce)` 关联。`terminal=true` 的 error notify 本身即终止输出，edge 只等待有界的 C2E/DOWN 清理窗口并按 nonce 丢弃迟到数据，不能无限等待。若 edge 只收到 C2E ERROR 而没有对应 error notify，必须映射为通用 `REQUEST_ERROR_UNSPECIFIED` 并 fail closed，不能猜测具体原因。`retryable=true` 只允许尚未开始 grammar 的同一 handle/backend/profile/ABI 幂等 fetch、re-offer 或同 backend DP 重试，不授权 backend fallback；ADD 后 grammar/bitmask/matcher 错误必须为 `retryable=false`。

`readiness` 至少区分：

- `PREFLIGHT_OK`：`validate_mixed_handle()` 已完成 Python-side 文件/handle/binding/backend preflight；该状态只保留在 cloud 内部 registry，**不可路由，也不通过 `LwdArtifactReadyNotify` 发布**；
- `ARTIFACT_READY`：backend runtime 已完成完整 import/compile。mgram 必须成功取得 `compile_optimized_byte_grammar()` compiled context；lgram 必须成功执行 `env.create_matcher(raw_prepared_bytes)`，其固定调用链为 `matcher_from_env()` → `PreparedMixedGrammar::import_deployment_json()` → `import_deployment_artifact()` → `create_deployed_matcher()`，从而完成精确 ABI、binding、payload digest、internal-wire 校验和 matcher 创建。该 canary matcher 必须立即释放，process wrapper 有 `close()` 时显式关闭；该状态才允许 edge 路由；
- `MATCHER_WARM`：在 `ARTIFACT_READY` 之后可选的 compiled context/prepared matcher 持久预热，仅是性能提示。

edge 只能凭 `ARTIFACT_READY` 路由；`PREFLIGHT_OK` 不能代替完整 runtime 校验，`MATCHER_WARM` 也不是正确性前提。`ARTIFACT_READY` 表示同一 immutable bytes/profile/ABI 已成功 import/compile，不保证 compiled context 仍在 LRU；被驱逐后 `grammar_init` 可重新 import/compile。process isolation 下可以为 readiness 使用一次性 worker 完成 import/compile canary 后关闭，不必为每个 artifact 保留常驻 worker，从而避免消耗 16 进程上限。request 的 `SamplingParams.verify()` 仍会执行 Python preflight；`grammar_init`/matcher creation 是最终 fail-closed 点，即使 registry 已有 `ARTIFACT_READY` 也必须处理 runtime error。

### 5.5 handle-only `LwdRequestNotify`

`[方案设计]` 保留字段名 `structured_outputs`，但 v6 中其内容改为严格 canonical JSON：

```json
{"backend":"xgrammar","handle":"mgram_<64hex>","v":1}
```

或：

```json
{"backend":"guidance","handle":"lgram_<64hex>","v":1}
```

要求：

- `v=1` 是 mixed-constraint schema version，不是 `LWD_MESSAGE_VERSION`；后者在 v6 wire 中为 6；
- `v` 必须是整数 `1`，拒绝 bool、float 和字符串形式；canonical JSON 的 key 顺序固定为 `backend`、`handle`、`v`，与上面的示例一致；
- 空字符串表示无 mixed constraint；任何非空值必须满足下面的三字段 schema；
- 只能有 `v`、`backend`、`handle` 三个 key；
- 不允许 v5 envelope shape（`fields` + `backend`）、`params_cls`、私有 `_backend`/`_backend_was_auto`、JSON Schema、regex、choice、EBNF 或任何原始约束字段；v6 的 `backend` 只允许作为三个顶层 key 之一的 scalar enum；
- 使用 canonical JSON，拒绝重复 key、未知 key、NaN/Infinity；
- `backend` 必须与 handle 前缀、外部 `validate_mixed_handle()` 返回值和 cloud capability 一致；handle 必须是相应前缀加恰好 64 个 lowercase hex；
- mixed handle request 的 `ignore_eos` 必须为 false、`min_tokens` 必须为 0、`stop_token_ids` 必须为空，edge 必须在 notify 前拒绝用户 text/numeric stop；`eos_token_id` 必须非空并由 cloud 再 cross-check；
- v5 的 `lwd_encode_structured_outputs()`/`lwd_decode_structured_outputs()` 不得继续作为 v6 的通用 serializer；当前 v5 decoder 的错误文本会回显 malformed payload，v6 strict decoder 不得回显原始 payload；
- `reasoning_parser_kwargs` 继续使用独立严格 codec，只允许 allowlisted key/type/size，不能沿用无限制 `json.loads()`；
- 建议内部使用 frozen `LwdMixedConstraint` msgspec struct，wire 仍用字符串字段以减少字段形状变化。

`LWD_MESSAGE_VERSION` 从 5 升到 6。旧 edge/cloud 混部必须在握手阶段失败，不能静默丢字段。

### 5.6 cloud 端验证和 sampling 构造

cloud 收到 request 后必须按以下顺序执行：

1. 解码严格 handle envelope；
2. 检查 handle 形态和 `backend`；
3. 用 artifact store/readiness registry 和 handle 前缀确认 artifact backend 与 wire/capability 一致；此步只做 metadata preflight，不提前 import runtime；
4. 确认当前 cloud boot、profile、`mixed_tokenizer_artifact_sha256`、ABI、`rank_domain=raw-logit-v1`、store ID/epoch 仍有效，且该 handle 在本 DP 的 registry 中是 `ARTIFACT_READY` 而不是仅 `PREFLIGHT_OK`；mgram 的 mixed artifact digest 必须来自已验证 frozen profile，lgram 必须来自 binding，二者都要与本 DP mixed runtime/deployment digest 相等；
5. 构造只含 `serialized_grammar_handle` 的 `StructuredOutputsParams`；
6. 构造 `SamplingParams` 的允许字段；
7. 在 generation-config 更新前调用显式 `SamplingParams.verify(...)`；集中式 verify 内部的 `validate_mixed_handle()` 是 Python-side backend/artifact preflight 的权威实现并负责设置 `_backend`，但它明确不调用 compiler，不能替代 mgram compiled-context 或 lgram Rust import；不要把该调用写成完整 artifact validation；
8. 让 mixed tokenizer 与 `model_config.try_get_generation_config()` 成为 terminal authority；
9. 调用 `update_from_generation_config(...)` 填充有效 stop union；
10. 用集中式 `validate_mixed_engine_terminal_ids()`/backend contract 校验 artifact generation EOS、tokenizer EOS 和 engine EOS；当前合同要求 artifact generation EOS 是 engine generation EOS 的子集、tokenizer EOS 恰好一个且位于有效 engine 集合中；
11. cross-check edge wire 中的 `eos_token_id`；mixed constrained request 必须提供非空值且与 cloud mixed tokenizer authority 一致，不一致立即失败；
12. 构造 `Request(prompt_token_ids=None, reasoning_ended=..., reasoning_parser_kwargs=...)`；
13. 显式调用 `structured_output_manager.grammar_init(request)`；backend runtime 在此创建/导入 matcher，是最终 fail-closed 点；
14. 等待 grammar ready；即使 registry 已有 `ARTIFACT_READY`，compile/import 失败、timeout 或 matcher error 仍必须转成 request error；process-isolation worker 可在自己的信任边界内再次完整 import。

不能使用：

- `{}` 作为 generation config；
- 单个 edge EOS 代替 mixed terminal union；
- 先 update 再 verify；
- 非空用户 `stop_token_ids` 的静默清洗；
- `ignore_eos`/`min_tokens` 的静默归零；
- native grammar、原始约束或无约束采样 fallback。

### 5.7 grammar 生命周期

- compiled grammar/prepared bytes 是进程级不可变共享；
- matcher 是 request-local；
- `fill_bitmask`、`accept_tokens`、`validate_tokens`、`rollback`、`reset` 不得跨请求共享状态；
- mixed V1 使用纯 PyTorch bitmask application；
- mixed V2 可使用 Triton，但必须验证 `batch_shard.py` 重建 `GrammarOutput` 时没有丢失 `use_xgrammar_apply` 等字段；当前 V2 worker 不消费该字段，所以现时可能无害，但任何 V2 bitmask 路径改动都会把它变成真实回归风险；
- model worker 不需要 native grammar library；
- grammar runtime 位于 cloud engine core，或位于 process-isolation worker；
- 请求结束时关闭/取消 process grammar；isolated grammar object 必须实现并使用 `poll_ready()`/`close()`，迟到的 worker 结果必须被 fencing/close 回收；
- grammar error、missing forced/direct map、bitmask shape/width 错误都必须当错误处理，不能当作 allow-all；
- grammar/bitmask/matcher 错误后的 partial-output 策略：non-streaming 不交付 partial text；streaming 发送 terminal error 并把已累计输出标记为 invalid，客户端不得把此前 chunks 当作成功结果；不得再发送正常 finish；
- 状态必须区分：`EOS_ACCEPTED`（已接受 token 与 backend EOS 集合相交，Guidance wrapper 才把 `terminated=True`）、`MATCHER_STOPPED_BEFORE_EOS`（matcher stopped 但尚未接受 EOS）、`MATCHER_ERROR` 和 scheduler `REQUEST_FINISHED`；不能把 `is_terminated()` 或 `is_stopped()` 单独当作 request finish；
- 当前集中式 manager 对 `is_terminated()` row 填 full mask，并不会仅因 grammar terminated 自动结束 request；`MATCHER_STOPPED_BEFORE_EOS` 仍须按 backend 合同 `fill_bitmask`/采样。若 EOS_ACCEPTED row 仍活跃且没有已证明的 scheduler finish 合同，必须以 `TERMINAL_STATE_MISMATCH` fail closed，不能自行 bypass sampling；
- 在交给 sampler 前逐 constrained row 检查 bitmask：只把 `[0, model_vocab_size)` 内的 bit 计入 legal-token 判断，padding bits 不能制造“存在 legal token”的假阳性；对 `apply_bitmask=true`、`not is_terminated()` 且确实进入 sampler 的 row，若没有任何 legal bit，立即以 `NO_LEGAL_TOKEN` 终止该 request；不得依赖全 `-inf` logits 在 sampler 中的未定义行为；speculative batch 必须逐 row 检查；
- Phase 1 即使 bitmask 只有一个 legal bit 也继续走现有 sampler；当前 `Scheme3GuidanceGrammar` 没有“取得 forced/direct token、推进 matcher、维护 accepted count”的 Python/API 合同，不能声称 forced row 可绕过 sampler；
- `[待实现]` 若未来增加 forced/direct sampler bypass，必须新增 `forced_token(row)`、matcher consume/rollback、scheduler accepted-count、raw-rank DOWN 和 edge replay 的完整合同及测试；在此之前禁止启用；
- 原始 raw-rank logits 仍独立保留，bitmask precheck 不得修改它们。

### 5.8 DOWN、rank 和 edge replay

cloud 采样得到 Token ID 后：

1. 从 raw logits 计算 rank；
2. grammar mask 只影响 sampling logits，不影响 raw-rank logits；
3. 将最终 hidden rows、rank、accepted count、finish reason 等放入 DOWN/control metadata；
4. edge 用同一 hidden、同一 `lm_head`、同一 dtype/reduction 计算 raw logits；
5. 按 descending raw logit、ascending Token ID 的稳定规则回放；
6. 按 accepted count 切片；
7. 用原始 tokenizer/detokenizer/parser 输出；unconstrained request 可应用当前 edge stop，Phase 1 handle 不应用用户 stop；
8. 对原始约束做最终验证；失败时 non-streaming 不交付，streaming 发 terminal error 并标记累计输出 invalid。

cloud 可以知道它自己采样的输出 Token ID；Scheme 2 不隐藏生成内容。生产仍不把 Token ID 作为 DOWN 主合同。

### 5.9 reasoning 和 stop

- 保留当前 edge-computed `reasoning_ended`；
- 保留 allowlisted `reasoning_parser_kwargs`；
- cloud 不重新编码 Prompt，不从明文重建 reasoning boundary；
- mixed parser engine 需要可信 token 序列，而 LWD cloud 没有 Prompt Token IDs；因此只允许空 reasoner 或已证明仅依赖 edge state 的 mixed reasoner 路径；
- 初始 LWD 设计应优先使用空 cloud reasoner 加 edge `reasoning_ended`/allowlisted kwargs；只有完成专门测试后才按 profile 开放 mixed reasoner；
- 当前代码级接受空 reasoner 与七个已注册 mixed reasoner，但 structured evidence 和 LWD 无 Prompt Token IDs 的约束仍更窄；必须使用 profile/reasoner allowlist，不能把“代码可接受”写成“七个 reasoner 均已验证”；
- Phase 1 对 mixed handle 请求统一拒绝用户文本 `stop` 和 numeric `stop_token_ids`，与集中式能力集一致；unconstrained request 继续保留当前 edge-only text stop；
- 未来若要支持“handle + edge-only stop”，必须作为独立 LWD 扩展设计并验证：edge 在 replay 后命中 stop 时立即向 cloud 发送 abort/finish，cloud 清理 matcher/KV 并停止该 generation，edge 丢弃该 nonce 的迟到 C2E/DOWN，默认不交付 partial constrained output，最终交付文本仍做原约束验证；这些语义在完成前不得启用；
- handle 请求的 cloud stop 集合只由 mixed terminal contract 决定；
- 若未来要支持“约束 handle + cloud carrier stop”，必须另做语义和测试设计，不能在本文中默认成立。

---

## 6. 协议、版本和能力协商

### 6.1 版本

`[方案设计]`

- `LWD_MESSAGE_VERSION`: 5 → 6；
- `LWD_LINK_PROTOCOL_VERSION`: 1 → 2；
- artifact offer/ready/reject/fetch 和 request-error 消息使用同一 mixed protocol version；首版 `mixed_protocol_version=1` 对应 `LwdMixedConstraint.v=1`；
- `LwdEdgeToCloudMessage` 增加 artifact offer；`LwdCloudToEdgeMessage` 增加 ready/reject/fetch/request-error，并同步更新两个 msgspec decoder union；
- v6 `LwdC2eNotify` 可增加与 `req_ids`/`prefix_nonces` 对齐的可选 `replay_digests`；启用后缺失、长度或 digest 形状错误均 fail closed；
- 旧版本在 handshake 阶段 fail closed；
- 不允许通过默认值让新 edge 静默发送旧字段。

### 6.2 link capability

建议按方向拆分 capability，而不是把同一组 cloud 字段同时塞进 hello/accept：

```text
LwdLinkHello（edge -> cloud）
  message_version           # 现有字段，v6
  link_version              # 现有字段，v2
  mixed_protocol_version
  builder_backends         # edge 可构建的 backend 集合
  artifact_publisher_id
  artifact_store_id
  artifact_store_epoch
  max_artifact_bytes
  trusted_sidecar_version

LwdLinkAccept（cloud -> edge）
  message_version           # v2 必须回显/确认 v6
  link_version              # v2
  mixed_protocol_version
  backend                  # xgrammar | guidance，单值
  backend_abi
  profile_id
  profile_sha256
  mixed_tokenizer_artifact_sha256
  model_vocab_size
  terminal_policy
  process_isolation
  bitmask_apply_mode
  rule_cache_enabled
  rank_domain              # raw-logit-v1 | unsupported
  speculative_rollback
  max_artifact_bytes
  artifact_store_id
  artifact_store_epoch
  boot_id
```

其中：

- v2 accept 必须回显并确认 hello 的 `message_version`/`link_version`，不能只校验 link version；
- edge hello 的 `builder_backends` 可以是集合，但 cloud accept 的 `backend` 必须是显式单值；
- cloud accept 的 `rank_domain` 必须是 `raw-logit-v1` 或 `unsupported`；任何使用生产 DOWN rank/replay 的请求都只能路由到 `raw-logit-v1`。`unsupported` 只允许 link/capability probe 和显式诊断旁路，不得承载 constrained 或 unconstrained 生产流量。MRV2 raw-rank capture 尚未修复的 cloud 必须如实声明 `unsupported`，不能为了通过握手宣称 `raw-logit-v1`；
- cloud accept 的 `terminal_policy` 必须与 mixed runtime/deployment 一致；
- cloud accept 的 `rule_cache_enabled` 默认应为 false；
- `speculative_rollback` 只声明当前 adapter 支持的 rollback/replay 语义，不表示存在 `max_rollback_tokens` 硬上限；
- cloud accept 的 `boot_id` 用于 readiness 失效；
- 双方 `artifact_store_id`/`artifact_store_epoch` 用于确认同一 store namespace 或显式配置的复制映射，并使 store/profile 轮换后的 readiness 失效；不兼容时 handshake 或 artifact offer 必须失败；

### 6.3 多 DP 和重启

- 每个 cloud DP 独立维护 readiness registry；
- edge 记录 `(cloud_id, dp_idx, boot_id, artifact_store_id, artifact_store_epoch, handle)`；
- cloud boot 变化后，旧 ready 立即失效；
- profile/ABI/store ID/epoch 变化后，旧 ready 立即失效；
- 同一 handle 可向多个兼容 DP offer，但 request 一旦绑定 DP 并开始 `grammar_init`，不得切换 backend 或 DP；
- 尚未发送/尚未开始 grammar 的请求可以在 edge 侧重新选择**同 backend、同 profile、同 ABI** 的兼容 DP；这属于路由重试，不是 backend fallback；
- cloud artifact miss 只能触发 fetch/re-offer，不能回退到原始约束。

### 6.4 错误码

建议至少定义：

```text
ARTIFACT_BUILD_FAILED
ARTIFACT_PUBLISH_CONFLICT
ARTIFACT_NOT_FOUND
ARTIFACT_FETCH_TIMEOUT
ARTIFACT_READY_TIMEOUT
ARTIFACT_RETRY_EXHAUSTED
ARTIFACT_AUTH_FAILED
ARTIFACT_DIGEST_MISMATCH
ARTIFACT_BINDING_MISMATCH
ARTIFACT_ABI_MISMATCH
ARTIFACT_PROFILE_MISMATCH
BACKEND_MISMATCH
CAPABILITY_REJECTED
TERMINAL_BINDING_MISMATCH
GRAMMAR_IMPORT_FAILED
GRAMMAR_COMPILE_FAILED
GRAMMAR_TIMEOUT
BITMASK_INVALID
NO_LEGAL_TOKEN
TERMINAL_STATE_MISMATCH
MATCHER_ERROR
REQUEST_ERROR_UNSPECIFIED
PROCESS_WORKER_FAILED
RAW_RANK_NAN
RAW_RANK_DOMAIN_MISMATCH
REPLAY_MISMATCH
FINAL_VALIDATION_FAILED
```

artifact offer、fetch、readiness 和 re-offer 必须各自有可配置 deadline 与有界最大次数：fetch deadline 返回 `ARTIFACT_FETCH_TIMEOUT`；offer/ready/re-offer deadline 返回 `ARTIFACT_READY_TIMEOUT`；次数耗尽返回 `ARTIFACT_RETRY_EXHAUSTED`。重试只能针对同一 handle/backend/profile/ABI 的幂等 fetch/re-offer 或兼容 DP，不能无限等待，也不能转成 backend fallback。

错误 detail 必须脱敏，不回显 schema、token bytes、σ、完整 artifact 或原始 prompt。

---

## 7. 能力策略

### 7.1 允许和拒绝

edge 必须在 admission/notify 前 fail fast，cloud 必须再次校验；两侧都不能把能力外字段静默归零、删除或改成默认值。

| 能力 | handle 请求策略 |
|---|---|
| temperature/top-p/top-k/min-p | 允许，走现有 sampler |
| seed/penalties | 允许，但不得改变 raw-rank domain |
| `max_tokens` | 允许，受 grammar/backend 上限约束 |
| `ignore_eos` | 拒绝，不静默改写 |
| `min_tokens != 0` | 拒绝，不静默归零 |
| 用户 `stop` | Phase 1 handle 请求拒绝；unconstrained 保持 edge-only；handle+edge-only 属待验证扩展 |
| 用户 `stop_token_ids` | 拒绝，不静默清洗 |
| `allowed_token_ids` | 拒绝 |
| `bad_words` | 拒绝 |
| `logit_bias` | 拒绝 |
| `extra_args` | 拒绝 |
| logprobs/prompt-logprobs | 拒绝 |
| `thinking_token_budget` | 拒绝 |
| whitespace/additionalProperties 开关 | 按集中式能力集拒绝 |
| reasoning | 只允许 profile/allowlist 支持的路径 |
| speculative | 目标支持，但 LWD rollout 受 raw-rank gate |
| beam search | Phase 1 handle 请求拒绝；未来若支持，必须作为独立设计重新定义 terminal/stop、matcher/KV 和 raw-rank replay 合同 |

### 7.2 speculative

集中式已经存在：

- XGrammar grammar rollback；
- Guidance `rollback_lag`；
- scheduler accept/rollback/replay；
- ngram 和 synthetic `draft_model` 证据。
- XGrammar `max_rollback_tokens` 已 deprecated 且内部不再提供可依赖的硬上限；当前证据只验证 scheduler 的 accept→rollback→replay，不证明有限 rollback cap。

LWD 仍必须：

1. 修复 MRV2 raw-rank capture；
2. 验证 accepted/rejected rows 的 rank replay；
3. 验证 grammar validate 不推进 FSM；
4. 验证 rollback 后 bitmask 与初始状态一致；
5. 保留 Guidance `rollback_lag`、stopped EOS 和 generation-only EOS 的现有语义；
6. 验证 prefill/refill、preemption、abort 和 TP 分片；
7. 不把 synthetic draft 证据写成真实 MTP 证据。

LLGuidance deployment comment 与测试对 fast-forward/backtracking 存在不一致；vLLM adapter 不调用 fast-forward。LWD 设计按“lgram fast-forward/backtracking 暂不支持”处理，直到有独立语义等价证据。

### 7.3 XGrammar cache

- prepare/inspect 要求 cache off；
- native prepare/compile/inspect 的 `max_threads` 必须在 `[1,8]`；
- runtime compiled-context LRU 为 8；
- lgram prepared snapshot LRU 也为 8；
- online threads 默认 8；
- rule cache 默认 off；
- strict mode 继续拒绝 capture/temperature、递归 `RepeatRef` 和 required non-tail recursion 缺少 stack sidecar；experimental 只放松这些 semantic gates，结构校验仍然严格；
- `[待验证]` 本轮没有定位到完整 byte cache key 构造，不能断言它已包含或未包含 `utf8_start_bytes`、`token_char_counts`、temperature 和 capture names；在 key 组成被源码证明并完成对拍前，LWD 仍保守保持 rule cache off；
- character-budget artifact 必须带 `utf8_start_bytes`，旧 artifact 必须重建；
- LWD 应保持 rule cache off，尤其是 character-budget grammar，直到 key 被修复并有对拍证据。

### 7.4 LLGuidance limits

- `MIXED_LLG_DIRECT_TAIL_MAX_STATES` 默认 4096，范围 `1..1_000_000`；
- `MIXED_LLG_DIRECT_TAIL_MAX_DEPTH` 默认 16，范围 `0..64`；
- structured witness 还有 2048 states/4096 forced steps 等准备期上限；
- internal wire 还限制单字符串 1 MiB、2,000,000 rules、8,000,000 RHS、1,000,001 regex nodes、1,000,000 token ranges、100,000 warnings 和 1024 参数深度；deployment JSON 总量仍受 64 MiB 约束；
- 超限是边侧 prepare 失败，不是 cloud 降级；
- LWD 必须在 artifact build 阶段返回明确错误，不能在 cloud 侧改成宽松模式。

### 7.5 backend lock

- 首个成功初始化后锁定 mixed backend；
- construction failure 不锁，compilation failure 不解锁；
- mixed acceptance exception 只终止当前 request；
- 禁止 runtime backend switching；
- 禁止 handle 失败后回退 native schema、native grammar、unconstrained sampling 或 Token-ID passthrough。

---

## 8. raw-logit rank 是 P0 正确性不变量

### 8.1 规范定义

对采样 Token `y`，rank 必须定义为：

```text
rank(y) =
  count(raw_logit[j] > raw_logit[y])
  + count(raw_logit[j] == raw_logit[y] and token_id[j] < y)
```

即：

1. raw logit 降序；
2. 同分时 Token ID 升序；
3. grammar mask、temperature、top-k、top-p、min-p、penalty 和 bad-word 过滤都不能改变 rank domain；
4. edge 用同一 hidden、同一 `lm_head` 和同一 dtype/reduction 重新得到 raw logits。

### 8.2 当前 Ascend V1

`[代码事实]` 当前 Ascend V1：

- LWD 在 `super().sample_tokens()` 前捕获 logits；
- Ascend V1 将 logits 复制到 CPU float tensor，在 CPU 副本上应用 grammar bitmask；
- 原始 device logits 没有被 grammar mask 原地改写。

因此当前 Ascend V1 的 grammar 路径相对安全，不能把通用 GPU V1 行为直接套到 Ascend V1。

### 8.3 当前 MRV2 缺陷

`[代码事实]` MRV2：

1. `compute_sample_logits()` 调用 `capture_sample_logits(logits)`；
2. `capture_sample_logits()` 只保存张量引用，不 clone；
3. `GPUModelRunner.sample()` 随后原地应用 grammar bitmask；
4. LWD mixin 在 `super().sample()` 之后取回 captured logits；
5. `LwdDownPayloadBuilder` 用该 masked tensor 编码 rank。

Ascend V2 lmhead-TP 分支也有同样的 capture-then-mask 模式。

反例：

```text
raw logits: token A = 10, token B = 5
grammar: A 禁止，B 允许
cloud mask: A = -inf, B = 5
cloud sample: B
cloud masked rank(B) = 0
edge raw sort: A, B
edge rank 0 -> A
```

结果是 edge 恢复出被 grammar 禁止的 Token A。

### 8.4 penalty 和 dtype 风险

当前 LWD 注释称 logits 原生为 bf16；`logits.to(torch.float32)` 在 bf16 输入时通常会创建新 tensor，但这不是强制 ABI：

- 若 `compute_logits()` 返回 float32，`.to(torch.float32)` 可能返回同一对象；
- Ascend penalty Triton kernel 明确原地修改传入 logits；
- allowed-token、bad-word 和其他 logit processor 也可能原地修改。

生产实现不能依赖 dtype 恰好复制，必须强制 raw-rank capture 不被任何 sampler 路径写入。

### 8.5 修复方案

推荐语义：

```text
raw_rank_logits = compute_logits(hidden)
sampling_logits = raw_rank_logits.clone()  # 默认：所有可能被 sampler 写入的 row
apply grammar mask to sampling_logits
sample(sampling_logits)
rank_encode(raw_rank_logits, sampled_token_ids)
```

可选优化（必须先证明不会写 raw tensor）：

- 默认 clone 所有可能被 sampler/penalty/logit processor 写入的 row；“unconstrained” 本身不足以证明安全；
- 只有既无 grammar、又确定没有任何 in-place logit processor/penalty 的 plain row，才可复用 raw tensor；
- 保留 plain/spec row mapping；speculative row 只要可能经过 processor 就仍需 clone；
- debug/validation 模式计算 raw tensor checksum。

禁止：

- 把 mask DOWN 到边侧；
- 重新定义 masked-logit rank；
- 让 edge 同步运行 mixed matcher；
- 用 Token ID 直传掩盖 rank 错误。

### 8.6 NaN、TP 和 replay 保护

约束请求必须：

- cloud rank 前检测 raw logits NaN；
- edge `compute_logits()` 后检测 NaN；
- NaN 时请求失败，不编码 rank；
- 保证 cloud/edge hidden、`lm_head`、dtype 和 reduction 一致；
- 对 bf16 tie 使用 Token ID 升序固定规则；
- 对每个 TP/lmhead-TP 配置确认 rank 来源；
- 将 TP-split + grammar + speculative + prefill/refill 纳入对拍。

建议增加可选 `replay_digest`。为保证 cloud/edge 逐字节同值，统一使用 generation identity 中的 `prefix_nonce`，并固定以下 canonical byte layout（全部整数为 unsigned big-endian，不使用 JSON、Python repr 或平台相关 endian）：

```text
domain              = ASCII("lwd-replay-digest-v1") || 0x00
request_id_bytes    = UTF-8(request_id)
body                = domain
                      || uint32_be(len(request_id_bytes)) || request_id_bytes
                      || uint64_be(prefix_nonce)
                      || uint32_be(len(accepted_token_ids))
                      || uint32_be(token_id_0) || ... || uint32_be(token_id_n-1)
replay_digest       = SHA-256(body)
```

`accepted_token_ids` 必须按 cloud/edge 共同确认的 generation order 排列；`prefix_nonce` 必须非负且小于 `2^64`，每个 Token ID 必须非负且小于 `2^32`，所有长度/计数必须能装入对应 uint32。若启用该字段，v6 `LwdC2eNotify` 增加可选 `replay_digests: list[str]`，与 `req_ids`/`prefix_nonces` 逐 row 对齐；存在时每项必须是 64 lowercase hex，缺失或长度不一致即 fail closed。v5 `LwdC2eNotify` 没有该字段，不能在未升级 wire 的情况下声称 cloud/edge 已对拍。

cloud 和 edge 分别计算；mismatch 时请求失败。该 digest 只用于一致性检测，不是认证或防篡改机制，也不替代 raw-rank 修复。

---

## 9. 多模态、模型专属路由与 Token 暴露面

### 9.1 目标范围

`[方案设计]` 目标 profile 为九个：

- `qwen36-27b`
- `qwen38-27b-current`
- `glm52`
- `glm53`
- `deepseek-v4-flash`
- `deepseek-v41-flash`
- `kimi-k26`
- `kimi-k3`
- `minimax-m3`

P5 alias 为：

- `qwen36`
- `qwen38`
- `glm52`
- `glm53`
- `deepseek-v4-flash`
- `deepseek41`
- `kimi26`
- `kimi3`
- `minimax3`

多模态目标只包括：

- Qwen3.6；
- Qwen3.8；
- DeepSeek-V4.1；
- Kimi-K2.6；
- Kimi-K3；
- MiniMax-M3。

输出仍为文本。SmolVLM 不在目标范围；历史 SmolVLM 媒体证据不能作为本方案验收。

`[仓库报告]` P0 对六个多模态 profile 的原生模态审计与本文 LWD 目标边界如下；该表不是 LWD 验收：

| profile | P0 原生模态 | LWD 目标模态 | LWD validator capability | profile-specific LWD evidence |
|---|---|---|---|---|
| `qwen36-27b` | image/video | image + video | image-only（全局） | 当前 LWD model-support list 列为支持；本轮未建立 profile-specific image E2E 验收，P4 in progress |
| `qwen38-27b-current` | image/video | image + video | image-only（全局） | 不在当前 LWD model-support list；无 profile-specific LWD 证据，P4 in progress |
| `deepseek-v41-flash` | image | image only | image-only（全局） | 不在当前 LWD model-support list；无 profile-specific LWD 证据，P4 in progress |
| `kimi-k26` | image/video chunk | image + video chunk | image-only（全局） | 不在当前 LWD model-support list；无 profile-specific LWD 证据，P4 in progress |
| `kimi-k3` | image only | image only | image-only（全局） | 不在当前 LWD model-support list；无 profile-specific LWD 证据，P4 in progress |
| `minimax-m3` | image/video | image + video | image-only（全局） | 不在当前 LWD model-support list；无 profile-specific LWD 证据，P4 in progress |

P0 同时报告六套多模态物料均没有可直接使用的完整标准 processor JSON；因此上表只是原生模态与目标边界，不是 processor、vision forward 或 LWD E2E 验收。`LWD validator capability=image-only` 是当前全局代码能力，不能外推为六个 profile 均已有 image 路径或验收；profile-specific evidence 必须按最后一列单独判断。

因此“视频是目标扩展”只适用于 P0 明确具有 video/video-chunk 原生模态的四个 profile；DeepSeek-V4.1 与 Kimi-K3 的本方案目标保持 image-only。

### 9.2 当前 LWD 支持证据

`[仓库文档]` 当前 `vllm-ascend` 的 `docs/cloud-edge/model_support_lists.md` 只列出：

- DeepSeek-V4-Flash：支持；
- GLM-5.2：实验性支持；
- Qwen3.6-27B：支持。

这不是九模型 LWD 验收。其余 profile 需要逐个完成：

- weight split/ownership；
- mixed tokenizer/profile 绑定；
- model runner/state；
- multimodal processor；
- NPU 真机；
- grammar bitmask/rank replay；
- 端到端输出验证。

### 9.3 多模态处理位置

`[代码事实]`

- edge 执行视觉塔、merger/projector 和文本/媒体 embedding 融合；
- edge 维护多模态特征 cache，并按 placeholder span/chunk 窗口收集特征；
- cloud 在有注入 embedding 时令 `supports_mm_inputs=False`，不会重跑媒体 encoder；
- cloud 不接收原始图像/视频字节，也不运行 edge 媒体 processor；
- Scheme 2 约束输出仍为文本。

视频扩展需要新增：

- 视频 processor 和固定 timestamp/chunk 合同；
- 视频 placeholder span；
- edge cache/refill；
- M-RoPE 位置；
- 当前 `_lwd_validate_mm_request()` 的 modality allowlist；
- 每模型 NPU 真机验证。

当前 LWD validator 的媒体能力是 image-only，但这不是六个 profile 的逐 profile 验收；video/video-chunk 只对 §9.1 表中四个 profile 属于目标扩展，且不是当前事实。DeepSeek-V4.1 与 Kimi-K3 不在本方案 video 目标内。

### 9.4 DeepSeek V4 Hash MoE

edge 根据原 Prompt Token ID 查询 `tid2eid`，把 expert ID 放入 UP。cloud：

- prompt 行使用远端 expert ID；
- decode 行使用本地表；
- prompt `input_ids` 为零占位，不作为真实 Token ID。

这意味着 cloud 获得 token→expert 的派生路由信息，即使没有直接收到 Prompt Token ID。

### 9.5 DeepSeek V4.1 Engram

edge 发送 n-gram bucket index。cloud 还可用自己的 `embed_tokens` 对 Prompt 尾部 embedding 做逐位反查，恢复有界 lookback window 内的真实 Prompt Token ID。

必须明确：

- UP 主帧不一般性携带 Prompt Token ID；
- V4.1 cloud 可精确恢复 Prompt 尾部 Token ID；
- 当前 debug 日志可能记录这些恢复出的 ID，生产必须关闭或脱敏；
- 不能宣称“cloud 完全不接触任何 Token ID”。

### 9.6 图像 placeholder、prefix 和 M-RoPE

cloud 还可见：

- Prompt 长度；
- 全 Prompt M-RoPE；
- block hash 链；
- prefix hit；
- 采样参数；
- stop/EOS ID；
- 图像 placeholder span；
- 每步 hidden 和 rank。

这些元数据可能泄露长度、结构、重复 Prompt 关系或媒体位置，必须纳入威胁模型。

---

## 10. 安全边界

### 10.1 cloud 可见内容

cloud 可见或可推导：

- Prompt embedding 和每步 hidden；
- Prompt 长度、M-RoPE、block hash、prefix hit；
- 图像 placeholder Token ID；
- DeepSeek V4 token→expert 路由；
- DeepSeek V4.1 Engram bucket index；
- V4.1 有界 Prompt 尾部真实 Token ID；
- mixed grammar topology、rule/state/edge 数量和 mixed byte labels；
- handle/profile/backend/ABI digest；
- 采样参数、mixed terminal stop/EOS ID（Phase 1 handle 无用户 stop）；
- cloud 自己采样的输出 Token ID；
- rank、accepted count 和 finish reason；
- lgram 可能保留的明文 grammar/symbol/lexeme 名称、capture 名称和 warnings。

### 10.2 cloud 不应直接获得

Scheme 2 的直接输入边界是不向 cloud 提供：

- 完整原始 JSON Schema、regex、choice、EBNF、Lark、structural-tag 源文档；
- σ/σ⁻¹；
- 原 tokenizer vocabulary bytes；
- 原始 Prompt 文本和原始媒体；
- 原始 optimized grammar/plan dump；
- trusted native environment。

但不能保证 schema 字段名、symbol、lexeme、capture 或 structural-tag 名称匿名：lgram prepared wire 可能保留部分明文 grammar/symbol/lexeme/capture 名称和 warnings，这些名称或片段可能与原约束重合。因此安全声明只能保证“完整原始约束源文档不作为 wire 字段直接上传”，不能保证“没有任何源文本信息”或“字段名不直接可见”。

“不直接获得”不等于“不可推导”。尤其不能宣称 lgram 或 mgram 具有完全语义匿名性。

### 10.3 σ 不是密码学

`BytePermutation` 是确定性的 256 字节替换：

- 保持字节位置和长度，但一般不保持 byte 数值顺序；
- 可能有不动点；
- 公开 Token ID 和 reference vocabulary 可能帮助恢复映射；
- 不提供语义保密、认证或完整性。

因此 Scheme 2 的目标是“避免直接暴露原约束源并提高逆向成本”，不是密码学机密性。若威胁模型要求抗主动密码分析，需要另行设计加密、密钥管理和零知识协议；超出本文范围。

### 10.4 artifact digest 不是签名

SHA-256 handle 提供内容寻址和绑定，不证明发布者身份。必须额外提供：

- mTLS 或签名 manifest；
- store ACL；
- 防回滚版本；
- profile/release allowlist；
- 审计日志。

集中式 `distribution_auth.py` 的 Ed25519 manifest 可以用于 release bundle，但运行期 handle 仍需要 store publication policy；不能把 release 签名自动等同于每个 runtime artifact 的来源认证。

### 10.5 LWD payload scrambler 不是密码学

`LwdPayloadScrambler`：

- 使用公开因素派生 64-bit seed，但实际只使用低 16 bit；
- 对 bf16/fp16 bit pattern 做常数 XOR；
- 自逆；
- 无 MAC、无认证；
- host UCX 路径无运行期 CRC；
- auxiliary frame 不经过该 scrambling。

它只能防止抓包者直接读取 activation，不提供机密性、完整性或对端认证。

### 10.6 日志

不得记录：

- 原 Prompt；
- 原约束源；
- σ/σ⁻¹；
- 完整 artifact；
- 完整媒体；
- 完整 mixed envelope；
- V4.1 反查得到的 Prompt 尾部 Token ID；
- lgram 的完整 grammar warnings 或 capture payload。

允许记录：

- request ID；
- profile ID；
- handle；
- handle/profile/backend/ABI digest；
- 模型 release；
- 错误码；
- 必要计数和延迟；
- readiness/boot/epoch 状态。

---

## 11. 部署包和版本钉死

### 11.1 边侧包

边侧需要：

- 原始 tokenizer/config；
- 原始 chat template/media processor；
- σ 表和 trusted mapping；
- mixed tokenizer artifact/profile；
- patched XGrammar/LLGuidance builder；
- immutable artifact publisher；
- 原始 detokenizer/parser；edge stop runtime（Phase 1 handle 请求禁用用户 stop）；
- 原约束最终 validator；
- LWD edge model/embedding/vision modules；
- `lm_head` 和 raw-rank replay 所需 runtime。

边侧可以保留 native grammar 用于最终验证，但该 native matcher 不进入 cloud。

### 11.2 云侧包

云侧需要：

- mixed deployment：
  - `manifest.json`
  - `mixed_tokenizer.json`
  - `tokenizer.json`
  - `tokenizer_config.json`
  - `grammar_profile.json`
- patched XGrammar/LLGuidance runtime；
- vLLM handle/SERIALIZED_GRAMMAR/backend-lock 接入；
- artifact store client；
- process-isolation supervisor；
- cloud model layers/norm/MTP；
- runtime `embed_tokens`/`lm_head`；
- bitmask application；
- sampler；
- raw-rank capture/encoding；
- LWD control/data plane。

这里的 `tokenizer.json` 是由 mixed artifact 生成的 WordLevel/Fuse mixed-output decoder，`tokenizer_config.json` 是 mixed deployment config；二者都不是原始 HF tokenizer/config。`grammar_profile.json` 仅保存 frozen mixed grammar profile。

云侧不应包含：

- 原始 tokenizer；
- σ/σ⁻¹；
- 完整原始约束源文档（artifact 中经审查允许的明文名称/片段除外）；
- native canonical environment；
- trusted builder dump。

### 11.3 release manifest

release manifest 至少绑定：

- profile_id；
- `mixed_tokenizer_artifact_sha256`；
- permutation commitment；
- backend commit/ABI；
- serializer version；
- tokenizer layout digest；
- compile options digest；
- model vocab size；
- terminal policy；
- process-isolation mode；
- rule-cache mode；
- artifact format；
- LWD message/link version。

建议使用 Ed25519 signed manifest、外部 trust store 和 anti-rollback state。签名覆盖 release bundle；runtime artifact store 仍需独立 ACL 和 publication policy。

### 11.4 cloud startup capability probe

集中式当前没有 mixed startup probe；LWD 必须新增。启动时至少验证：

1. mixed tokenizer 可加载；
2. profile/artifact digest 与模型 vocab 一致；
3. backend package/API/ABI 可用；
4. release canary handle 可验证；
5. canary 可编译或创建 matcher；
6. process-isolation worker 可启动并返回预期 mask；
7. bitmask width 与模型 vocab 一致；
8. terminal policy 与 deployment 一致；
9. raw-rank domain capability 已声明；只有 MRV2 capture 修复并通过测试后才可声明 `raw-logit-v1`，否则必须为 `unsupported`；
10. artifact store 可认证读取；
11. link/message version 与 edge 兼容。

canary 应是 release bundle 内的固定小 artifact，不应由首个用户请求承担能力探测。process isolation 下，启动 canary 验证 supervisor；每个用户 artifact 的 `ARTIFACT_READY` 仍需一次完整 import/compile canary，但可使用一次性 worker 后关闭，不保留常驻预热 worker。`MATCHER_WARM` 才是可选的持久预热，matcher 仍按请求创建。

---

## 12. 失败处理和禁止 fallback

### 12.1 失败矩阵

| 失败点 | 行为 |
|---|---|
| 原始 source validation 失败 | edge 返回请求错误，不发布 artifact |
| builder 超限 | edge prepare 失败，不生成部分 artifact |
| publish 内容冲突 | 硬错误，不覆盖已有 handle |
| artifact store 认证失败 | 拒绝，不读取/发布 |
| cloud artifact miss | 有界 fetch/re-offer；超时/耗尽返回稳定 timeout/retry-exhausted 错误，不回退原始约束 |
| digest/binding/profile/ABI 不匹配 | reject artifact |
| backend 与 handle 不一致 | reject request |
| terminal binding 不匹配 | reject request |
| grammar import/compile 失败 | request error，不换 backend |
| grammar timeout | request error，清理 worker |
| ADD 后 grammar/bitmask/matcher error | 先发 v6 `LwdRequestErrorNotify`，再发 C2E `FinishReason.ERROR`；缺少 error notify 时 edge 记 `REQUEST_ERROR_UNSPECIFIED` |
| bitmask shape/width 非法 | `BITMASK_INVALID` request error，不进入 sampler |
| `apply_bitmask`、非 terminated 且需 sampling 的 row 无 legal bit | `NO_LEGAL_TOKEN` request error，不依赖全 `-inf` sampler 行为 |
| EOS_ACCEPTED row 仍活跃且无已证明 scheduler finish 合同 | `TERMINAL_STATE_MISMATCH` request error；不得自行 bypass sampling |
| matcher stopped 但尚未接受 EOS | 继续按 backend 合同 `fill_bitmask`/采样，不能当作 request finish |
| matcher error | request error，不放行 |
| 输出开始后发生 grammar/bitmask/matcher error | non-streaming 丢弃 partial；streaming 发 terminal error 并标记累计输出 invalid，不发送正常 finish |
| process worker crash | 当前 request 失败，不影响 peer |
| raw-rank NaN | request error，不编码 rank |
| edge replay mismatch | 不输出错误 Token |
| 原约束最终验证失败 | non-streaming 不交付；streaming 发 terminal error 并标记累计输出 invalid |

### 12.2 明确禁止

禁止：

- handle 失败后解析原始 JSON/EBNF/regex；
- handle 失败后使用 native grammar；
- handle 失败后改为 unconstrained sampling；
- runtime 在 XGrammar/Guidance 之间切换；
- 把空 mask/全零 constrained bitmask 当作 allow-all，或不检查 legal token 就交给 sampler；
- 把 lgram `NoExtensionBias`、missing forced suffix、missing direct mask 当作成功；
- 用 Token-ID passthrough 掩盖 rank 错误；
- 因 cloud backend 失败而把原始约束重新上传；
- 因 store miss 而把 σ 或原始 tokenizer 传给 cloud。

---

## 13. 代码改动接缝

以下为目标接缝，不代表本轮已经修改源码。

### 13.1 LWD vLLM 仓库

| 文件/模块 | 目标改动 |
|---|---|
| `vllm/v1/lwd_control/lwd_comm/lwd_messages.py` | message version 6；严格 `LwdMixedConstraint` encoder/decoder；artifact offer/ready/reject/fetch；`handle_digest`/`transport_sha256`、store ID/epoch、fresh `offer_id`/`offer_attempt`/`fetch_attempt` correlation 与 superseded-response 丢弃；request error；ADD 后 error-notify→C2E ERROR 关联；可选 aligned `replay_digests`；deadline/retry 状态；strict allowlisted reasoning kwargs codec；错误不回显 payload |
| `vllm/v1/engine/__init__.py` | `EngineCoreRequest` 增加可选 LWD handle/reasoning sidecar；不得携带原始约束 |
| `vllm/v1/engine/input_processor.py` | 从 trusted frontend state 填充 sidecar；Scheme 2 edge native `structured_outputs=None` |
| `vllm/v1/engine/async_llm.py` / output processor | 按 request ID 保留 trusted original-constraint sidecar；执行原始 parser 和最终验证 |
| `vllm/v1/lwd_control/lwd_comm/lwd_link_protocol.py` | link version 2；mixed backend/profile/ABI/terminal/rank capability |
| `vllm/v1/lwd_control/lwd_comm/lwd_handshake.py` | message/link/backend/profile/ABI/rank-domain fail-closed 校验；handle 仅接受 `raw-logit-v1`，未修复 MRV2 必须声明 `unsupported` |
| `control_edge_scheduler/lwd_edge_engine.py` | 读取独立 handle/reasoning sidecar；不再从 native structured params/structured request 打包；发送 artifact offer 和 handle-only notify |
| `control_edge_scheduler/lwd_edge_picker.py` | 用 artifact readiness 和 `rank_domain=raw-logit-v1` gate，不用 native `structured_request.grammar`；`unsupported` DP 不接收任何生产请求 |
| `control_edge_scheduler/lwd_edge_scheduler.py` | artifact pending/ready/rejected/timed-out/stale 状态；只路由 `ARTIFACT_READY`；offer/fetch/readiness deadline 与有界 retry；Phase 1 handle stop rejection；abort/readiness 生命周期 |
| `control_cloud_scheduler/lwd_cloud_engine.py` | startup probe；完整 import/compile readiness canary；handle/backend/capability 校验；bounded fetch/readiness；verify preflight→update 顺序；exact terminal union；显式 `grammar_init` 最终 fail closed；request error |
| `vllm/v1/structured_output/backend_types.py` | 移植 `SERIALIZED_GRAMMAR` |
| `vllm/v1/structured_output/request.py` | handle 直接映射到 prepared key |
| `vllm/v1/structured_output/backend_xgrammar.py` | mixed tokenizer + `MixedGrammarCompiler`；拒绝原约束；exact stop binding |
| `vllm/v1/structured_output/backend_guidance.py` | `lgram_` prepared handle；`MixedLLGuidanceCompiler`；matcher error fail closed |
| `vllm/v1/structured_output/__init__.py` | mixed backend lock、deadline、request-local grammar、no fallback |
| `vllm/v1/worker/gpu/lwd/model_state.py` | MRV2 raw-rank capture 不保存可变引用 |
| `vllm/v1/worker/gpu/lwd/model_runner.py` | mask/sampling 与 raw rank 分离；sampler 前校验 bitmask shape/width/padding；Phase 1 单 legal bit 仍走 sampler；`apply_bitmask`/non-terminated row 无 legal bit 返回 `NO_LEGAL_TOKEN`；EOS_ACCEPTED active row 返回 `TERMINAL_STATE_MISMATCH` |
| `vllm/v1/worker/gpu/lwd/down_payload.py` | 只接收 raw-rank logits |
| `vllm/v1/core/sched/output.py` | 保持 bitmask/grammar output 字段完整 |
| `vllm/v1/worker/gpu/sample/batch_shard.py` | 修复/验证 `use_xgrammar_apply` 等字段不被丢弃 |
| `scripts/lwd/split_lwd_checkpoint.py` | cloud metadata 使用 mixed tokenizer/profile，不携带原始 tokenizer |
| `vllm/model_executor/model_loader/lwd_weight_filter.py` | 继续从 ownership table 派生，不改变角色规则 |

### 13.2 vLLM-Ascend 仓库

| 文件/模块 | 目标改动 |
|---|---|
| `worker/lwd_cloud_model/lwd_cloud_model_runner.py` | 保持 V1 raw capture；增加 grammar/penalty/NaN 回归 |
| `worker/v1/model_runner.py` | 保持 CPU-copy grammar mask；禁止未来原地修改 captured tensor；sampler 前执行 bitmask/legal-token 检查 |
| `worker/v2/model_runner.py` | lmhead-TP raw capture/mask 分离；sampler 前执行 bitmask/legal-token 检查 |
| `worker/lwd_edge_model/lwd_edge_execution.py` | rank replay 不改语义；增加 NaN/replay digest 校验 |
| `worker/lwd_cloud_model/lwd_token_rank.py` | rank 公式不变；增加 raw-domain contract |
| `worker/lwd_cloud_model/lwd_engram_inputs.py` | 保持 Engram 输入；补充 Token 暴露与日志控制 |
| 多模态 worker | 当前全局 image-only validator 准入保持 fail-fast；video/video-chunk 仅 Qwen3.6/Qwen3.8/Kimi-K2.6/MiniMax-M3 为目标扩展；不表示这些 profile 已有 LWD 证据 |
| model-specific routing | 保持 V4 Hash MoE、V4.1 Engram、placeholder 逻辑 |

### 13.3 mixed-tokenizer

- 保持 `grammar_build.py`、`grammar_ir.py`、`grammar_runtime.py` 的 mgram 语义；
- 保持 `llguidance_build.py`、`lgram_runtime.py` 的 prepared-wire 语义；
- 增加 LWD artifact store/readiness adapter；调用 `validate_mixed_handle()` 后最多只能记录内部 `PREFLIGHT_OK`，`ARTIFACT_READY` 必须由 backend runtime 的完整 import/compile canary 产生；
- 增加 cloud startup canary；
- 为 lgram 增加 `compiler_abi` 与已安装 llguidance 版本的显式绑定；
- 为 lgram 增加 `payload_sha256` 的 Python 侧早期校验：优先调用同一 Rust typed-digest 实现；若必须在 Python 重算，必须逐字节复现 `serde_json::to_vec(DeploymentPayload)` 的 struct 字段顺序、compact 输出、嵌套 typed serialization 和 domain separator，不能使用 `sort_keys` 的 `canonical_json`；无法证明字节等价时不得自行重算；
- 保持 rule cache 默认关闭；
- 保持 immutable publication、symlink/size/duplicate-key/digest 校验；
- 不把 `future_edge_cloud_cache.md` 的未来缓存设计当作已实现能力。

### 13.4 XGrammar

- 保持 frozen TokenizerInfo/profile 合同；
- 保持 prepare/compile/inspect 的线程和 cache 约束；
- 修复或证明 byte cache key 覆盖 `utf8_start_bytes`、character counts、temperature、capture names；
- 在修复前 LWD 保持 rule cache off；
- 为 character-budget artifact 强制 `utf8_start_bytes`；
- 不把 experimental semantic relaxation 当作生产默认。

### 13.5 LLGuidance

- 保持 internal wire v2、deployment v1、四段 compiler ABI 和 slicer extra lexemes；
- 保持 native semantics 完整传输；
- 明确 terminal policy，禁止 edge/cloud 隐式不一致；
- 保持 direct-tail 和 witness 上限 fail closed；
- 不在 LWD vLLM adapter 调用 fast-forward/backtracking；
- 为 ABI/payload digest 增加 Python 侧早期校验，但 payload digest 必须复用 Rust typed serialization 或有逐字节对拍证明的等价实现；`ARTIFACT_READY` 仍必须经过 Rust/runtime import，不能由 Python preflight 单独产生；
- 保持 matcher request-local 和 initial-error rejection。

---

## 14. 验证计划

### 14.1 artifact 单元测试

#### mgram

- source/frontend option 校验；
- profile/layout/options/capability binding；
- optimized grammar/plan σ translation；
- frozen TokenizerInfo layout digest；
- character-budget `utf8_start_bytes`；
- stack/rule-call sidecar；
- envelope digest、handle、symlink、size、duplicate key；
- immutable publish/idempotency；
- cloud compile failure 不驻留坏 context；
- LRU 有界且在用 context 不被错误销毁。

#### lgram

- native tokenizer/σ/mixed artifact binding；
- internal wire v2 roundtrip；
- deployment envelope format/ABI/binding/payload digest；
- forced/direct/special native semantics；
- slicer extra lexemes；
- direct-tail/witness 上限；
- tampered payload、unknown field、duplicate key、wrong binding；
- canonical-free cloud env；
- initial matcher error；
- request-local matcher 隔离；
- Python 侧 ABI/digest hardening；payload digest 必须与 Rust `serde_json::to_vec(DeploymentPayload)` 做逐字节 golden vectors 对拍，覆盖字段顺序、嵌套对象、数字/字符串序列化和 domain separator。
- `validate_mixed_handle()` 只能得到 `PREFLIGHT_OK`；lgram `ARTIFACT_READY` 必须由 Rust/runtime import 或 create-and-release canary matcher 证明，tampered ABI/payload/internal wire 不得进入 ready registry。

### 14.2 wire 和控制面测试

- v5/v6 混部握手失败；
- link v1/v2 混部握手失败；
- handle-only JSON 只有三个 key；
- 原始约束字段不会出现在 `LwdRequestNotify`；
- backend/handle/profile/ABI 不一致失败；
- `rank_domain=unsupported` 的 DP 不接收任何生产请求；只有 C.0 raw-rank P0 通过后才接受 `raw-logit-v1`；
- 同一 `offer_id` 的 artifact offer 重复幂等；re-offer 使用新 `offer_id` 并递增 `offer_attempt`；ready/reject 回显不一致失败；
- superseded `(offer_id, offer_attempt)` 的迟到 ready/reject/fetch 被丢弃，不计入 readiness/retry；`fetch_attempt` 仅在同一 offer 内递增；
- ready/reject/stale/boot-id/store-epoch 转换；
- `PREFLIGHT_OK` 不可路由，只有完整 runtime import/compile 后才进入 `ARTIFACT_READY`；
- lgram tampered ABI/payload/internal wire 在 readiness canary 阶段失败；
- cloud restart 后 readiness 失效；
- artifact miss 触发 fetch/re-offer；
- offer/fetch/readiness deadline、超时错误和最大重试次数；retry exhaustion 后不无限等待；
- malformed bitmask 返回 `BITMASK_INVALID`；`model_vocab_size` 之外的 padding bits 不计为 legal；Phase 1 单 legal bit 仍走 sampler；`apply_bitmask`/non-terminated 全零 row 在 sampler 前返回 `NO_LEGAL_TOKEN`；`MATCHER_STOPPED_BEFORE_EOS` 继续采样；EOS_ACCEPTED active row 返回 `TERMINAL_STATE_MISMATCH`；
- request error 不泄露 payload；
- ADD 后先收到 v6 error notify、再收到 C2E ERROR 的关联；只收到 C2E ERROR 时使用 `REQUEST_ERROR_UNSPECIFIED`；terminal error 后有界清理并丢弃迟到 C2E/DOWN；
- 多 DP 只选择兼容 backend；
- grammar init 前不允许 request 进入错误 DP。

### 14.3 端到端 LWD 测试

```text
edge build
  -> publish
  -> offer
  -> cloud ready
  -> handle-only request
  -> cloud validation
  -> grammar_init
  -> bitmask
  -> sampling
  -> raw-rank DOWN
  -> edge replay
  -> original parser
  -> final constraint validation
```

必须覆盖：

- unconstrained request；
- response format/tools；
- unconstrained edge-only stop；handle 请求的 text/numeric stop 在 Phase 1 必须被拒绝；若未来启用 handle+edge-only stop，则覆盖 abort/finish、迟到 C2E 丢弃、matcher/KV 清理和 partial-output 策略；
- thinking/reasoning；
- async；
- speculative；
- artifact miss/re-offer；
- cloud restart；
- process isolation direct/isolated；
- matcher error/timeout；
- 输出开始后的 grammar/matcher error：non-streaming 无 partial，streaming terminal error 且累计输出 invalid；
- malformed bitmask、`NO_LEGAL_TOKEN` sampler 前失败、`MATCHER_STOPPED_BEFORE_EOS` 继续采样、EOS_ACCEPTED active row 的 `TERMINAL_STATE_MISMATCH`；
- prefill/refill/preemption/abort；
- multimodal image；
- TP/lmhead-TP；
- mixed constrained + unconstrained batch。

### 14.4 rank 测试

- grammar mask 前后 raw rank 不变；
- Phase 1 单 legal bit 仍走 sampler，rank replay 与普通 constrained row 一致；
- `[待实现]` 若未来增加 forced/direct sampler bypass，再覆盖 forced token raw-rank、matcher consume/rollback 和 accepted-count 对拍；
- penalty 原地修改不影响 raw rank；
- 只有已证明无 grammar 且无 in-place processor/penalty 的 plain row 才测试 raw tensor 复用；其他 row 强制 clone；
- float32 alias 场景；
- NaN；
- tie-breaking；
- accepted/rejected speculative rows；
- rollback/replay；
- TP split；
- prefill/refill；
- edge/cloud hidden、dtype、reduction 一致；
- replay digest golden vectors：domain、UTF-8 request ID、uint32/uint64 big-endian、prefix_nonce、accepted count/token order；
- replay digest mismatch 失败；
- 诊断 Token-ID passthrough 逐 Token 对拍，但不作为生产合同。

### 14.5 模型和 profile 矩阵

目标矩阵：

- 九 profile；
- 两个 backend；
- 仓库定义的 P5 `9 × 2 × 9 = 162` 场景矩阵；
- 六个多模态 profile；
- 文本输出；
- 不含 SmolVLM。

每个 profile 至少需要：

- mixed tokenizer/profile/ABI；
- edge/cloud weight split；
- model runner/state；
- multimodal processor；
- grammar build/import；
- terminal binding；
- bitmask；
- raw-rank replay；
- NPU 真机；
- 输出 parser/validator。

当前不能宣称：

- 正式 27B/910B3/NPU 验收；
- 真实 MTP；
- 生产性能；
- 统一九模型双后端验收。

### 14.6 安全测试

- packet/field audit 证明完整原始约束源文档不作为 wire 字段上传，并逐项列出允许出现的明文名称/片段；
- lgram 名称、capture、warnings 与 structural-tag 名称泄露评估；
- cloud package 不含原始 tokenizer、σ、native canonical env；
- artifact store ACL、签名、anti-rollback；
- handle/digest/binding/ABI 篡改；
- mgram topology/plan 泄露评估；
- V4/V4.1 routing 和 tail Token-ID 暴露；
- 日志脱敏；
- process worker 不接收 native material；
- payload scrambler 不被误称为密码学保护。

### 14.7 性能和容量

需要测量：

- edge build/publish latency；
- artifact size；
- cloud cold import/compile；
- warm snapshot/compiled LRU；
- process-isolation worker startup/call；
- direct vs isolated throughput；
- grammar wait deadline；
- bitmask application；
- raw-rank capture overhead；
- artifact store transfer；
- rule-cache on/off（当前默认 off）；
- 多 DP 路由和 cache 命中率。

`future_edge_cloud_cache.md` 的 rule/cache 复用是未来候选，不是当前实现；不能把其性能判断当作本方案已获得的收益。

---

## 15. 当前事实、目标设计和未实现项

| 项目 | 当前事实 | 本文目标 |
|---|---|---|
| LWD structured output | v5 发送通用 structured-output JSON；cloud 显式 `grammar_init` | v6 handle-only；artifact readiness；严格验证 |
| edge picker | 读取 native grammar future | 读取 artifact readiness，不编译原始约束 |
| artifact readiness | LWD 尚无 artifact 状态；集中式 Python handle validation 不调用 compiler | 内部 `PREFLIGHT_OK` 不可路由；完整 import/compile 后才发布 `ARTIFACT_READY` |
| artifact deadline/retry | LWD 尚无 v6 artifact 协议 | offer/fetch/readiness 有界 deadline/retry，超时稳定失败 |
| cloud tokenizer | 需要 tokenizer，拒绝 `skip_tokenizer_init` | 使用 mixed deployment/profile，不使用原始 tokenizer |
| mgram | 集中式 WSL 工作树已有实现；未形成 LWD/生产可复现版本 | 移植到 LWD artifact store/readiness/runtime |
| lgram | 集中式 WSL 工作树已有实现；stage4 未通过，未形成可复现发布版本 | 移植并增加 ABI/payload/terminal hardening |
| backend lock | 集中式 vLLM HEAD/工作树已有实现 | 每个 cloud DP 显式单 backend，禁止 runtime switch |
| process isolation | 集中式工作树已有实现；库默认 `0`，生产 launcher 默认值未证实 | LWD 显式选择 direct/isolated；readiness 覆盖 engine/worker |
| reasoning | LWD 已有 edge state wire | 保留 edge state；cloud 不重建 Prompt |
| stop/EOS | 当前 LWD EOS union 不完整；unconstrained text stop 在 edge | Phase 1 handle 拒绝 text/numeric stop；verify→update；mixed exact terminal binding |
| empty bitmask/error output | 当前 LWD 无 Scheme-2 bitmask fail-closed 合同 | Phase 1 单 bit 仍采样；non-terminated 全零返回 `NO_LEGAL_TOKEN`；terminal/finish 状态不混用；错误后不交付 partial success |
| raw rank | Ascend V1 相对安全；MRV2 P0 缺陷 | 修复并测试前 cloud 声明 `unsupported`、不路由任何生产请求；修复后 raw capture 与 sampling 分离 |
| speculative | 集中式有 ngram/draft/rollback 证据 | LWD gate 于 raw-rank 和 replay 测试 |
| multimodal | LWD validator 全局能力 image-only；仅 Qwen3.6 在当前 model-support list，P4 in progress | 六 profile 目标；video/video-chunk 仅四个 profile；逐 profile 证据单独验收 |
| model support | LWD 文档只列三模型 | 九 profile 逐个验证 |
| artifact auth | release manifest 有 Ed25519；runtime handle 未自动认证 | store publication ACL/签名/anti-rollback |
| lgram ABI | Rust 精确校验；Python 仅 preflight，尚未显式绑定版本/重算 digest | Python 早期校验；`ARTIFACT_READY` 仍经 Rust/runtime import |
| XGrammar cache | rule cache 默认 off；完整 byte key 组成待验证 | LWD 保持 off，定位并对拍 key 后再评估 |
| production | 无正式 rollout 证据 | 完成验证矩阵后再评估 |

---

## 16. 最终设计摘要

方案二与 prefill-only LWD 的正确结合点是：

```text
边侧可信编译原始约束
  -> 生成 mgram/lgram 可执行中间产物
  -> 对中间产物做 σ/byte conjugation
  -> 不可变发布
  -> 云侧按 handle/profile/ABI 导入
  -> 云侧重建 compiled grammar / prepared matcher
  -> 云侧 bitmask + sampling
  -> raw-rank DOWN
  -> 边侧原始 lm_head replay
  -> 边侧原始 parser（Phase 1 handle 无用户 stop）/最终验证
```

最重要的边界是：

- 完整原始约束源文档、σ/σ⁻¹ 表和原始 tokenizer 不作为 wire/payload 字段上云；artifact 仍可能保留明文名称/片段并暴露可推导结构；
- cloud 不重新编译原始约束；
- handle 不是原始 grammar，也不是权限凭证；
- artifact readiness 不是 native grammar readiness；`ARTIFACT_READY` 必须来自完整 backend import/compile，Python preflight 不能单独放行；
- cloud backend 必须显式、固定、不可运行时切换；
- terminal binding 必须是 mixed tokenizer 与 generation config 的精确合同；
- Phase 1 handle 拒绝用户 text/numeric stop；单 legal bit 仍走现有 sampler；`apply_bitmask`/non-terminated 的空 bitmask 必须以 `NO_LEGAL_TOKEN` fail closed；`EOS_ACCEPTED`、stopped-before-EOS 与 request finish 不得混用；
- artifact offer/fetch/readiness 必须有界 deadline/retry，不能无限等待或 backend fallback；
- grammar/bitmask/matcher/final-validation 错误不得交付 partial success：non-streaming 丢弃，streaming 发 terminal error 并标记累计输出 invalid；
- raw-rank 必须独立于 grammar mask 和所有原地 sampler 处理；
- lgram/mgram 的结构、名称、warnings 和 Token 暴露必须纳入威胁模型；
- speculative、process isolation、九模型和 NPU 仍是带条件的验证项；
- 当前集中式 WSL 工作树提供了可移植构件，其中部分没有可复现 commit/tag；这不等于 LWD 已经完成生产验收。

---

## 附录 A：关键源码事实索引

### A.1 LWD vLLM

- `vllm/v1/lwd_control/lwd_comm/lwd_messages.py`
  - `LWD_MESSAGE_VERSION = 5`；
  - `LwdRequestNotify.structured_outputs`；
  - reasoning、sampling、stop、EOS 字段；
  - 当前通用 structured-output encoder/decoder；
  - `LwdC2eNotify` 当前只有 `finish_reasons`/`prefix_nonces` 等，没有稳定 error code 或 replay digest。
- `vllm/v1/lwd_control/lwd_comm/lwd_link_protocol.py`
  - `LWD_LINK_PROTOCOL_VERSION = 1`；
  - hello/accept、DP identity、session、runner kind。
- `vllm/v1/lwd_control/lwd_comm/lwd_handshake.py`
  - link/message/runner fail-closed。
- `vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py`
  - edge admission、RequestNotify 编码、reasoning state。
- `vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_picker.py`
  - 当前 native grammar-ready picker。
- `vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py`
  - tokenizer fail-fast；
  - placeholder Request；
  - structured-output decode；
  - explicit `grammar_init`；
  - current sampling/EOS construction。
- `vllm/v1/worker/gpu/lwd/model_state.py`
  - MRV2 captured logits reference。
- `vllm/v1/worker/gpu/lwd/model_runner.py`
  - MRV2 capture/sample/rank flow。
- `vllm/v1/worker/gpu/lwd/down_payload.py`
  - DOWN rank encoding。
- `vllm/model_executor/models/utils.py`
  - `LWD_MODULE_OWNERSHIP`。
- `vllm/model_executor/model_loader/lwd_weight_filter.py`
  - load-time ownership filter。
- `scripts/lwd/split_lwd_checkpoint.py`
  - role split and cloud tokenizer metadata。
- `docs/design/lwd_structured_output_migration.md`
  - 当前 native structured-output over LWD 的 wire、grammar_init 和 picker 迁移设计。
- `docs/design/lwd_model_runner_v2.md`
  - MRV2 迁移边界和未完成真机验证声明。

### A.2 LWD vLLM-Ascend

- `vllm_ascend/worker/lwd_cloud_model/lwd_cloud_model_runner.py`
  - V1 capture、DOWN collection、rank encoding。
- `vllm_ascend/worker/v1/model_runner.py`
  - Ascend V1 CPU-copy grammar mask。
- `vllm_ascend/worker/v2/model_runner.py`
  - V2 lmhead-TP capture/mask。
- `vllm_ascend/worker/lwd_edge_model/lwd_edge_execution.py`
  - multimodal embedding、UP、unembed、stable rank replay。
- `vllm_ascend/worker/lwd_cloud_model/lwd_token_rank.py`
  - descending raw logit / ascending Token ID rank。
- `vllm_ascend/worker/lwd_hash/lwd_up_payload.py`
  - UP segmented payload。
- `vllm_ascend/worker/lwd_cloud_model/lwd_engram_inputs.py`
  - Engram input、tail lookup、image spans。
- `vllm_ascend/worker/lwd_cloud_model/lwd_embed_lookup.py`
  - embedding reverse lookup。
- `vllm_ascend/distributed/lwd_data_plane/lwd_payload_scrambler.py`
  - 非密码学 XOR 混淆。
- `docs/cloud-edge/model_support_lists.md`
  - 当前 LWD 模型支持列表。

### A.3 集中式 vLLM

- `vllm/sampling_params.py`
  - `serialized_grammar_handle`；
  - mixed capability hard rejects；
  - mixed validation before native source parsing；
  - verify/update ordering。
- `vllm/v1/structured_output/backend_types.py`
  - `StructuredOutputOptions.SERIALIZED_GRAMMAR`。
- `vllm/v1/structured_output/request.py`
  - handle 到 prepared key 的直接映射。
- `vllm/v1/structured_output/backend_xgrammar.py`
  - mixed tokenizer identity；
  - prepared-only request；
  - process/direct modes；
  - exact stop binding；
  - request-local matcher。
- `vllm/v1/structured_output/backend_guidance.py`
  - `lgram_` prefix；
  - `MixedLLGuidanceCompiler.create_matcher`；
  - `Scheme3GuidanceGrammar`；
  - `terminated=True` 仅在已接受 token 含 backend EOS 时设置；`is_stopped()` 本身不等于 request finish；
  - 当前无 forced/direct token extraction、matcher consume/accepted-count 的 sampler-bypass API；
  - matcher error fail closed。
- `vllm/v1/structured_output/__init__.py`
  - mixed backend lock；
  - wait deadline；
  - `is_terminated()` row 当前填 full mask，不因 grammar terminated 自动 finish；
  - no runtime fallback。
- `vllm/v1/worker/gpu/sample/batch_shard.py`
  - `use_xgrammar_apply` field-drop regression risk。
- `SCHEME3_DEMO.md`
  - native base、fork 边界、未验证项和命名说明。

### A.4 mixed-tokenizer

- `src/mixed_tokenizer/grammar_build.py`
  - trusted XGrammar builder、semantic gate、auto fallback、immutable mgram publication；
  - frozen `grammar_profile.json` 包含 `tokenizer_artifact_sha256`/layout/TokenizerInfo，mgram grammar payload 通过 `profile_sha256` 间接绑定。
- `src/mixed_tokenizer/grammar_ir.py`
  - XGrammar commit、serializer v16、limits、frozen-layout translation。
- `src/mixed_tokenizer/grammar_runtime.py`
  - mgram registry、path/digest/profile validation、LRU、compiler；
  - `_load_profile()` 校验 profile 的 `tokenizer_artifact_sha256 == mixed.artifact_digest`。
- `src/mixed_tokenizer/llguidance_build.py`
  - trusted lgram builder、direct-tail limits、immutable prepared-byte publication。
- `src/mixed_tokenizer/lgram_runtime.py`
  - process-bound snapshot registry、request-local matcher compiler。
- `src/mixed_tokenizer/process_runtime.py`
  - process supervisor、limits、fencing、worker lifecycle。
- `src/mixed_tokenizer/native_worker.py`
  - isolated XGrammar/Guidance worker and parent-death watchdog。
- `src/mixed_tokenizer/runtime.py`
  - `validate_mixed_engine_terminal_ids()` and terminal binding。
- `src/mixed_tokenizer/profiles.py`
  - pinned profile identities and vocabulary widths。
- `src/mixed_tokenizer/p5_text.py`
  - nine aliases and P5 matrix contract。
- `src/mixed_tokenizer/vllm_plugin.py`
  - mixed tokenizer/renderer/reasoner/tool-parser registration。
- `src/mixed_tokenizer/distribution_auth.py`
  - Ed25519 release manifest、trust store、anti-rollback state。
- `docs/eight_features/ACCEPTANCE_MATRIX.md`
  - S0–S6/P0–P5 status。
- `docs/eight_features/nine_model/P0_REPORT.md`
  - 九 profile 原生模态、CPU 多模态审计、processor/download gaps；不是 LWD/P4 验收。
- `docs/eight_features/nine_model/P2_REPORT.md`
  - nine-profile scoped evidence。
- `docs/eight_features/nine_model/P3_REPORT.md`
  - LLGuidance direct-tail and Qwen3.8 scoped evidence。
- `docs/eight_features/S5_REPORT.md`
  - centralized speculative support and limitations。
- `docs/future_edge_cloud_cache.md`
  - future-only edge/cloud cache design。

### A.5 XGrammar

- `python/xgrammar/compiler.py`
  - `prepare_byte_grammar`；
  - `compile_optimized_byte_grammar`；
  - `inspect_compilation`；
  - `get_byte_cache_stats`。
- `cpp/byte_compilation_plan.h`
  - current plan schema、UTF-8-start、rule-call、stack-observer sidecars。
- `SCHEME3_DEMO.md`
  - pinned base、experimental restrictions、evidence limits。

### A.6 LLGuidance

- `python_ext/src/scheme3.rs`
  - trusted prepare、canonical-free `LLScheme3Env`、matcher creation；`matcher_from_env()` 先调用 `PreparedMixedGrammar::import_deployment_json()`，因此 Python `create_matcher()` 会进入 Rust 完整 import 路径。
- `parser/src/scheme3.rs`
  - byte conjugation、forced suffix/native semantics、prepared grammar、slicer extra lexemes。
- `parser/src/scheme3/wire.rs`
  - internal wire v2、strict fields、limits、names/warnings、import/export。
- `scheme3/src/deployment.rs`
  - deployment envelope、typed payload digest、binding、import/export、deployed matcher/constraint。
- `scheme3/src/json.rs`
  - strict duplicate-key parsing、排序-key `canonical_json`；后者由 `artifact.rs` 用于 mixed deployment artifact digest，不用于 lgram deployment `payload_sha256`。
- `scheme3/src/artifact.rs`
  - trusted binding、native semantics、prepare、direct-tail behavior、request-local matcher。
- `scheme3/tests/real_artifacts.rs`
  - real artifact tamper/binding/ABI/fail-closed tests。
- `reports/prepared-wire-stage4-validation.md`
  - stage4 `NOT_PASSED` and production rollout restriction。
- `reports/prepared-wire-project-handoff.md`
  - full regression status and environment limitations。

---

## 附录 B：推荐最小 wire 合同

### B.1 `LwdMixedConstraint`

```text
v       = 1
backend = "xgrammar" | "guidance"
handle  = "mgram_<64 lowercase hex>" | "lgram_<64 lowercase hex>"
```

canonical JSON 只允许上述三个字段；`v` 必须是整数 `1`，key 顺序固定为 `backend`、`handle`、`v`。

### B.2 artifact offer

```text
handle
backend
handle_digest
transport_sha256?
profile_id
mixed_tokenizer_artifact_sha256
artifact_format
backend_abi
size_bytes
artifact_store_id
artifact_store_epoch
offer_id
offer_attempt           # 每次 re-offer 新 offer_id，并单调递增
```

### B.3 artifact ready

```text
offer_id
offer_attempt           # 必须回显 offer
handle
backend
cloud_id
dp_idx
boot_id
profile_id
mixed_tokenizer_artifact_sha256
handle_digest
transport_sha256?
backend_abi
readiness               # ARTIFACT_READY | MATCHER_WARM；PREFLIGHT_OK 不发送
artifact_store_id
artifact_store_epoch
```

`LwdArtifactRejectNotify` 同样必须回显 `offer_id`/`offer_attempt`；`LwdArtifactFetchRequest` 还要携带同一 offer 内的 `fetch_attempt`。superseded attempt 的迟到响应一律丢弃。

### B.4 request error

```text
request_id
prefix_nonce?          # pre-ADD 错误可能尚无 nonce；ADD 后错误必须提供
handle?                # 非约束请求错误可为空
stage
error_code
retryable
sanitized_detail
terminal                # request-ending error；不得再发送正常 finish
```

ADD 后错误由该消息携带稳定错误码；现有 `LwdC2eNotify` 只负责 `FinishReason.ERROR`/数据面清理，不扩展成第二套错误 schema。

### B.5 cloud capability

```text
message_version
link_version
mixed_protocol_version
backend
backend_abi
profile_id
profile_sha256
mixed_tokenizer_artifact_sha256
model_vocab_size
terminal_policy
process_isolation
bitmask_apply_mode
rule_cache_enabled
rank_domain              # raw-logit-v1 | unsupported；生产请求仅接受 raw-logit-v1
speculative_rollback
max_artifact_bytes
artifact_store_id
artifact_store_epoch
boot_id
```

### B.6 v6 `LwdC2eNotify` 可选扩展

```text
replay_digests?          # 与 req_ids/prefix_nonces 逐 row 对齐；64 lowercase hex
```

该字段只承载 §8.6 的 canonical replay digest，不携带 Token ID，也不替代 `top_id_ths` rank。

---

## 附录 C：实施优先级

### C.0 准入前置：raw-rank P0

1. 对每个实际启用的 runner，修复/证明 raw-rank capture 不被 sampler/penalty/logit processor 原地写入；MRV2 DP 必须先修复已确认的 mutable-reference 缺陷；
2. 完成对应 runner 的 penalty、NaN、TP/lmhead-TP 与 stable tie 测试；
3. 只有该 DP 的上述项通过后才能声明 `rank_domain=raw-logit-v1`；此前必须声明 `unsupported`，edge 不得向该 DP 路由任何使用生产 DOWN rank/replay 的请求（constrained 与 unconstrained 均禁止，仅允许 capability probe/显式诊断旁路）。

### C.1 第一阶段：安全边界和协议骨架

1. v6/v2 wire；
2. strict handle/backend codec；
3. artifact offer/ready/reject/fetch；
4. `handle_digest`/`transport_sha256`、`mixed_tokenizer_artifact_sha256`、store ID/epoch，以及 fresh `offer_id`/`offer_attempt`/`fetch_attempt` correlation；
5. `PREFLIGHT_OK` 内部状态与 `ARTIFACT_READY` 路由门；
6. offer/fetch/readiness deadline、有界 retry 和 `TIMED_OUT` 状态；
7. cloud startup capability probe；
8. explicit backend/profile/ABI capability；
9. edge handle/reasoning sidecar；
10. picker readiness；
11. Phase 1 handle text/numeric stop rejection；
12. request error/partial-output policy；
13. complete-original-document wire audit，以及允许明文名称/片段清单。

### C.2 第二阶段：双后端 runtime

1. port `SERIALIZED_GRAMMAR`；
2. port `mgram` runtime；
3. port `lgram` runtime；
4. full runtime import/compile readiness canary；
5. exact terminal binding；
6. backend lock；
7. direct/process-isolation modes；
8. lgram ABI/digest hardening；
9. bitmask shape/padding/legal-token precheck，以及 EOS_ACCEPTED/stopped-before-EOS/finish 状态合同；
10. XGrammar rule-cache-off policy。

### C.3 第三阶段：LWD 正确性

1. grammar/prefill/refill 下的 raw-rank regression；
2. cross-device/TP raw-rank replay matrix；
3. `[待实现/条件项]` 仅当未来另行批准 forced/direct sampler-bypass API 时，才实现其 raw-rank replay；Phase 1 不启用该 bypass；
4. speculative rollback/replay；
5. edge final original-constraint validation；
6. multimodal and reasoning preservation；
7. cloud restart/store ID/epoch/re-offer；
8. post-output error partial-output policy；
9. canonical replay digest layout 与 aligned v6 C2E field。

### C.4 第四阶段：模型和部署验收

1. 九 profile；
2. 六多模态 profile 及 §9.1 的逐 profile image/video 边界；
3. P5 matrix；
4. NPU/910B3/27B evidence；
5. real MTP；
6. performance/capacity；
7. security review；
8. production rollout approval。

在上述阶段完成前，本方案应被称为“prefill-only 边云协同的混淆约束解码目标设计”，而不是已部署能力。
