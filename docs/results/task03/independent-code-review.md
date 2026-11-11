# T03 方案 3 实现独立只读审查

本轮发现 **1 个已复现的语义准入问题**：离线前端绕过了 vLLM 原有 JSON Schema 不支持特性检查，导致正常制品路径可接收原生 vLLM 本会拒绝的 schema，并把不符合该 schema 的输出当作合法输出。已通知主代理修复。当前检查未发现四处字节编译适配在已准入功能内存在新的映射遗漏。

本次只读检查 `grammar_ir.py`、`grammar_runtime.py`、`grammar_build.py`、固定 XGrammar 补丁，以及必要的同版本 vLLM 调用点。没有读取方案 3.1；没有改动源文件、脚本、模型、部署制品或正在运行的服务。审查时源码 SHA 记录于 `independent-review-source-snapshot.json`。主代理随后修改时应以新测试结果关闭问题，不能把本记录当作已修复证明。

## R1：必须恢复 vLLM 原有 JSON Schema 拒绝合同（P1，已复现）

位置：审查快照 `src/mixed_tokenizer/grammar_build.py:138` 的 `validate_source_schema` 只拒绝 `pattern` 与长度约束组合；`source_grammar` 在第 126 行直接调用 XGrammar。正常 handle 路径不再经过原 `validate_xgrammar_grammar`，因此原入口的 `has_xgrammar_unsupported_json_features` 没有执行。

具体 schema：

```json
{"type":"array","items":{"type":"integer"},"uniqueItems":true}
```

非法输出：`[1,1]`。

实际结果：该 schema 通过当前 source gate、F13/F14 semantic gate 和 regular-IR 校验。使用实际 XGrammar 编译、257 项完整 byte 词表逐 token 检查，`[`、`1`、`,`、`1`、`]` 以及 EOS 共六步全部满足 `mask_permits=true` 与 `accept_token=true`。这不只是 `accept_string` 的宽松辅助路径。

原 vLLM `v1/structured_output/backend_xgrammar.py:337` 明确拒绝 array 的 `uniqueItems`、`contains`、`minContains`、`maxContains` 等组合。它还拒绝数值 `multipleOf`、不支持的 `format`、若干 propertyNames/patternProperties 组合与多分支 allOf。**F15 的 pattern/format+length 同样已被原 vLLM 拒绝；不能将其描述为 vLLM 原先未识别的新漏洞。** 本轮问题来自新增离线直接编译路径绕过原拒绝合同。

最小修正：离线正常产物路径调用固定版本的原生 vLLM unsupported-feature predicate，保留 F13/F14 检查和必要的 type 省略等保守增强；失败不能写 `semantic_gate="passed"` 的可服务制品。受控缺陷诊断独立记录，不向请求开放绕过。

复现（项目 prototype 根目录，使用已有 T03 环境）：

```bash
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
.venv-t03/bin/python artifacts/t03/probe_review_schema_admission.py
```

实际证据：`review_schema_admission_token_trace.json`。修复前记录为 `admitted_by_offline_gates=true`、`native_accepts_invalid=true`；修复后预期应在 source gate 拒绝，不能产生后续 token trace。附属探索 `review_schema_gate_witnesses.json` 中的 integer multipleOf 和 email 示例并未复现错误输出，**不把它们记作新语义缺陷**。

## 其他入口差异与部署边界

| 项目 | 审查结论 | 当前影响/建议 |
|---|---|---|
| regex NUL 预检 | 原 vLLM 显式预检；离线前端没有。已对子进程实际输入 `a + NUL + b`。 | 当前 XGrammar 自身抛 RuntimeError，未产生错误制品，故不列语义阻塞问题。可同步原入口预检，统一错误边界。证据 `review_regex_nul.json`。 |
| regex 编译超时 | 原 vLLM 使用 `compile_regex_with_timeout`；离线前端直接编译。 | 可信离线阶段仍可能因复杂 regex 长时间占用构建进程。建议恢复固定版本的超时策略；本轮未运行有意制造资源耗尽的输入。 |
| JSON 深度检查 | 原 vLLM 在语义前端之前调用 `check_json_nesting`。 | 离线构建应保留深度/大小边界；当前 IR 大小门禁发生在原生编译之后，不能限制前端构建成本。 |
| 实际库版本绑定 | payload 核对 `backend_commit` 与 `v16`；Python 运行时仅检查新增方法存在。 | 该声明不证明进程加载的动态库必然对应同一补丁。现阶段靠固定源码、补丁 SHA 和部署流程保证。建议交付记录实际动态库路径/摘要；后续可加 C++ ABI/构建标识接口。没有证据表明本次加载了错误库。 |
| 制品真实性 | SHA-256 绑定内容、profile、词表布局和选项；已防止改动后沿用旧 handle/LRU 命中。 | SHA 是完整性绑定，不是签名。安全性仍要求可信发布目录；不能声称重算 hash 的恶意发布者也无法伪造 `semantic_gate="passed"`。代码 docstring 已准确说明该边界。 |
| 跨字段语义验证 | 校验大量范围、结构与覆盖关系；不是重新编译原 schema 证明每个元数据。 | `allow_empty_rule_ids`、complete/per-rule repeat aux、observer 结果都必须来自可信构建。结构校验不能认证这些值与原 schema 语义一致。当前 translator 保留这些字段，未发现漏转译。 |

## 运行时实际依赖与字节一致性核对

`GrammarMatcher::Impl::AcceptToken` 首先检查词表范围、特殊 ID 和 override stop ID。普通 ID 从混淆 `TokenizerInfo.decoded_vocab` 取得 bytes，再逐字节调用 `Advance`。它不把采样 ID 转成 Unicode 原文，也不从清空后的 AST 重建普通规则。参考位置：`cpp/grammar_matcher.cc:1237`、`:1332`、`:1398`。

普通运行状态 `rule_id >= 0` 使用 `per_rule_fsms`；`rule_id == -1` 才会读取 AST sequence/字符类，它用于编译 lookahead helper。候选编译已改由有限 observer 回答该 helper 查询，因此 AST 槽位清为合法空 Sequence 并保留索引可行。与此同时以下字段不能随 AST 一同删除：

- rule ID、body_expr_id、lookahead_assertion_id、is_exact_lookahead，以及 per-rule 起终态；它们关联 parser state、cache 和 observer。
- `allow_empty_rule_ids`。Earley 初始化将其写入 nullable 标志，规则调用时用来跳过可空规则。
- `complete_fsm.edge_aux_data` 与 per-rule repeat 索引。**运行时 RepeatRef 从 complete_fsm 取 repeat 的 rule/min/max**（`earley_parser.cc:720`），不能只保留 per-rule aux。
- 固定 EOS/stop/special 分类。字节查表与控制 ID 角色不能互相替代。

当前代码的核对结果：

| 环节 | 结果 |
|---|---|
| 字节范围映射 | 将整集合的 π 像拆为连续片段，没有仅映射两个端点；仅在单个原 edge 内整理片段，保留不同 NFA edge 组顺序。 |
| 词表顺序/trie | 同时映射 decoded_vocab 与 sorted_decoded_vocab 的 bytes，保留原 ID 顺序和 trie 区间；没有用 RAW 构造重新排序。 |
| TokenizerInfo 反序列化 | 原生仅重建 ID→sorted index 与字符计数，不重建排序/trie（`tokenizer_info.cc:549`）。字符计数在任意 π 后会变化，但当前 char-budget 禁用，因此不进入一致性依赖路径；后续支持字符预算不能直接沿用结论。 |
| 完整/局部 FSM | complete_fsm 与所有 per-rule FSM 都转译；状态号、目标号、ε/rule/repeat 标记及辅助数据保持；物理边计数更新。 |
| AST 与元数据清理 | 清除全部源 AST 字节内容和规则名，保留表达式 ID；预算/capture/lazy/temperature/TagDispatch/Token 类路径在原生导出或外部能力检查拒绝。 |
| 四处编译适配 | 专用入口避开 optimizer；IntervalPlan 保留原候选区间与空区间；ASCII 判定替换为 π(ASCII)；lookahead 由有限 observer 保留原生实际查询结果。 |
| 规则递归 | byte 环保留；规则调用 SCC 内只允许后续仅 ε 到 final 的尾递归，保守拒非尾递归与递归 RepeatRef。它支持一般正则循环，不等于支持所有等价表示的 regular grammar 或任意 CFG。 |
| 编译后运行态 | 最终 CompiledGrammar 不依赖编译侧 observer 继续逐 token 工作；runtime 保留输入 context 是审计/生命周期管理，不是在线逆映射。 |
| stop 合同 | 编译时保留 tokenizer_eos；后端验证并把 generation_eos 传给 Matcher override。sampling_params 已提前拒 ignore_eos、min_tokens、自定义 stop 和可能冲突的采样/约束选项，避免仅在后端晚失败。 |
| 缓存/并发 | 当前实例锁串行化 compiler；max_threads=1/native cache disabled；LRU 按完整 handle 复用 CompiledGrammar，每请求创建独立 Matcher。命中前仍重新验证文件快照，未见跨请求共享可变 Matcher。 |

## 可以作出的结论与不能作出的结论

可以说：在固定源码/补丁、固定词表与 stop 合同、已准入 IR 范围和测试覆盖内，当前路线按原 ID 重建实际原生缓存，并保持已验证的 native mask/accept 行为。

不能说：`semantic_gate="passed"` 证明任意 JSON Schema 语义正确。F13/F14 门禁只检测登记的缺陷族；F15/原 vLLM unsupported-feature 检查也不是原生语义的完备认证。A=B 可能共同偏离独立语义 C；R1 就是实际例子。应继续分别呈现 COMPAT、SEMANTIC、GUARD，注明未覆盖特性与保守拒绝范围。

本报告未执行完整 T03 matrix 或端到端推理；它不能替代正在进行的 E2E 结果。只执行了小型实际 XGrammar 复现与源码路径审查，未改变运行中的 E2E 状态。

## 后续复核：R1 已关闭

主代理已在正常离线前端恢复固定 vLLM 的 `has_xgrammar_unsupported_json_features` 与 JSON nesting 检查，并对省略 type 的 pattern/format+length 组合保守拒绝；regex 也恢复 NUL 预检与原超时包装。

实际重新调用 `build_grammar(..., diagnostic_only=False)`：上述 uniqueItems schema 在加载模型、tokenizer 与 profile 之前即抛 `ValueError: schema contains features rejected by native vLLM XGrammar validation`，没有创建输出目录。原生诊断直接编译仍能复现 `[1,1]` 接受行为，没有为关闭问题而改变原后端或黄金语义。`test_task03_build_runtime.SourceAdmissionTests` 的三项方法全部通过。

关闭证据为 `review_R1_closure.json` 与 `review_R1_closure_tests.txt`。此前 witness 文件保留修复前结果，不覆盖历史。该关闭仅针对 R1，不改变本报告对“门禁不是任意 schema 语义认证”的限制说明。
