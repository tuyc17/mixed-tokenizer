# 同配置实际编译与未证明范围诊断

本轮把“此前没有完成一致性证明”与“实际编译不一致”分开处理。已有生产模式保持默认关闭实验开关；实验模式允许此前因能力范围而拒绝的输入进入真实原生编译，并比较原生与混淆产物。编译失败、缓存不同或 Matcher 行为不同都保留为结果，不能用入口拒绝替代编译比较，也不能把成功返回 CompiledGrammar 当成一致性通过。

本文说明实现和测试合同。完整用例矩阵的最终统计、失败定位和复现记录以本轮实际结果文件为准，不在结果返回前填写通过数。

## 1. JSON 空白参数对齐

原生 vLLM 的 `disable_any_whitespace=False` 对应 XGrammar 的 `any_whitespace=True, separators=None`；`disable_any_whitespace=True` 对应 `any_whitespace=False, separators=(",", ":")`。只对齐 schema 文本而忽略这组参数，会比较两个不同的允许语言。例如 `{"a":1}` 与 `{"a": 1}` 在是否允许额外空白的文法下可能得到不同判定，不能归因于字节置换。

`src/mixed_tokenizer/grammar_options.py` 统一解析语义前端参数，并提供 `frontend_options_from_vllm`。JSON 参数包括 `any_whitespace`、`indent`、`separators`、`strict_mode`、`max_whitespace_cnt` 和 `any_order`；未知参数与类型错误明确拒绝。非 JSON 前端不默默接受无效 JSON 参数。

为兼容旧 Python 调用，`build_grammar(..., frontend_options=None)` 保留旧紧凑 JSON 配置：`any_whitespace=False, separators=[",", ":"]`。Python API 显式传入空对象 `{}` 则选择原生 JSON 默认值：`any_whitespace=True, separators=None`。

CLI 已独立对齐原生 vLLM：JSON 输入未传 `--frontend-options` 时，使用 `frontend_options_from_vllm(args.disable_any_whitespace)`。因此 CLI 默认是 `any_whitespace=True, separators=None`；显式加 `--disable-any-whitespace` 才切换为紧凑配置。`--frontend-options` 与 `--disable-any-whitespace` 不能同时使用。历史兼容的 `None` 只描述 Python API，不能套用到当前 CLI。本轮同配置测试必须记录最终生效参数。

新制品增加 `frontend_options={"source_kind": ..., "options": ...}`，与整个 payload 一起计算内容摘要。同一 schema 使用不同语义参数会产生不同句柄；运行时改变服务参数不能修改已生成 Grammar 的允许语言。旧制品没有该字段时仍按原内容导入，不重新推导或替换其文法。

## 2. 实验开关与隔离

| 层次 | 接口 | 行为 |
|---|---|---|
| 可信制品生成 | `build_grammar(..., experimental_unproven=True)`；CLI `--experimental-unproven` | 保留原规则元数据和 ID 域控制边，放行尚未证明的递归及语义特性范围 |
| 原生准备 | `prepare_byte_grammar(..., experimental_unproven=True)` | 仍执行真实优化器和 Plan 构建；仅放行能力范围门禁 |
| 原生候选编译 | `compile_optimized_byte_grammar(..., experimental_unproven=True)` | 实际构建缓存，保留结构及 Plan/TI 一致性检查 |
| 编译诊断 | `inspect_compilation(..., experimental_unproven=True)` | byte-plan 路径允许实验范围；不带 Plan 的原生参考路径不改变 |
| 服务配置 | 启动前设置 `MIXED_GRAMMAR_EXPERIMENTAL_UNPROVEN=1` | 导入显式标记的实验制品；默认值 `0` 保持生产门禁 |

实验模式不等于原有 `diagnostic_only`。后者用于离线已知缺陷诊断，在线仍拒绝；两个标记不能在同次制品生成中混用。实验制品使用独立的 `experimental-unproven-v1` 能力标识，并把 `experimental_unproven=True`、风险记录及语义前端参数纳入内容摘要。

严格模式与实验模式使用不同的 tokenizer 私有 registry，各自保存快照；每个编译器实例还有独立的 CompiledGrammar LRU。严格模式不得复用实验导入形成的快照或编译结果。通过环境配置创建的 registry 保存首次实验模式值，后续实例绑定检查发现环境值变化会拒绝，要求创建新服务。显式指定 Python 布尔参数的离线实例不依赖该环境选择，允许测试在同一 tokenizer 上分别建立严格和实验实例。服务环境必须在启动前配置，不提供运行中切换能力。

实验模式要求 `MIXED_GRAMMAR_RULE_CACHE=0`，并在原生入口再次检查 `cache_enabled=False`。既有 V3 精确规则键只针对已证明范围设计，未覆盖新引入的预算、capture、TagDispatch 等所有语义输入；继续启用该缓存可能错误复用结果。本轮通过实际独立计算比较，不把关闭规则缓存描述为已经适配这些新键。

完整 CompiledGrammar LRU 与原生跨规则缓存不同：前者按包含实验标记和前端参数的不可变完整句柄复用，在同一实例内仍可使用。每个请求创建独立 Matcher。

## 3. 放行范围与保留检查

放行的范围检查包括：非尾递归与递归 repeat、显式 Token/ExcludeToken 和 EOS 边、规则预算、capture、lazy、temperature，以及 TagDispatch/suffix 元数据。放行仅表示允许真实尝试，不表示这些特性已经实现字节置换一致性。

下列检查继续保留：

- 固定格式及序列化版本、优化图存在性、规则和状态引用边界。
- 已知边类型、字节区间范围、辅助数组和 token ID 合法性；不识别的边不被删除。
- TokenizerInfo 的词表宽度、原 ID 排序和 trie 绑定。
- Plan 的状态覆盖、区间顺序与计数、128 个不同 ASCII 映射字节。
- observer 的覆盖、树结构、完成状态、边目标与查询域；节点和输入大小预算。
- profile、内容摘要、能力标识与实例身份绑定。

Token-only 状态是一个必要的结构例外：它可以只有 ID 域控制边，没有任何字节候选。因此实验模式允许该状态的 `ranges=[]` 且 `possible_token_num=0`；如果状态实际包含字节边，缺失候选区间仍拒绝。实现不凭空增加区间、不把 Token 边改成普通字节边。

F13/F14 是已知缺陷的保守特征族，不能推出族内每个 schema 都有相同缺陷。严格模式继续原门禁。实验模式记录族风险，使非具体反例也能进入实际比较；已知具体反例应单独保留，并实际展示失败或不一致，不能因改为风险记录就升级为通过。资源耗尽和不合法输入不作为可忽略的族警告。F15 等原生前端确定丢失约束的组合继续拒绝；拒绝记录与成功编译比较的分母分开。

## 4. 本轮没有补齐的语义路径

### AST 清理

既有转译器将 AST 槽位清为空 Sequence，并把规则名改成编号；普通字节匹配依赖保留的优化 FSM。实验模式仍采用这一过程，不暗中换成另一套完整 AST 转译算法。

XGrammar 的部分新特性仍读取 AST 类型或内容，例如 TagDispatch 编译优化、某些快速处理路径与运行时规则处理。因此，虽然 FSM 的字节边做了等价置换，删除 AST 内容仍可能导致优化缺失、状态分类变化或实际 Matcher 差异。必须比较最终缓存和逐步运行行为；不能只验证“FSM 边看起来对应”或“编译没有抛错”。

源码定位如下，当前仅用于分析实际反例的因果链，不预先判定某个用例失败：

| 消费位置 | AST 清理改变的输入 | 应核对的实际现象 |
|---|---|---|
| `GrammarCompilerSub::TagDispatchOptimization`，`cpp/grammar_compiler.cc:1431` | 原规则 body 为 TagDispatch 时读取 trigger/excludes 构建专用接受位图；清为空 Sequence 后跳过此过程 | 最终状态分类缓存是否仍一致；不能只把少一次优化视为功能错误 |
| `GrammarMatcherForTokenMaskCache::GetSpeculativeCalculation`，`cpp/grammar_compiler.cc:480`，及 `:597` 的分支 | TagDispatch 身份决定专用快速处理与普通自循环处理的选择 | 诊断事件、accepted/rejected/uncertain 分类，以及相同历史下运行 mask |
| `EarleyParser::CompletionConsumedMarker`，`cpp/earley_parser.cc:28` | TagDispatch 根据 FSM 出边判断标记是否被消耗；普通类型直接返回 true | 带 suffix/stop capture 时隐藏字节范围、捕获内容和停止状态；普通 mask 相等不能代替捕获校验 |

lazy 的布尔标记仍被保留；例如 `GetSpeculativeCalculation` 会直接依据 `rule.is_lazy` 关闭贪婪快速处理。不能仅因 AST 被清理就断言所有 lazy 或所有非 FSM 文法失效，需定位它们实际依赖的数据和观测差异。

### Unicode 字符预算

原生 `TokenizerInfo.deserialize_json` 会重建字符统计，按字节是否属于 UTF-8 continuation byte 计数。任意字节置换可能把原 ASCII 字节映射到 `0x80..0xBF`，或反向映射，从而改变字符计数。原 `max_chars` 数值原样保留，并不能保证预算行为保持一致。

字符统计存在两条计算路径，不能只审查 TokenizerInfo：

1. `cpp/tokenizer_info.cc:359` 的 `BuildTokenCharData` 按 `(byte & 0xC0) != 0x80` 生成每 token 字符数和最大字符数。`cpp/grammar_matcher.cc:1743` 的预算边界位图处理使用这些数组，`:1907` 根据剩余字符预算决定是否进入该处理，原子 Token 回退也使用每 token 字符数。
2. `cpp/earley_parser.h:454` 的 `StartsUTF8Codepoint` 使用同一原字节谓词。`cpp/earley_parser.cc:394` 每次接受字节更新当前字符位置；`cpp/grammar_matcher.cc:1110` 的 `AdvanceWithCharacterBudget` 以及接受 token 时的计数也调用该谓词。规则截止位置和预算到期判断依赖这条在线状态。

例如把 ASCII `a` 映射为 `0x80` 时，这两个具体字节在原生谓词下分别计为 1 和 0；这是可以直接从代码推出的计数输入变化。它是否在某个完整用例中造成 mask、接受结果或预算回退差异，仍由实际测试决定。若将来为字符预算补适配，只恢复 TokenizerInfo 数组并不充分，还需保证在线字节累计和原子 Token 处理使用相同的原字符起始语义。本轮不实施该补适配。

本轮不改写原生字符统计算法，也不通过改动预算数值掩盖差异。测试应包含多字节 Unicode、ASCII 与 continuation byte 互换、同一 token 含多个字符等见证，并检查运行时预算到达边界前后的完整合法 token 位图及接受结果。

### 保留元数据不等于转译正确

Token ID 和 EOS 属于 ID 域，不做字节置换。规则预算、temperature 等标量保持原值。capture 名称、suffix/停止字符串、TagDispatch 触发信息可能有额外语义要求；只保留它们不能自动得到字节等价结论。实际差异应定位到具体字段或处理过程，另行提出最小适配，不在本轮顺带宣布全特性支持。

## 5. 一致性判定与测试规格

每个用例至少记录 schema/文法类型、生效前端参数、词表/profile、置换编号、线程数，以及原生和候选各阶段是否成功。原生侧使用原词表和普通原生编译过程；候选侧使用转译后的 Grammar/Plan/TI，通过实验入口独立构建缓存。不能复制原 CompiledGrammar、原分类缓存或原位图给候选侧。

| 测试项 | 应检查的结果 |
|---|---|
| 同配置 JSON 空白 | 原生与候选使用完全相同的 True/False、分隔符及其他前端参数；空白见证逐步 mask 与接受结果一致 |
| 默认门禁 | 未启用实验开关时，已有范围拒绝保持；旧 profile/handle 仍可加载 |
| 模式隔离 | 同一 tokenizer 的严格与实验 registry 不互相命中；严格编译器拒绝实验制品 |
| 环境冻结 | 环境驱动实例创建后修改实验开关，旧实例的绑定检查拒绝；显式布尔参数的独立离线实例仍按自己的模式运行 |
| 已验证 FSM 回归 | 实验开关关闭及打开时，既有合法用例的缓存和运行结果均与原生一致 |
| 未证明范围 | 递归、Token/ExcludeToken、预算、lazy、temperature、TagDispatch 等进入实际 prepare/compile；错误阶段与原因如实记录 |
| 真实分类缓存 | 比较 accepted/rejected/uncertain、存储形式和状态键；只消除无语义的序列化顺序差别 |
| Matcher 运行 | 相同 Token ID 历史下比较完整 mask、accept、完成、终止和回滚；涉及 capture/temperature 等时补比较对应可观察属性 |
| 确定性缺陷回归 | 保留已知反例；区分“与原生兼容但原生语义有错”和“候选与原生不同” |
| 非法制品 | 错误 σ/trie、状态覆盖、字节范围、observer 结构和 profile 绑定仍拒绝 |
| 实验缓存门禁 | cache-on 加实验开关必须在规则查询前拒绝，不能静默使用不充分缓存键 |

结果应区分“实际编译并比较通过”“实际产物或运行行为不一致”“原生/候选编译失败”“入口拒绝”和“超时或资源不足”。入口拒绝与超时均不计为一致性通过。只有有限测试通过，也不能推导该特性对任意 schema、词表和置换普遍正确。

本轮已完成 85 个同配置实际编译用例、170 组 profile 对照。65 个未证明范围主例中，60 例两种置换均一致，5 个字符预算用例存在实际 mask 反例。全部候选均进入实际编译，范围门禁阻断和实际编译失败均为 0。完整结果和证据审计见 [实测结果](task04_unproven_results.md)，不能把170组可序列化字段相同等同于全部运行时语义一致。原生接口的最小定向测试位于 `tests/test_task03_experimental_native.py`，它含未混淆优化图的比较，只证明放行路径实际可执行，不能替代混淆能力矩阵。

## 6. 最小运行方式

离线生成 JSON schema 制品时，CLI 默认使用原生空白语义，也可以显式给出前端选项文件以固定复现配置：

```json
{
  "any_whitespace": true,
  "indent": null,
  "separators": null,
  "strict_mode": true,
  "max_whitespace_cnt": null,
  "any_order": false
}
```

在既有 `python -m mixed_tokenizer.grammar_build grammar` 命令后加 `--experimental-unproven`；若使用上述文件，再加 `--frontend-options <文件>`。需要紧凑 JSON 时改用 `--disable-any-whitespace`，不要同时提供选项文件。source/profile/tokenizer 等参数仍按原复现指南指定。服务启动前设置：

```bash
export MIXED_GRAMMAR_EXPERIMENTAL_UNPROVEN=1
export MIXED_GRAMMAR_RULE_CACHE=0
export MIXED_GRAMMAR_MAX_THREADS=8
```

请求仍通过 `structured_outputs.serialized_grammar_handle` 引用新制品，不把实验开关放进未经绑定的用户请求字段。原生 Python 测试接口可明确使用：

```python
package = compiler.prepare_byte_grammar(grammar, experimental_unproven=True)
candidate = mixed_compiler.compile_optimized_byte_grammar(
    mixed_grammar, mixed_plan_json, experimental_unproven=True
)
```

编译器必须为 `cache_enabled=False`。补丁更新后先重建并安装 XGrammar，再启动新进程；运行中的旧动态库不会因磁盘文件变化自动替换。

## 7. 原生补丁与重放

固定上游仍为 `97787376faee5ed8466cfad57c99855e4ce2f6aa`，序列化版本仍为 `v16`。新的累计补丁为 `patches/xgrammar-0.2.8-scheme3-byte-grammar.patch`，共 9 个源码文件、70,266 bytes，SHA256 为 `f4f40d85693d94fc10591c6cb34e718e1848268be9a72a564f40d073aa6373a4`。与上游相比新增 1,256 行、删除 30 行，计数含注释及接口代码。

已部署 V3 的环境只应用 `patches/xgrammar-0.2.8-scheme3-unproven.patch`，共 6 个文件、22,784 bytes，新增 155 行、删除 49 行，SHA256 为 `6f1f93493e9092c9c1cd598c6834b8ce29558c21bc7e12e66d206f69a96a8526`。前置为本项目提交 `4b9b8076148c94ece0597e9fd2d6f3607739e932` 所含的 V3 累计补丁，其 SHA256 为 `a4bb28436f8e17f6ea6c67048d63f555d422a538c0e06ec54f498ab1684b8347`。新部署应用累计补丁，旧 V3 部署应用本轮增量，不能叠加两条安装路径。

两条路径均已在隔离目录使用固定上游的原始文件执行 `git apply --check`、实际应用，并核对最终 9 个文件 SHA 与本次 native 构建源码完全一致。重放证据为 `artifacts/t03/unproven/patch-verification/result.json`，补丁旁的 manifest 保存版本、前置补丁与文件摘要。实际加载动态库 SHA256 为 `10c533e85e171f25f83fa12f71ea23e4d68e341ca2a74723b979dc36e902dcb2`；旧动态库备份位于 `artifacts/t03/unproven/native-baseline/`。

## 8. 本轮实测对设计与证明的影响

字符预算的真实反例表明，仅对文法字节边与词表做双射转译，不足以覆盖所有原生语义状态。还需对字符起始谓词建立 `χπ(π(b))=χ(b)` 的对应关系，并同时用于TokenizerInfo派生数组、预算边界筛选及Earley逐字节推进和回滚。此适配尚未实施，不能沿用一般FSM证明直接宣称max_chars一致。见[字符预算反例](task04_unproven_character_budget.md)。

其他12类主集各5例的实际缓存及mask一致，只增加有限样本证据，不扩大既有已证明范围。XML01虽最终缓存和mask一致，但AST清理后TagDispatch编译优化未保留，12个状态的trace变化；功能一致与编译路径相同应分开判断。详见[XML编译路径](task04_unproven_xml_trace.md)。
