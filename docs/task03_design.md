# T03 方案3集中式实现说明

本轮在 `demo/scheme3` 上独立实现已确认的 R3 路线：原生语义前端 → 原生优化 Grammar 序列化 → 字节转译 → 反序列化 → 原生词表缓存重建。没有使用方案3.1的代码、制品或验证结果。制品校验优化已提交 `05cb99a44d89eebbd1a18a6e9b5007cb2cc78ea5`，V2多线程已提交 `6d50d84993358b716e098b352509a751ddd3e545`。当前V3原生跨规则缓存适配已通过用户检查，随本次T03检查点提交；明确不推送。设计及证据见 [跨规则缓存增补](task03_rule_cache.md)；T04尚未启动。

## 一致性目标

混淆前后文件内容不会完全相同。普通字节按照同一双射替换；状态、规则引用、Token ID、原词表次序和原 trie 保持对应。比较的是实际缓存各字段、编译分支事件、相同 ID 历史下的全部 248320 位合法 token 位图，以及 accept、完成、终止和回滚结果。混淆侧必须独立重新构建缓存，不能复制原生 CompiledGrammar 或位图。

原生 XGrammar 的语义缺陷也属于兼容对照的一部分。报告分开记录 COMPAT（与固定原生版本一致）、SEMANTIC（独立约束语义判定）和 GUARD（正常入口拒绝）。诊断用例的 A=B 不代表业务可以使用这些 schema。

## 模块和数据流

可信准备程序读取原 tokenizer、原 schema 和私有字节表。它先检查原生前端支持范围，再调用 `prepare_byte_grammar`。该接口运行原生语义优化，导出数值 byte-FSM 和编译所需的候选顺序与 lookahead 查询结果。Python 转译器替换所有 byte 边集合，清除源规则名和源 AST 的文本负载，同步转译辅助查询图。共享 profile 保存混淆 TokenizerInfo；每 schema 生成一个带内容摘要的不可变句柄。

在线 vLLM 启动时仍加载 T02 的混淆 tokenizer 与相同 tiny 权重。请求将混淆 prompt 送入标准 `/v1/completions`，通过 `structured_outputs.serialized_grammar_handle` 引用预先注册的混淆 Grammar。入口校验句柄与 profile，后台编译任务调用专用 XGrammar 入口。该入口直接消费已优化字节图，实际构建原生分类缓存。vLLM 随后使用原有 `XgrammarGrammar` 和 `GrammarMatcher`，继续由原生调度、位图应用和采样流程执行推理。

可信准备与在线服务在当前 Demo 中位于同一台机器的不同目录和进程边界。在线运行模块不导入原 schema、不加载映射表，也不读取参考缓存。后续边云拆分可迁移可信准备阶段；本轮没有实现远程上传、制品分发或多会话 profile 热切换。

| 模块或补丁 | 接口与功能 | 修改目的 |
|---|---|---|
| `grammar_build.py` | `build_profile`、`build_grammar` 与 CLI | 固定原生前端选项、绑定 tokenizer/profile、生成不可变混淆制品和可信侧测量文件 |
| `grammar_ir.py` | `translate_tokenizer_info`、`translate_optimized_grammar`、`translate_compilation_plan` | 按字段类型转译字节，保留原 ID 排序与 trie；校验可证明的正规语言子集 |
| `grammar_gate.py` | `semantic_gate` | 按结构拒绝已知原生语义缺陷族；不会修复原生行为后再冒充兼容 |
| `grammar_runtime.py` | `validate_mixed_handle`、`MixedGrammarCompiler.compile_handle` | 运行时绑定、完整性及能力校验；实际重建缓存；仅复用完成的编译上下文 |
| `service_guard.py` | `validate_completion_request` | 只开放 opaque handle，拒绝混淆服务上的原文 schema、普通 ID 输入绕过和未适配参数 |
| vLLM `sampling_params.py` | `StructuredOutputsParams.serialized_grammar_handle` | 与原 schema 参数互斥并及早拒绝不支持能力 |
| vLLM `backend_types.py`、`request.py` | 新类型与请求键 | 把句柄接入原生结构化请求生命周期 |
| vLLM `backend_xgrammar.py` | 混淆分支、原生参考模式 | 选择外部编译模块；保持原生 Matcher 和停止控制；普通非混淆默认路径保留原选项 |
| XGrammar 累计九文件补丁 | 三个编译接口、一个统计接口、四处适配及规则缓存 | 绕过再次优化，恢复原候选事件、ASCII 判定与 lookahead 观察行为 |

vLLM 的 scheduler、model runner、sampler、模型 forward 和权重未因 Grammar 功能修改。T02 的 CPU slot-mapping 平台补丁继续单独保留，不计入四个 vLLM Grammar 接入文件。真实 E2E 的源码清单与校验值用于确认最终实际运行版本。

## 四处编译适配及必要性

**直接导入优化图。** 混淆后的数值 byte-FSM 已经是允许语言的等价表示。如果重新运行 Unicode 优化、转成 EBNF 文本再解析，字节 0xFF 或断开的 UTF-8 字节会被当成新的字符语义。专用入口跳过 optimizer、ToString 和文本重解析，直接进入缓存构建。源 AST 槽位用空 Sequence 清理，但保留槽位编号、规则引用与 nullable 信息；普通字节匹配使用已存在的 FSM。

**保留原候选次序和区间。** 以 `[a-c]` 为例，P4 将 a、b、c 分别映射为 1、200、2，集合像是 `[1,2]` 与 `[200,200]`，不能只映射区间端点。转译器按原边组展开区间；不能跨原边组全局排序。混淆 TokenizerInfo 同时保留原 sorted IDs 和 trie。原来的字节二分查找对这个非字典序数组失效，因此编译器必须使用可信准备阶段生成的原 candidate intervals，包括空区间及原 possible_token_num。998、999、1000 三个阈值用例用于检查分类策略分支，单看最终位图可能看不出遗漏。

**转译 ASCII 判定。** 对 `a*`，若 a 与 0xFF 互换，原本满足 ASCII 快速处理条件的 token 会变成非 ASCII 字节。继续使用 `byte < 128` 会改变原分支。编译器改用 π({0…127}) 集合判定，保持原快速接受和回退事件；该集合与完整双射表作用不同，在线没有通用逆置换接口。

**保留原 lookahead 查询结果。** 原生编译器会按指定后缀顺序调用 lookahead helper，并在首次完成时停止。仅翻译字符集合不能保留这个 helper 的全部观察结果及原生 Unicode 缺陷。准备阶段针对本词表可能查询的有限后缀构建 observer，记录每次字节 advance 的成功与 completed 状态；映射其边标签后，缓存构建重放相同结果。缺失查询不是普通不匹配，而是制品错误并拒绝。`aaab` 的倒序后缀见证用于验证顺序和首次完成条件。

这四处修改没有复制最终 accepted/rejected/uncertain 缓存。候选侧仍读取混淆 token 字节、混淆 FSM 和同步转译的计划，自行生成实际 CompiledGrammar。

## 制品和生命周期

共享 `grammar_profile.json` 包含混淆 TokenizerInfo、原布局摘要、tokenizer 制品摘要、固定 backend commit、序列化版本和编译选项。每 schema 文件为 `mgram_<SHA256>.json`，包含混淆优化 Grammar、转译后的构建计划和能力声明；句柄摘要覆盖完整 payload。SHA256 用于完整性与一致绑定，不是签名，也不能抵御能同时替换制品及其信任根的攻击者。

profile 在一个服务实例内冻结。T03 校验优化增补将默认模式改为首次导入后复用不可变内存快照：每次请求检查固定实例身份和句柄，编译结果命中不重新读取或解析制品。制品快照和完整编译上下文各有最多八项 LRU；它们与XGrammar规则状态缓存不同。V3仅在完整句柄未命中时查询规则状态缓存，每请求仍创建独立Matcher。新profile需要新的服务实例，当前不支持在线换表。

`MIXED_GRAMMAR_DEBUG_VALIDATION=1` 恢复每次读盘、全词表逐 ID 字节交叉核对及 Python 深层计划诊断，默认关闭，且在实例首次加载时冻结。默认模式已加载文件被修改或删除时继续使用原快照；首次导入、淘汰后重新导入与新服务仍检查内容摘要和版本绑定。最低结构条件、能力门禁及原生 `ValidateAndIndex` 保留。设计、条件化证明、测试规格及实测结果见 [制品校验优化增补](task03_validation_optimization.md)。该已确认检查点未开放多线程或原生跨规则缓存；当前多线程的新增合同另见 [多线程编译增补](task03_multithreading.md)。

`TokenizerInfo.stop_token_ids` 保留 `{248046}`；模型与 engine 的停止集合保留 `{248044,248046}`。HF special 标志、XGrammar special 分类和模型 padding 不能混为一谈。完整 HF TokenizerInfo 的末尾 padding 项可以是空字节，并保持原 special 分类；不裁剪这些项，也不为它们创建普通 token 边。

## 一般 FSM 与扩展边界

字节图可以有任意长度的循环，不按长度展开，也不把无限语言改成有限枚举。原生优化器可能保留实现 Kleene star 的尾递归规则；本实现允许右线性递归分量，要求递归调用后仅有 epsilon 到结束状态。非尾递归、递归 repeat、token/EOS/tag 类型边及规则预算、capture、lazy、temperature 等路径明确拒绝，不声称已完成非 FSM 证明。

当前固定XGrammar v0.2.8 / v16，紧凑JSON空白及字段顺序选项固定。一个Grammar的状态任务允许1–8线程，默认8；同一编译器实例内的多schema冷编译仍由Python锁串行。V3为混淆输入增加最终规则状态结果的精确键缓存，不支持原生basic结果跨不同lookahead的二次适配。其他后端、任意前端选项、递归JSON、工具语法与跨模型适配均未因此获得支持。

目标模型 tokenizer 与 ID 使用完整固定资产，真实 E2E 使用一层固定随机权重 tiny。它验证系统连接及实际采样约束，不能验证 27B 的语义能力或 910B 性能。普通正文从第一枚生成 token 开始约束；thinking 分段控制、多模态服务链、MTP、其他投机解码与设备异步调度未在本轮宣称通过。详细限制与优先顺序见测试报告。

## T03 多线程增补

`MIXED_GRAMMAR_MAX_THREADS` 是服务资源参数，首次加载时冻结，取值为 1–8、默认 8。profile/handle 中已有 `max_threads=1` 继续表示可信准备参考合同，内容摘要不变；在线编译器使用独立资源参数，`cache_enabled=False` 仍固定。仅扩展三个专用入口的线程门禁，并在原生结果合并锁内发布诊断 trace；不改四处字节适配、Matcher、vLLM 调度/采样、模型或权重。新设计、异常恢复证明、测试规格和性能结果见 [多线程编译增补](task03_multithreading.md)。

以上为V2冻结合同。V3只对在线`compile_optimized_byte_grammar`开放规则缓存，可信`prepare_byte_grammar`及测试`inspect_compilation`仍关闭规则缓存；旧制品canonical `1/False`不变。服务默认`MIXED_GRAMMAR_RULE_CACHE=0`，显式设1开启；总预算`MIXED_GRAMMAR_CACHE_LIMIT_BYTES=67108864`，可选统计`MIXED_GRAMMAR_CACHE_DIAGNOSTICS=0`。本机大图8线程未见缓存收益，因此保持较低默认开销，不代表所有负载关闭都最优。

## T03 跨规则缓存增补

缓存键包含局部编号后的当前规则转引闭包、当前state/root角色、interval/count、πASCII及完整observer；固定compiler绑定TI/原顺序/trie。全键内容相等才命中，散列仅定位桶。它不包含完整Grammar摘要，因此不同请求中实际保留的相同规则状态可以复用；未命中仍按V2路径独立计算。

编译在全部worker与Join成功后发布新条目；验证或worker失败不写入本次miss。缓存容量淘汰、关闭缓存及不同线程数不得改变最终分类与Matcher行为。命中无需再次执行candidate/observer计算，所以运行事件数量不要求与cache-off相同。设计、反例、证明前提、异常边界、RC01–RC10及执行结果统一见 [跨规则缓存增补](task03_rule_cache.md)。
