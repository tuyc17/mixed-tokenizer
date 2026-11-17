# 集中式Demo系统模块改动清单

最新字符预算修复新增独立模块2文件和XGrammar8文件；连同空白配置及实验编译增量，XGrammar当前累计14文件。vLLM没有新增修改。模块职责与证明见[字符预算修复](task04_char_budget_fix.md)，测试与发布见[本轮交付](CHAR_BUDGET_HANDOFF.md)。下段及T04性能数据保留历史阶段含义。

2026-11-16 用户确认 T04 性能优化并授权三个仓库的提交与发布，T04 实现已提交为 `695014e937988d3ab8d2e9a345a1b5c03fdb506c`，完整交付使用 `demo-t04-handoff`。发布目标和配套版本见 [T04 交付说明](T04_HANDOFF.md)，本轮生产增量仅在独立包 `bpe.py`、`grammar_runtime.py`；vLLM、XGrammar 没有新增修改，发布的是下述既有累计实现。方案3.1不在本次范围内。

T04-A已确认并提交为 `fa6a09498fd4bf6294622d7bd39d95556bd9744d`（`demo-t04a-length`）。该项修改独立包中的 `deployment.py`、`vllm_tokenizer.py`、`tiny_model.py`、`service.py`，使新tokenizer制品不含服务长度，模型位置上限及启动长度单独配置；旧v1只读兼容。实现及证据见[长度解耦增补](task04a_context_length.md)。

T04-B至T04-F仅增加测试、测量与文档，没有新增独立生产模块、vLLM或XGrammar修改，也没有CPU异步平台适配。B调用真实主机调度类进行受控时序模拟；C/D运行真实同步CPU服务；E测量编译、HTTP、资源与制品；F汇总证据。文件入口见[T04汇总](task04_summary.md)，已纳入优化前基线 `ee648c7ced3be2679b978ab4312fda2c31d4b505`。

后续性能优化在该基线上增加短段精确 BPE、有界结果缓存、规范化结果复用和冷热锁隔离。最终 219 项单元、180 条功能请求及 82 次生命周期调用按预期通过，验证仍限本地 CPU 和固定随机权重小模型。设计、等价论证、测试规格及性能代价分别见[输入优化](task04opt_input_design.md)、[冷导入与锁隔离](task04opt_grammar_design.md)和[时序归因](task04opt_trace_analysis.md)。

下文记录方案3集中式Demo的T01、T02、T03及V1校验优化、V2多线程、V3跨规则缓存。主要业务逻辑在独立Python包；vLLM业务源码改4个文件，另有1个本机CPU环境补丁；XGrammar当前累计改动14个源码文件，其中2个新增文件。边云缓存讨论仅记录，未加入运行时代码。

## 系统调用关系

```mermaid
flowchart LR
    A[可信输入处理与混淆] --> B[标准 completions API]
    B --> C[独立 tokenizer 插件]
    C --> D[vLLM 原生模型计算]
    E[可信 schema 前端] --> F[独立 Grammar 和 Plan 转译]
    F --> G[本地混淆制品与句柄]
    G --> H[vLLM 四文件接入]
    H --> I[独立 Grammar runtime]
    I --> J[XGrammar 字节编译适配与缓存]
    J --> K[原生 Matcher 与位图应用]
    K --> D
    D --> L[混淆输出与可信端还原]
```

“可信端”在当前Demo中是同机独立目录/处理边界，不表示已经完成远程边云部署。插件文件名中的`vllm_`不表示文件属于vLLM源码仓库。

## 独立模块

代码位于本仓库`src/mixed_tokenizer/`，通过`pyproject.toml`中的`vllm.general_plugins`注册`mixed_bytes`；离线程序、客户端、middleware和编译导入模块均独立维护。

| 文件 | 系统位置与功能 |
|---|---|
| `permutation.py` | 可信离线生成256字节双射、正向/逆向应用及绑定摘要 |
| `reference.py`、`bytelevel.py` | 校验固定模型原生资产，解读ByteLevel词表字节表示 |
| `build.py` | 将词项及BPE merge字节应用同一映射，保留Token ID和merge rank；分开导出运行制品与可信映射 |
| `bpe.py`、`runtime.py` | 混淆分段BPE和运行时tokenizer；编码保持原ID，解码返回混淆bytes，不导入逆表。T04优化在`bpe.py`增加1/2字节精确路径和实例内有界完整结果缓存，仍按原merge规则计算 |
| `codec.py` | JSON/base64无损表示、摘要、严格类型/结构校验及有界读取 |
| `frontend.py` | 可信模板、正规化、预切分、added/control识别、输入混淆；输出逆映射及跨token UTF-8还原 |
| `transport.py` | 混淆字节载体与显式输入envelope；普通分段在服务内BPE，控制事件保留ID |
| `deployment.py`、`service.py` | 离线生成可加载tokenizer/config和服务目录，检查启动输入并启动原生vLLM；当前启动器含本机CPU验证配置 |
| `vllm_plugin.py` | 注册独立tokenizer和renderer插件 |
| `vllm_tokenizer.py` | `MixedVllmTokenizer`适配vLLM tokenizer接口及worker加载，提供原ID和混淆输出字节载体 |
| `vllm_renderer.py` | 使用原生文本tokenization入口，拒绝未经验证的ID绕过路径 |
| `service_guard.py` | HTTP middleware能力门禁；限制当前支持的completions字段、混淆输入及Grammar句柄 |
| `client.py` | 构造混淆prompt请求，调用标准API并还原输出 |
| `grammar_build.py` | 可信原生schema前端，生成混淆TokenizerInfo共享profile及每schema的Grammar/Plan句柄制品；保留可信侧测量数据 |
| `grammar_ir.py` | 类型化转译TokenizerInfo、优化Grammar与Plan；保持原sorted ID/trie，按集合像转译字节范围并清理原文AST负载 |
| `grammar_gate.py` | 按实际结构拒绝已知原生语义缺陷族，区分兼容性与语义正确性 |
| `grammar_runtime.py` | `validate_mixed_handle`入口绑定、不可变制品快照、完整CompiledGrammar LRU、反序列化和专用编译接口；冻结线程/缓存/诊断配置。T04优化复用摘要计算中的规范化字符串，将LRU短锁与冷导入/冷构建锁分离 |
| `tiny_model.py` | 仅用于验证的固定随机权重单层小模型构造，保留完整目标词表和ID；不是正式权重改造 |
| `cli.py`、`__main__.py`、`__init__.py` | 独立包及命令行入口 |

V1主要在`grammar_runtime.py`实现默认最小校验、快照复用和默认关闭的debug校验；V2在该模块配置原生工作线程；V3在该模块配置规则缓存预算与可选统计。完整句柄命中直接返回，规则缓存只参与真正的新编译。测试、复现和性能脚本位于`tests/`及`scripts/`，不进入正常服务推理链路。

T04优化不改变制品格式、摘要算法、Token ID、编译输入或Matcher接口。BPE缓存仅复用同一不可变实例已成功计算的结果，返回新list；短段路径不以整词查表代替merge。Grammar加载保留严格解析、摘要、profile绑定和必要字段检查，只避免第二次规范化；冷构建仍串行，热上下文查询不再等待其他schema持有冷构建锁。缓存低命中和TPOT反向测量均保留在报告中，不承诺所有输入均加速。

## vLLM业务源码

固定版本v0.32.0、基线commit `5df63a7203cdb9328d824a27b682e77c7b9928be`。业务补丁为[grammar-handle补丁](../patches/vllm-0.32.0-scheme3-grammar-handle.patch)，配套manifest记录全部文件摘要。

| vLLM文件 | 修改内容 |
|---|---|
| `vllm/sampling_params.py` | 新增`StructuredOutputsParams.serialized_grammar_handle`；与其他schema参数互斥；验证后端、混淆tokenizer及当前能力限制 |
| `vllm/v1/structured_output/backend_types.py` | 新增`SERIALIZED_GRAMMAR`请求类型 |
| `vllm/v1/structured_output/request.py` | 将序列化Grammar句柄接入原生结构化请求键与生命周期 |
| `vllm/v1/structured_output/backend_xgrammar.py` | 选择独立`MixedGrammarCompiler`并调用`compile_handle`；绑定停止ID；保留普通路径及显式原生对照模式，返回原生GrammarMatcher包装 |

T01/T02的混淆业务集成通过独立插件完成。T03的V1至V3增补没有增加这四个文件以外的vLLM业务源码修改。scheduler、model runner、sampler、模型forward、embedding/head和权重算法没有为本Demo修改。

## vLLM本机CPU环境补丁

独立文件`vllm/utils/cpu_triton_utils.py`通过[cpu-slot-mapping补丁](../patches/vllm-0.32.0-cpu-slot-mapping.patch)修正CPU slot-mapping覆盖实现的参数/签名及尾部padding。它用于当前CPU验证环境的版本兼容，不是字节混淆算法要求，也不是910B部署必打补丁。正式设备应使用现场匹配的Ascend环境，另行验证。

## XGrammar源码

固定审阅版本v0.2.8、commit `97787376faee5ed8466cfad57c99855e4ce2f6aa`、serializer v16。实际累计补丁包含以下14个文件；仅看vendor的tracked diff会漏掉两个新增Plan文件。

| XGrammar文件 | 修改内容 |
|---|---|
| `cpp/byte_compilation_plan.h`（新增） | 定义候选区间、ASCII谓词、lookahead observer、布局绑定以及规则缓存语义上下文接口 |
| `cpp/byte_compilation_plan.cc`（新增） | 准备/序列化/导入/校验Plan；查询候选和observer；V3构造完整引用闭包及状态缓存键 |
| `cpp/grammar_compiler.cc` | 三个专用编译入口及四处字节编译适配；V2线程门禁与诊断同步；V3规则查询、未命中计算及Join成功后发布 |
| `cpp/compiled_grammar_impl.h` | 新增只读CharacterBudgetInfo与共享指针，保持TI不变。 |
| `cpp/compiled_grammar.cc` | 创建计数视图、序列化谓词、恢复计数及内存计账。 |
| `cpp/earley_parser.h` | 接入对象局部字符分类，定义统一计数查询。 |
| `cpp/earley_parser.cc` | 逐字节和原子Token路径使用同一字符分类。 |
| `cpp/grammar_matcher.cc` | 位图、uncertain回退及最大token字符数改用编译产物内的视图。 |
| `cpp/grammar_functor.h` | 为原`RuleLevelCache`增加混淆精确键域与查询、发布、统计接口 |
| `cpp/grammar_functor.cc` | 完整语义键相等比较、复用原生分片LRU、容量记账、淘汰释放、清理和统计；隔离普通原生键域 |
| `cpp/support/container.h` | 新增限定无异常move的列表入队接口，支持缓存发布的异常安全；原接口保留 |
| `include/xgrammar/compiler.h` | 声明三个编译接口及一个规则缓存统计接口 |
| `cpp/tvm_ffi/tvm_ffi.cc` | 注册对应FFI接口 |
| `python/xgrammar/compiler.py` | 暴露Python调用接口、参数检查与说明 |

三个编译接口是`prepare_byte_grammar`、`compile_optimized_byte_grammar`、`inspect_compilation`；统计接口是`get_byte_cache_stats`。

四处编译适配分别为：

1. 混淆后的优化数值FSM直接进入缓存构建，跳过再次Unicode优化或文本重解析。
2. 保留原sorted ID和trie，使用原候选interval/count，保持区间次序、空区间和分类阈值行为。
3. ASCII快速判定使用映射后的π({0…127})谓词。
4. 使用映射后的有限lookahead observer，保持原查询次序、成功/完成结果和首次完成行为。

V2复用原生线程池，只开放专用入口1–8线程并保护新增诊断写入；V3复用原生规则缓存容器，但为混淆路径缓存最终状态分类，未复用basic缓存跨不同lookahead的二次适配。V3当时未修改Matcher/EarleyParser；当前字符预算修复已增加其计数适配。ThreadPool与原生optimizer保持原实现，普通原生入口保留缺省计数语义。

本轮新增独立 `grammar_options.py` 对齐原生空白等前端参数；builder/gate/IR/runtime增加显式实验能力路径与隔离。字符预算进一步在IR中转译谓词，在runtime做最低必要字段校验。未证明范围仅在实验开关下进入实际编译，实验模式禁止规则缓存。

## 补丁与代码交付关系

- 旧V3升级需追加unproven及char-budget两个增量；已安装unproven只追加char-budget。详见[当前补丁说明](task03_xgrammar_patch.md)。以下V1/V2步骤只升级到历史V3。
- 新环境使用累计[XGrammar字节编译补丁](../patches/xgrammar-0.2.8-scheme3-byte-grammar.patch)。
- 已安装V2的环境只应用[规则缓存增量补丁](../patches/xgrammar-0.2.8-scheme3-rule-cache.patch)并重建；不能再重复应用累计补丁。
- 已安装V1的环境依次应用[多线程增量](../patches/xgrammar-0.2.8-scheme3-threads.patch)和规则缓存增量。
- 本prototype仓库仍只携带补丁、manifest和独立模块；vendor checkout和构建依赖留在被忽略的`artifacts/`。vLLM/XGrammar源码按本次授权分别发布到独立fork分支，不将整份上游、构建产物、模型权重或私有映射加入prototype。已含累计修改的fork不得再重复应用同一补丁，精确版本见交付说明。

当前默认线程数8，规则缓存默认关闭、可显式开启；深层验证和缓存统计默认关闭，快照及完整上下文LRU继续启用。缓存功能正确性与性能收益分别记录，详见[跨规则缓存报告说明](task03_rule_cache.md)。

本次[边云缓存讨论](future_edge_cloud_cache.md)只作为后续设计输入。检查点及批准状态见[CHECKPOINTS](CHECKPOINTS.md)；正式27B/910B3、thinking、多模态、MTP等仍按后续阶段单独验证。
