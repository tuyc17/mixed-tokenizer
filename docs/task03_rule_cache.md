# T03 原生跨规则缓存增补（S1 / S2 / S3）

V2 多线程检查点为 `6d50d84993358b716e098b352509a751ddd3e545`，tag 为 `demo-t03-threading`。本文件描述 V3：在既有方案 3 和单 Grammar 多线程基础上，允许不同 Grammar 复用相同规则状态的已完成分类结果。V2 报告及证据保持冻结；本项不包含 T04、方案 3.1、边云拆分或其他后端。

**当前状态：用户已确认V3及当前T03方案，授权本地阶段commit，明确不推送；T04未启动。** V3增补的S1/S2/S3、实现、143项全量单元、8服务小模型E2E和最终性能评估均已完成。历史Word报告与review-manifest保留交付时的待审状态；批准记录见`docs/results/task03-rule-cache/approval.json`，检查点以`demo-t03-rule-cache`及`demo-t03-grammar`定位。 在已支持FSM、固定compiler/TI和有效可信制品条件下一致性成立。规则缓存可显式开启，但本机性能没有普遍收益，默认保持关闭；制品快照和完整上下文LRU继续启用。

## S1 方案与修改边界

### 复用什么缓存

本项复用 XGrammar 的 `RuleLevelCache` 容器、分片锁、容量控制及 LRU 淘汰。混淆入口使用新的精确键域，缓存一个可扫描状态的**最终 `AdaptiveTokenMask` 分类结果**。正常原生入口仍使用原生算法，不改变其对普通 schema 的处理。

这里“最终”指该编译状态的分类已经计算完成，值包含accepted/rejected/uncertain和存储形式；它不是任意生成前缀都能直接复用的完整合法token位图。在线Matcher仍依据当前解析状态处理uncertain候选并生成逐token位图。LRU表示容量不足时优先淘汰最久未使用的条目。

| 缓存 | 键及生命周期 | 本项作用 |
|---|---|---|
| 制品快照 | 不可变 profile/handle；固定服务实例 | 复用已经校验的文件内容，避免重复读盘 |
| 完整编译上下文 LRU | 完整句柄；同一个 `MixedGrammarCompiler`，现有八项容量 | 相同句柄命中直接返回 CompiledGrammar，不触发本项规则缓存查询 |
| 原生跨规则缓存的混淆键域 | 当前规则状态的完整语义描述；固定 native compiler 和 TI | 新 Grammar 需要编译，但其中相同规则状态可以命中，减少逐 token 分类计算 |

证明和测试不能把第二项命中写成第三项支持。验收必须使用不同 Grammar、不同句柄，并记录实际规则查询命中，同时确认完整句柄没有命中。

### 为什么不直接启用旧的原生键

原生 `GetAdaptiveTokenMask` 有 basic FSM 缓存和包含 lookahead 的结果缓存；basic 命中后还会调用 `AdaptCacheWithLookahead`。方案 3 已清理源 AST，并使用转译后的 interval、πASCII 和 observer 维持固定原生行为。仅解除 `cache_enabled=False` 门禁，会让旧键忽略这些影响分类结果的输入；基于已清理 AST 的 `HashSequence` 也不能代表原 lookahead。

V3 为混淆输入缓存**完整最终结果**：命中直接复用同一计算结果；未命中按已通过 V2 的无规则缓存路径计算。本项不宣称支持“复用同一 basic 缓存，再按另一 lookahead 二次适配”。这样可以保持 cache-on 与 cache-off 的分类字段一致，也使键充分性能够逐字段说明。

### 精确键的内容和作用域

键按当前规则的转引闭包构造，去除无语义的全局规则编号；不包含整个 schema 的摘要或整个 Plan 的摘要。全键字节串必须相等才视为命中，散列只用于定位容器桶，不以 64 位散列无碰撞作为一致性前提。

| 输入 | 纳入键或固定条件 | 遗漏时的影响 |
|---|---|---|
| 当前规则及所引用规则的 FSM | 局部规则编号、状态/边、原边次序、字节条件、引用目标、repeat 边界、起终点及 nullable/allow-empty 信息 | 当前规则仍引用同一编号，但引用内容从 `a` 变成 `b` 时可能误用旧分类 |
| 当前可扫描状态 | 当前状态身份及编译入口的固定 ParserState 条件 | 同一规则的不同位置会允许不同 Token ID，不能只按规则缓存 |
| root 角色与 `is_exact_lookahead` | 明确纳入 | root 的结束处理与普通子规则不同；相同字节图也可能有不同 accepted/uncertain 分类 |
| 当前状态 interval 与 count | 保留区间次序、空区间、`possible_token_num` | N=998/999/1000 等分支阈值和原候选次序不能被旧条目覆盖 |
| πASCII | 完整字节谓词 | 可能改变 fast/fallback 分类路径，不能仅按混淆字节是否小于128判断 |
| 当前规则 observer | 有无 lookahead、初态完成、所有查询边和完成标志；不使用全局 lookahead 编号 | 不同后缀约束可能在清理AST后看起来相同；缺查询也不能被旧命中隐藏 |
| TI、ID顺序及原trie | 固定 compiler 实例绑定；每次导入检查对应条件 | 不同词表或字节表的缓存不能共享；不必在每个键重复整份词表 |
| 版本及支持范围 | 固定补丁/后端和已验证FSM子集 | 新增边类型或语义参数时必须重新审查键，不自动继承本证明 |

实际例：G_A为`root ::= "A:" path "!"`，G_B为`root ::= "B:" path "!"`，两者`path ::= [a-z_]+`相同。不同root各自编译，保留的共同path具有相同闭包和计划条件，其状态缓存可以共享。这里保持path后缀同为`!`，避免改变lookahead；若后缀改成`?`，必须按完整键判定，不能因path文本相同就假定命中。将整个Grammar/Plan摘要加入每条键会隔离G_A/G_B，虽然避免误用，却无法证明本项所要求的真实跨Grammar复用。

此键保证“相同键可安全复用”，不保证所有语言等价或图同构的规则都一定命中。保守的键差异只影响命中率；遗漏语义输入则影响正确性。

缓存值是`AdaptiveTokenMask`的accepted/rejected/uncertain分类、bitset及store_type，不携带旧Grammar的ParserState键。命中后把该值写到**当前Grammar的当前ParserState**下；因此局部编号消除全局rule/state编号差异后，不会把旧图的全局编号带入新CompiledGrammar。分类中模型ID域与σ索引域依赖同一冻结TI，不能跨compiler词表复用。

root角色的充分性还依赖实际初始化：`GetAdaptiveTokenMask`以显式`ParserState(kNoPrevInputPos)`构造EarleyParser，不调用`RootInitialState`或Reset。转引闭包中引用全局root仍按图展开，运行栈根由`rule_start_pos==-1`标记；因此键记录起始状态是否root，不需要把每个闭包规则的全局root编号作为额外语义。此结论不是基于“validator禁止引用root”。

### 运行配置与旧制品兼容

| 配置 | 默认与范围 | 作用 |
|---|---|---|
| `MIXED_GRAMMAR_RULE_CACHE` | `0`；`1`显式开启 | 控制在线混淆规则缓存，不改变可信制品合同；保留当前8线程大图的较低开销路径 |
| `MIXED_GRAMMAR_CACHE_LIMIT_BYTES` | `67108864`（64 MiB）；严格接受 `-1`或规范十进制 `0..int64_max` | 传入原生总缓存预算；`-1`无限、`0`零容量；原生约三分之一分配给规则缓存，最终预算口径随实现说明核对 |
| `MIXED_GRAMMAR_CACHE_DIAGNOSTICS` | `0`；`1`启用 | 仅冷编译前后读真实统计并记差值日志；默认不读取统计、不增加诊断日志 |
| `MIXED_GRAMMAR_MAX_THREADS` | 继承V2，默认8、支持1–8 | 控制单Grammar状态任务并行 |
| profile/handle 中的编译选项 | 保持 canonical `max_threads=1, cache_enabled=False` | 表示准备参考合同，旧制品及摘要不改变 |

配置在 registry 首次建立时冻结，请求不能覆盖，运行中更改需新服务实例。缓存绑定当前 compiler/TI，不创建跨租户或跨 profile 的进程级全局缓存。缓存诊断与昂贵的 `MIXED_GRAMMAR_DEBUG_VALIDATION` 是两个独立开关。

本轮已实现cache-on能力，但默认仅关闭**规则缓存**；制品快照和完整上下文LRU仍启用。本轮函数级实测中，大图8线程的规则高命中没有转为耗时下降，冷cache-on还引入额外成本，因此不默认打开。该选择针对本轮已测负载，不代表所有部署关闭规则缓存都最优。最终配置与源码冻结后的性能数字单列于后文，用户可用`MIXED_GRAMMAR_RULE_CACHE=1`按实际schema族验证收益。

`MixedGrammarCompiler.rule_cache_enabled` 为只读配置；显式调用 `get_rule_cache_stats()` 可以读取原生 `get_byte_cache_stats()` 返回的JSON统计。诊断开关为1时，只在完整句柄LRU未命中并成功编译时记录 `rule_cache_stats={before,after}`；正常句柄热命中不读统计。默认生产路径不读取这些统计，不把“默认不读统计”误写为原生内部没有任何计数成本。

仅 `compile_optimized_byte_grammar` 开放cache-on；`prepare_byte_grammar` 和 `inspect_compilation` 仍要求cache-off。原生准备合同和分支诊断基线不随在线缓存默认值改变。

### 编译流程和最小改动

在线流程：绑定检查 → 完整句柄LRU查询 → 未命中时导入并校验Grammar/Plan → 构造当前规则状态键 → 原生规则容器查询 → 命中复用最终分类；未命中独立计算并暂存 → `Join()`全部计算成功 → 发布新规则条目 → 返回完整CompiledGrammar并写句柄LRU。

| 模块 | 实现修改 | 必要性与反例 |
|---|---|---|
| `grammar_runtime.py` | 冻结缓存开关、容量和诊断配置；构造原生compiler；可选记录实际冷编译统计 | 旧制品写False，直接套用会始终关闭缓存；默认打开深层诊断则引入无谓在线开销 |
| `byte_compilation_plan.{h,cc}` | `BuildByteRuleCacheContexts`构造闭包上下文；`MakeByteRuleCacheKey`补当前状态有效输入 | 只用原生FSM散列不能区分observer/interval变化 |
| `grammar_compiler.cc` | 混淆路径独立查询最终状态结果，miss调用原cache-off计算；Join后发布 | 直接落入原生basic命中路径，会重新依赖已清理AST并改变分类适配过程 |
| `grammar_functor.{h,cc}` | `RuleLevelCache::ByteKey`建立独立精确键域；GetByteCache/AddByteCache、分片LRU、持久键和值记账、统计与clear | 与普通原生hash域混用会混读合同；只按mask记容量会遗漏大键 |
| `support/container.h` | 新增`PushBackNoThrowMove`，预留成功后无异常移动入队；不改原PushBack接口 | 分步分配失败可能留下缺索引或缺context引用的半条目 |
| 接口/统计 | 原生 `get_byte_cache_stats()`；runtime显式 `get_rule_cache_stats()`，可选成功冷编译前后差值日志 | 输出相同不能证明发生复用；重复同handle则仅证明外层LRU |

当前仍保留每实例Python编译锁。多个schema冷编译没有因V3变成并发；单Grammar内部继续使用V2的多线程执行方式。四处字节编译适配与在线Matcher不因缓存开启而替换。

## S2 一致性论证

**结论：在已支持的FSM范围、固定compiler/TI和有效可信制品条件下，cache-on冷、热及跨Grammar复用与固定原生cache-off参考保持一致。** 源码审查、单元和真实小模型验证支持该结论；性能是否受益另行评估，不以命中率替代时延结果。

### 键相等时结果相等

在固定 TI、支持范围和版本下，令一个状态的完整分类计算为 `C=F(G_closure, s, root, exact, intervals, count, πASCII, observer; TI)`。精确键包含这些可变输入，并保持固定入口其余ParserState字段不变。因此键相等时，每个输入对应，执行既有cache-off算法得到相同 C；命中直接返回 C，不再执行另一套lookahead适配。

cache-off 与 cache-on 冷启动的不同只在查询和保存，不改变miss的计算。已有缓存中每条结果均由同一键对应的成功计算生成，故热命中也等价。对编译状态数归纳后，完整规范化分类缓存一致；沿用V2每请求独立Matcher以及相同Token ID历史，得到相同全位图、accept、完成/终止和rollback/reset行为。

全键字节相等排除仅因散列碰撞造成的误命中；固定compiler实例隔离TI。全Grammar或全Plan摘要不进入键，允许不同Grammar共享相同闭包，但完整句柄LRU仍单独绑定完整制品。

### 并行、淘汰与异常

相同键的两个状态任务可同时未命中并各自计算；结果都为同一F的输出。原生容器锁负责安全查询/写入，不能只用统计计数说明线程安全。淘汰或零容量使下一次重新计算，只影响性能；关闭缓存也不能改变结果。

新结果在Join前仅暂存。入口校验或worker计算失败时，不发布该次新增规则条目，也不发布完整句柄上下文；此前的合法缓存保持合法。命中可能改变LRU访问顺序，但不改变值。容量拒绝插入时仍返回本次已计算结果。发布每个条目时，先预建值并预留index/context引用节点，再通过限定无异常move的列表接口加入，最后更新计数；预留或列表分配失败撤销本次预留。该流程保持容器不变量，但不回滚此前已发布的完整合法条目，也不恢复为插入腾出空间而淘汰的旧条目。没有执行内存分配故障注入，不把源码层保障写成OOM恢复实测。

淘汰时主动清除旧NodeKey和AdaptiveTokenMask再回收列表槽位，因为原List的节点池回收不会析构槽内值；否则大context可能继续被空闲槽持有。持续预算按每个分片计入保留context一次及两个state后缀副本，跨分片保守重复记账。临时闭包、正在构建的CompiledGrammar、外部8项LRU和容器allocator开销不等于此记账预算，不能将预算称为进程RSS硬上限。原生普通键也复用扩展后的容器，不能宣称其结构体内存成本完全不变。

必须分别验证两条恢复路径：同服务对既有句柄的热请求用于证明可用性；worker异常后为此前未编译的新Grammar触发编译，用于证明后续编译与缓存隔离。后者仍可能合法复用其他已验证规则，不应误称“所有规则缓存都冷”。

### 证明边界

一致性参考仍是已批准的**固定原生cache-off实际计算结果**，混淆cache-on冷/热/跨schema均与它比较；不声称复现普通原生cache-on的basic→lookahead二次适配可能采用的不同内部表示。普通原生cache-on入口保留，并单独做清空/重新编译回归。

以上是与当前代码和执行证据对应的条件化证明。它依赖可信准备制品和已支持的FSM路径，不增加其他后端、非FSM、thinking、多模态或MTP能力。inspect诊断仍cache-off，只观察原计算分支；跨规则命中已在实际cache-on生产入口通过统计与不同句柄编译日志另行验证。它不证明原生basic缓存的跨lookahead二次适配已适用于混淆输入。

cache-hit按设计跳过分类计算，因此不能要求本次实际执行的candidate/observer调用次数仍与cache-off相同，更不能伪造这些事件来冒充重算。原四处适配的分支回归在无规则缓存计算中验证；cache-on命中验证最终完整分类值和Matcher行为，并以真实命中统计解释工作量减少。

## S3 一致性与性能测试规格

| 编号 | 输入与执行方式 | 验收证据 |
|---|---|---|
| RC01 | cache-off、cache-on空缓存、cache-on已预热，在1/8线程对照 | 规范化完整分类字段、全位图、accept及Matcher生命周期一致 |
| RC02 | G1/G2不同Grammar、不同句柄，实际保留公共规则；先编G1再编G2 | G2完整句柄未命中、native编译确实执行、真实rule hit>0；比较G2独立cache-off参考 |
| RC03 | 改变引用闭包、root角色、interval/count、πASCII、observer及exact条件 | 不发生跨不兼容键复用；拒绝/合法差分与cache-off一致；不能仅看最终文本 |
| RC04 | 保留一般FSM、四处适配阈值、原生F13/F14缺陷及F15门禁回归 | COMPAT/SEMANTIC/GUARD分列，缓存不能掩盖原生冲突或绕过正常准入 |
| RC05 | 实际worker observer查询错误；同服务再提交新的合法Grammar句柄 | 出错前后rule条目/统计符合发布合同；新句柄冷编译实际执行并与参考一致 |
| RC06 | 错误后请求既有合法句柄；原服务不重启 | 记录为服务可用性/异常隔离，可能热命中，与RC05分开计数 |
| RC07 | 1/8线程反复查询、清空缓存、零/小容量淘汰、跨profile及compiler隔离 | 统计与生命周期对应，结果不变；容量口径包含持久键及值，临时内存另列 |
| RC08 | 旧profile/handle不重新导出；缓存/预算/诊断开关冻结 | 原canonicalFalse不变；运行时实际cache配置可核实；默认不读统计 |
| RC09 | 保留完整词表和固定随机tiny的标准API，cache-off/on对照 | 实际采样历史全mask回放、输出还原、负例、旧handle热恢复和新handle编译恢复分列 |
| RC10 | 函数级性能，完整编译LRU未命中，G2可共享规则；无可共享规则对照 | 关闭cache/开启空cache/共享规则热cache分别计时，报告真实hit/miss与输入规模 |

### 性能口径

必须区分：①完整句柄热命中；②新Grammar编译但规则缓存可命中；③规则缓存全冷；④关闭规则缓存。只有②与③/④的对照才评价本项收益。固定TI构造、前端、Plan准备/转译、导入、键构造与原生状态计算按实际可测边界分开说明。

至少使用一个一般FSM小图和一个典型Coding Agent schema族，每个族包含不同root但共享实际保留规则的Grammar；无可复用条目的对照采用新compiler空规则缓存，真实hits必须为0。另列同一目标Grammar的cache-off基线；本轮不把空缓存对照说成“已预热一个完全无共同规则的schema”。线程1/8分列；原生规则命中必须来自真实统计，不能以跳过整个compile_handle冒充加速。报告重复次数、中位数/均值、容量、淘汰、命中率及诊断开关状态，不承诺所有schema更快。HTTP结果用于功能和状态隔离，不能从本机tiny直接推导910B3或边云SLO。

## 实现及执行结果

最终默认0配置的全量143个测试方法通过，`regression-unit.log`耗时202.144秒、exit0；包含原有回归与新增9个矩阵方法、6个原生入口方法，不能把这些子集再次累加。默认1的176.612秒只属于前一轮记录，不作为当前主结果。`unit-report.json`无errors/failures。

原生入口专用`tests/test_task03_rule_cache_native.py`的6个方法另已通过，正式日志耗时3.243秒，包括强制相同hash的不同context和原生/混淆命名空间隔离、跨Grammar真实命中、worker失败后重新编译、零容量与clear。普通原生cache-on回归发现上游无限预算whole-Grammar LRU的`Clear()`不归零`current_size_`，本轮不扩范围修复；有限预算清空计数和两种预算的重新编译结果均单独核对。新增byte域统计清空正常，不能将上游whole-Grammar计数与byte域`bytes`混为一项。

本轮实际加载库SHA256为`853d473de84263522d4105d5e8d5427b40a41f87c58c0cd86de6342c65ddfd28`；`native-build.json`记录9个XGrammar源码文件及实际加载路径。它与历史V2库不同，不用仅存在的源码推断服务已加载新库。

| 单元证据 | 实际数量与观察 |
|---|---|
| 不同Grammar | RC_A/B/C × P4/P6 × 线程1/8，共12条；RC_B在已编RC_A后每次4次lookup中1hit、3miss，完整句柄没有参与 |
| 完整词表 | F05/F07/F11/F12 × 两profile × 线程1/8 × 冷/热，共32条；另加上述12条，共1,392次248,320位全mask和884次accept比较 |
| 四处适配 | 11个hook配置 × 两profile × 线程1/8 × 冷/热＝88条 |
| 一般FSM | 64源 × 两profile × 线程1/8＝256条，2,404次mask比较，词表口径与完整目标词表组分开 |
| 键差分 | πASCII、候选空区间、完整observer变更、serialized-IR的root/exact变更，线程1/8共10条；与cache-off逐值一致，不兼容状态miss；count不匹配在查询前拒绝 |
| 生命周期 | 真实worker错误后新Grammar重新编译；清空/零预算；小容量1,024次插入产生943次真实淘汰，保留81条，记账81,205 bytes≤87,382 bytes规则预算 |
| 原生缺陷 | F13/P4、F14/P9、F15/P4 × 线程1/8，共6条诊断；均保持正常准入拒绝，不记语义通过 |
| 绑定与开关 | TI/profile隔离、旧canonical制品、配置冻结、默认不读统计、关闭/零/有限/无限预算均有单元覆盖 |

关键复现：从仓库根目录执行`PYTHONPATH="$PWD/src:$PWD/tests" .venv-t03/bin/python -m unittest test_task03_rule_cache -v`。前置为本轮补丁实际重建库及既有完整目标TI/制品。输出在`artifacts/t03/rule-cache/unit-report.json`和`unit-console.log`；不得把脚本存在视为通过，需核对status、errors/failures、实际库和各组计数。

其中root/exact为原生validator接受的serialized-IR诊断输入，测试其不同键不能污染彼此，切回原IR仍保持原结果；不将其声称为同一schema正常语义前端的另一产物。observer变更使用合法前端`b`→`bc`结果。count由候选区间数量决定，单改count而不改区间应在查询前拒绝，不能为了键覆盖把非法Plan称为正常可编译输入。不同引用闭包由不同Grammar对照和源码充分性分析覆盖，不声称每个键字段都做了完全独立变异。


## 真实小模型E2E结果与复现

最终`e2e/summary.json`为PASS，实际运行8个服务：P4/P6 × 线程1/8 × cache-off/on。共100条主正向（96条SSE、4条非流式），其中52条完成schema，48条为合法前缀达到128 token上限。另有8条模型warm-up，不计入主正向或恢复。

| 证据 | 实际结果及边界 |
|---|---|
| 32条负例 | wrong_profile、wrong_serializer、invalid_handle各400×8；真实worker缺observer查询返回500×8。不是入口missing_interval故障 |
| 16条恢复 | 同服务不重启，8条此前已编译RC_A句柄、8条全新RC_C句柄；均为合法前缀截断，不计schema成功 |
| 真正新编译 | 每服务7个不同句柄各执行一次原生编译，总56次；新RC_C确实冷编译，重复LRU请求不新增编译 |
| 真实跨规则复用 | 四个cache-on服务的RC_B均4次lookup=1hit+3miss；cache-off服务lookup为0 |
| 完整历史回放 | 主正向和恢复合计9,568次完整248,320位mask逐word比较，零差异 |
| 输出身份 | 102组完整IDs、还原文本、finish/outcome比较一致 |
| 实际代码与库 | 每服务实际参数、Python导入路径与本轮native库加载日志核对；不是仅核对driver import |

恢复中“旧句柄可用”可能完整上下文LRU命中，只证明服务可用性；“新RC_C”由成功编译日志证明原生编译确实执行，仍可以合法复用已缓存规则。16条恢复均只达到合法前缀，不宣称完成schema。错误制品未被自动修复。

复现驱动修正过两项：非流式响应补`request_payload`测试元数据；负例显式`ignore_eos=False`，使其通过原生输入守门并触达预期worker错误。这是驱动修正，不是生产实现故障，最终全部8服务已重跑通过。

```bash
# 从prototype仓库根目录执行，前置为本轮库及既有T03完整TI/模型/制品。
export PYTHONPATH="$PWD/src:$PWD/tests"
.venv-t03/bin/python -m unittest test_task03_rule_cache_native -v
.venv-t03/bin/python -m unittest test_task03_rule_cache -v
.venv-t03/bin/python scripts/run_task03_rule_cache_e2e.py \
  --max-tokens 128 --output artifacts/t03/rule-cache/e2e
```

上述真实CPU E2E驱动使用macOS dyld证据核查，当前明确拒绝其他平台。Linux/910B部署需先将服务实际库加载证据移植为相应平台实现，再运行等价测试；不直接复制macOS驱动声称910B已验证。生产接入与一般制品操作见`task03_reproduction.md`。

## 最终性能结果

`performance/benchmark.json`为PASS；44个编译配置各5次，另16个runtime配置各5批×1000次完整句柄热调用。采用默认0的最终源码，深层验证关闭，统计读取在计时外。环境为macOS26.6.2 arm64、Python3.12.14、10逻辑CPU；不是HTTP吞吐或910B3基准。

计时包含原生入口内Plan解析/校验、键构造、查询、计算和插入，不含已经加载的TI、Grammar反序列化、compiler构造及统计读取。以下单位ms，取5次中位数；B共享必须与同一B的off比较。

| 案例 | 线程 | A关闭缓存 | A空缓存开启 | A规则热重编译 | B关闭缓存 | B共享规则 |
|---|---|---|---|---|---|---|
| 小循环 P4 | 1 | 16.255 | 16.568 | 16.220 | 16.701 | 16.132 |
| 小循环 P4 | 8 | 17.448 | 16.578 | 15.809 | 16.568 | 15.873 |
| 小循环 P6 | 1 | 16.763 | 16.461 | 16.200 | 16.334 | 16.022 |
| 小循环 P6 | 8 | 16.463 | 16.569 | 16.080 | 16.432 | 15.908 |
| 大Agent P4 | 1 | 27.181 | 36.265 | 27.292 | 27.062 | 27.600 |
| 大Agent P4 | 8 | 23.380 | 33.354 | 27.814 | 24.834 | 27.643 |
| 大Agent P6 | 1 | 30.369 | 39.954 | 28.189 | 30.584 | 28.772 |
| 大Agent P6 | 8 | 27.577 | 37.685 | 28.274 | 27.147 | 28.527 |

表中单位ms，均为5次中位数。小图A/B各4个分类条目；大图A536、B547条，最多16个文件、每文件16项检查，路径/备注含无限正则。不同B必须与同一B的off对照。大图8线程B命中范围P4为474–475/547次查询，P6为466–486/547次查询，但总体未加速；高命中率不是性能收益。缓存路径仍需Plan解析、校验、键构造及管理，未做分段profiling，不把总差值唯一归因于某个函数。

默认cache-off的完整句柄热命中为3.011–3.489微秒；显式on为3.011–3.279微秒。每配置5批×1000调用，数字为批均单次耗时的中位数，非逐请求p95。热路径没有规则查询，不能用这一数字证明跨规则缓存加速。

规则高命中没有在本机大图8线程转化为加速，因此服务默认`MIXED_GRAMMAR_RULE_CACHE=0`，显式1保留已验证能力。完整上下文LRU一直启用。不能据此认定所有部署关闭缓存都最优；后续可按真实schema族与硬件评估。键结构优化目前只是后续候选，没有实现或计入本轮收益。

```bash
.venv-t03/bin/python scripts/benchmark_task03_rule_cache.py \
  --trials 5 --warm-iterations 1000 --cache-limit-bytes 67108864 \
  --output artifacts/t03/rule-cache/performance
```

原策略阶段数据单独归档，不能用`performance-default1`替代上述最终数据。正式证据由`docs/results/task03-rule-cache/review-manifest.json`定位；本轮补丁和当前源码经实际apply/库加载核对。V3等待用户检查后再阶段commit，T04尚未启动。
