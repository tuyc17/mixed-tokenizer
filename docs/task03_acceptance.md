# T03 验收范围与证据分配

2026-11-13 范围调整：用户要求T04继续使用本地CPU随机小模型，设备验证延后；异步推理改为源码分析和时序模拟。后续执行以已确认的 [T04本地验证修订计划](task04_local_plan.md)为准，当前仅执行T04-A。下文保留T03原验收分配，不将原计划中的设备项或异步模拟要求追记为已通过。

本文件是 T03 实现阶段的验收分配说明，不是测试通过报告。依据已确认的方案 3 R3 S1/S2/S3、六子任务计划及用户本轮要求：方案 3 独立演进，T03 包含单元测试和保留目标词表/ID 的固定随机小模型真实 vLLM E2E。方案 3.1 的文件、补丁、缓存、测试结果不得作为本分支输入或证据。

基线用例目录为 `docs/design/混淆字节约束解码_方案3_S3测试用例目录.json`，SHA256 `d04d19a6c77e1d0d0dc1d6d4ea55a4a0fd65ec9fd486dec73a46342b4cda1efb`。目录共 74 例：TK 16、GR 16、CA 12、DF 6、RT 20、PF 4；原执行状态为 NOT_RUN。下文不删除原例、不降低数量，不把阶段延期记为 PASS。

## 1. 当前一致性合同

参考 A 为固定、未修复的 XGrammar v0.2.8；候选 B 为本方案 3 R3；C 为独立 byte/JSON 语义判定器。A/B 采用相同原 ID 历史、固定选项和控制策略。B 必须从序列化混淆 Grammar、冻结 TokenizerInfo、IntervalPlan、πASCII 集合和 observer 重新生成 CompiledGrammar 缓存，不能读取 A 的最终缓存或位图。

“产物无差异”指合同字段及可观察结果对应：普通 bytes 经过逆置换后相同，原 σ/trie、候选事件、A/R/U、store_type、完整 token mask、accept/完成/终止/回滚结果相同。它不要求混淆前后序列化文件逐字节相同。缓存 map 按完整 ParserState 数值键比较；accepted_bitset 的模型 ID 域与列表的 σ 索引域分别处理。

结果必须分列 COMPAT、SEMANTIC、GUARD。A=B 但 C 不认可时记 `REFERENCE_SEMANTIC_CONFLICT`，不能声称 schema_success。F13/F14 是已知缺陷诊断，不是正式服务的支持正例；正式请求必须拒绝，不向用户开放诊断绕过。

## 2. T03 必须完成的编译及 Matcher 验证

| 范围 / case ID | T03 必须提交的证据 | 不能以什么替代 |
|---|---|---|
| TK01–16 与新 profile/TI 的交集 | 核对已通过 T01/T02 证据是否与当前调用合同一致；新增冻结 TI 的全 ID、σ/trie、stop/empty/padding、控制角色断言；运行受本轮改动影响的回归 | 不能把旧段内 BPE 结果直接当成新 XGrammar TI 或 mask 的结果 |
| GR01–04、GR08、GR13–14 | 数值 Grammar/TI 序列化保真、AST 载荷清理、全边组映射、拓扑/nullable、禁用路径、版本/引用/能力检查 | 不能盲目置换 JSON 文本、只改范围端点、改用 RAW 重排或重新优化 |
| GR05–07、GR10–12 | 原候选顺序/LCP/trie 跳过、缓存分类、observer、同 bytes 不同 ID 历史、全部 248320 位、accept/rollback/reset/EOS 差分 | 最终生成文本相同或位图 hash 相同不能代替逐 word 比较和调用结果 |
| GR09、GR16 | 独立 byte/JSON 判定；一般 FSM 循环、源规则及低层 NFA 两套覆盖，具名长循环 | 不能以有限枚举代替无限语言，不能把低层手工图冒充原生前端输出 |
| CA01–03 | 专用优化图导入正常/拒绝/故障校准；云侧 optimizer、ToString、EBNF 重解析、RAW 排序重建为零，真实缓存构建发生 | 入口存在或一个样例输出正确不足以通过 |
| CA04–06 | 保留空候选区间、计数及 N=998/999/1000 阈值事件；结构错误拒绝与重新绑定的错误语义注入分别验证 | 删除空区间可能保持 mask 相同，仍需事件比较发现 |
| CA07–09 | 全 256 字节 πASCII 谓词及 fast/fallback 事件 | 普通 `isascii` 变异可能不改变最终 mask，仍需被检出 |
| CA10–12 | TT/TF/FF、初态完成、首次完成、后缀倒序及主体历史恢复；缺查询错误与普通匹配失败分开 | 活跃状态非空、最终语言接受不能替代 advance_ok/completed |
| DF01–06 | 两类原生缺陷分别完成原生诊断、混淆兼容、正式服务拒绝三层记录 | 不能修正原生缺陷后继续使用未修复参考的兼容结论 |
| GR15 | 12 类编译故障各有健康对照、见证和首个检测点 | 崩溃、普通超时、未触发分支不算故障检测通过 |
| PF01/PF02 的编译对象部分 | 记录实际 Grammar/Plan/observer/profile 原始及声明压缩后的字节数；实现前登记资源上限，并验证内/边界/外三点及 timeout | S1 估计值不是实测；资源不足不能记 PASS |

上述编译/Matcher 层原 S3 配额保留：

- P0–P10 共 11 个独立单 profile 实例。13 个正向 fixture 为 F01–F12、F15；F13/F14 另列诊断。
- 图层每边组检查全部 256 个原字节，保组顺序、引用、不可达节点及原可达死路径。源层与低层图的覆盖分别计数。
- 每个正向 fixture/profile 至少 128 个互异合法 ID 前缀，或保留规定深度内的完整穷尽证据；上限/深度截断不能伪装自然穷尽。每 checkpoint 比较 7760 个 uint32 word/248320 位。
- 每组合 100 条×100 宏步骤；合计 14300 条轨迹、至少 114400 次完整 mask。接受失败的 ID 不记入合法历史，失败试探隔离于主体。
- 64 个确定性源规则（至少 32 个无界循环源）×P1/P4/P6×16 checkpoint；另 64 个有环 byte-NFA×11 profile 的全字节图检查。
- F05/F11/F12 的循环次数固定为 0、1、2、31、32、127、128、129、257、4096。F05 的零次为正例，F11/F12 的零次为负例；每条轨迹按规范分词和单字节切分分别保留历史。

实际无法完成某项时须在报告列明未执行数量与原因，用 NOT_RUN/BLOCKED，不能减少矩阵后标为“完整 S3 通过”。T03 结果也不得因资源限制而静默改变原编译契约。

## 3. vLLM 集成在 T03 与 T04 的分配

同一 S3 case 可以含编译单元、集中式 CPU 集成、目标设备验证三个层次。报告应逐层记录，不能将一个子层通过折算整例通过。

| case ID | T03 集中式小模型必须覆盖 | T04 核心/目标设备仍须完成 |
|---|---|---|
| RT01–06、RT08 | 实际停止三集合、新句柄入口与首 mask、EOS、支持/拒绝参数、validate 与失败恢复、完整 reset、结束及独立语义判定 | 正式 27B 权重、910B3 下相同合同的复核；实际模型配置差异须定位 |
| RT07 | 单元层确定性交错/Future 乱序/row 复用检测；CPU 真服务的多请求隔离和 mask-prefix 记录 | 设备上真正开启异步调度的执行；CPU 平台原生关闭异步不能标成该层通过 |
| RT09–11 | 准备/导入/编译/READY 失败拒绝、不可变句柄绑定、完整内容键、实际重建与缓存复用、每请求 Matcher 隔离 | 完整服务生命周期压力与 32 轮创建/取消/资源回收、设备故障后恢复；不替代 T03 基本失败路径 |
| RT12–16 | 各项不支持能力的显式门禁、T02 tokenizer 加载回归、模块数据流/载荷清理、泄漏阳性校准 | 真实部署所有进程/worker 的设备路径复核；未覆盖功能逐项列限制，不自动开放 |
| RT17–19 | 八类接口/时序故障检测器单元见证、同 logits/同随机流采样等价、默认非混淆路径至少 12 例回归和 diff 审核 | 在正式设备真实异步/模型执行路径再次验证可适用故障与默认路径；不是对全部 vLLM 的无回归保证 |
| RT20 | 保留目标词表/ID 的固定随机 tiny，真实 vLLM 冷启动和标准 API，不 mock 模型/采样器，不用预计算普通 prompt ID 绕过入口 | Qwen3.8-27B 正式权重及 910B3 4 卡验收；T03 不写成这两项已通过 |

RT20 延续原样例分配：F05/F07/F11/F12 各 3 个 prompt/schema 配对，P4/P6 各自启动单 profile 服务，greedy 与 temperature=0.7、top_p=1、seed=20261110 两类采样，共 48 条约束及 16 条无约束请求。至少 8 条约束请求以真实 CPU 服务并发≥4执行，设备实际 GPU/NPU 并发另由 T04 记录。每条候选真实采样历史由独立原生 Matcher 重放，比较相同历史下的完整 mask；不要求跨设备独立运行必然生成相同文本。

固定随机权重不具有语言能力，面对无限语言可能一直产生合法前缀直到 max_tokens。此结果必须记为未完成，不能作为 schema_success。若使用固定公开 `logit_bias` 或允许 ID 集合驱动可完成见证，应记录为“受控真实模型采样”，完整记录额外参数；不得隐藏这些条件、修改 Grammar 为有限枚举、用 mock 补齐结果，或混写为无额外控制的普通请求。其与原 48 条成功请求口径的差异应在阶段报告明确交付检查。

## 4. 对早期 S3 的两项明确解释

**RT20 设备和权重条件按后续用户授权分层。** 早期目录写的是 27B/GPU；后续已批准 T02 的“完整 tokenizer＋固定随机 tiny 真 vLLM”方案，本轮明确要求 T03 沿用。T03 记录 CPU/tiny 的实际证据，27B/NPU 保留给 T04，不改原目录的历史文字伪造已验证状态。

**RT04 的 detokenize 限制按 T02 已实现载体区分。** T02 的 mixed_bytes tokenizer 已通过原生 detokenizer 输出 U+E000～U+E0FF 载体，再在可信端逆置换。因此 T03 允许这条已适配的载体输出路径；拒绝的是未经适配、会把原正文恢复到常规服务链路的解码/解析路径，不能机械拒绝所有 `detokenize=True`。结构化请求对 `ignore_eos/min_tokens/额外 stop` 的限制只用于对应约束合同，不破坏已验证的无约束 T02 请求。

停止集合保留角色：原 XGrammar 参考 `S_c={248046}`；模型和 engine `S_m=S_e={248044,248046}`。不能为减少测试而合并集合或改写原 special 分类。

## 5. 本轮测试 fixture 与独立 oracle 的使用

`tests/task03_fixtures.py` 从上述固定 JSON 读取全部源和注释，复用 T01 的 P0–P10 定义。它不导入 XGrammar、候选转译器或 observer。

```python
from task03_fixtures import (
    compiler_fixture, grammar_fixture, test_permutation,
    deterministic_test_permutation, semantic_oracle, long_cycle_witness,
)

source = grammar_fixture("F05")  # exact source: (ab|ac)*d
mapping = test_permutation("P4")
toy = compiler_fixture("C_THRESHOLD", threshold_n=999)
observer = compiler_fixture("C_OBSERVER", observer_case=4)  # zero-based
extra_mapping = deterministic_test_permutation("T03-extra-public-seed")
original, expected_member = long_cycle_witness("F05", 4096)
observation = semantic_oracle("F05", original)
assert observation.complete_member == expected_member
```

按现有测试约定将 `src` 和 `tests` 加入导入路径。依赖 `regex` 和 `jsonschema`（T02 vLLM 环境已有，执行报告仍须记录实际版本）。Byte fixture 返回完整成员和可完成前缀判定；JSON fixture 使用独立 Draft202012Validator 验证解码后的值，`prefix_possible=None`，不冒称已证明原生 JSON 字节前缀/格式行为。

`semantic_oracle("F13", b"ba")` 按正确 byte 语言拒绝该前缀；`semantic_oracle("F14", b"\r\r\n")` 接受完整字面量。若原生结果与它们冲突，应在 DF 诊断列保留冲突，不能因兼容性通过就把语义列填 PASS。

## 6. 交付报告与后续阶段

报告至少给出五个可复现见证：C_MAIN 序列化字段/位图对照；F05 无界循环与回滚；F11 Coding Agent JSON 真实请求及输出还原；C_OBSERVER 后缀优先级事件表；DF 两类缺陷的“原生诊断/兼容/语义冲突/服务拒绝”分列。每例包含固定输入/profile、执行命令、预期、实际、观察文件与首差异位置。可视化只能来自真实 dump，不用手工示意图充当实际编译输出。

PF01 在本轮记录真实序列化字节量，为后续边云设计提供数据；PF03 的完整准备时间/TTFT/TPOT 分位数与 cold/warm 性能矩阵归后续集中式测量阶段，T03 的运行耗时只用于复现诊断，不作性能达标结论。PF04 为未来另行开展的边云实现验证，不属于本轮集中式 T03/T04。

所有状态使用原规格的 NOT_RUN、PASS、FAIL、BLOCKED、EXPECTED_REJECT、EXPECTED_RUNTIME_ERROR、DEFERRED。本文件不预填执行结果；完成代码与报告后提交用户检查，用户通过后再阶段 commit。

## 7. T03 校验优化增补

按用户后续确认，本次先实施重复校验优化，完成检查并提交阶段 commit 后，才依次进行多线程和原生跨规则缓存。详细规格见 [制品校验优化增补](task03_validation_optimization.md)。该增补更新 RT09–11 的制品生命周期验收，不改变上述编译/Matcher 一致性合同。

默认模式以同服务实例下已验证的不可变内存快照为准，不要求每次读取磁盘。原“命中也必须发现磁盘修改”的诊断要求移入 `MIXED_GRAMMAR_DEBUG_VALIDATION=1` 模式；默认模式必须验证首次绑定拒绝、命中无文件/JSON/哈希/编译调用、跨 profile 隔离、快照淘汰后的重新检查及 Matcher 独立状态。Debug 默认关闭，在实例首次加载时冻结，切换需新实例。

本项新增默认/Debug 的相同合法输入全量位图对照、小模型真实 API 的首次与重复请求、流式请求、绑定负例以及原实现/默认新实现/Debug 新实现的函数级性能对比。报告必须区分 `compile_handle` 函数时延和 HTTP TTFT，不把本机 tiny/CPU 改进外推为 910B 或边云性能达标。

## 8. T03 多线程编译增补

制品校验优化与单Grammar多线程均已通过用户检查并提交阶段commit。V2验收口径详见 [多线程编译增补](task03_multithreading.md) 的MT01–MT10；该历史阶段关闭规则缓存。当前V3单独验收跨规则缓存，T04仍未启动。

同一固定制品在不同线程数下的缓存要按完整 ParserState 数值键归一化后比较，不能要求 unordered map 的序列化顺序一致。诊断 trace 的排序只能稳定输出；共享 vector 发布仍必须加锁。每实例 Python 编译锁保持，因此不以多 schema 并行吞吐作为本项验收目标，也不将本项记为原生跨规则缓存已支持。

## 9. T03 跨规则缓存增补

详细规格RC01–RC10见 [跨规则缓存增补](task03_rule_cache.md)。必须证明不同Grammar/不同句柄的第二次编译实际执行，且真实规则统计出现hit；已有完整句柄LRU命中不能计作跨规则缓存。对cache-off、cache-on空缓存、不同Grammar预热后的cache-on分别比较完整分类值、全词表mask和Matcher生命周期；不要求命中后仍重复执行被缓存跳过的分支事件。

近似输入必须覆盖键隔离：引用闭包、root、interval/count、πASCII、observer和exact；全键比较不依赖散列不碰撞。正常原生编译路径、已知原生缺陷门禁、旧制品不重建、线程1/8、清空/零容量/淘汰、profile及compiler隔离均需验收。

异常恢复分两项：错误后同服务请求既有合法句柄，只证明可用性且可能热命中；真实worker失败后提交新的合法句柄，须证明native编译实际执行。新Grammar可合法命中规则缓存，不能把“完整句柄冷”误称“所有规则均冷”。性能分列完整句柄热命中、共享规则的新Grammar、规则全冷及缓存关闭；本机结果不替代910B3或边云性能验收。
