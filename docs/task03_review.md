# T03 代码和验证审阅摘要

当前方案3已打通集中式Grammar序列化转译、原生缓存重建及真实vLLM小模型推理。以下主要证据保留原T03轮次口径。制品校验优化已提交`05cb99a44d89eebbd1a18a6e9b5007cb2cc78ea5`；V2多线程已提交`6d50d84993358b716e098b352509a751ddd3e545`。**当前V3为原生跨规则缓存增补，结果单列于本文末节及配套增补；T04不在本次范围。** 历史结果不等于任意schema或整个S3的全部要求均已通过。

## 主要证据

| 层次 | 实际执行结果 | 判读 |
|---|---|---|
| 主单元回归 | 103 个测试方法通过；含 T01/T02 回归与新增编译、门禁、桥接、制品检查 | 日志 `results/task03/unit-final.log` |
| 故障补跑 | 11 个测试方法通过，其中 9 个已在主回归中，新增 2 个 M12 观察检查 | 共 105 个不重复方法；不是一次执行 105 项 |
| 固定编译矩阵 | 13 个原目录 fixture × 11 个 profile＝143 个兼容组合通过 | F15 的 11 个组合有已知原生语义限制；正常正向 schema 为 132 个组合 |
| 完整位图与操作 | 14,300 条轨迹，每条 100 宏步骤；整个编译验证共 2,487,238 次完整 mask 比较 | 每次比较全部 7,760 个 word，即 248,320 位；不是仅比较 hash |
| 一般循环与生成图 | 660 个长循环见证；64 源 × 3 profile；64 有环 byte-NFA × 11 profile | 含 4,096 次循环；无限语言没有替换为有限枚举 |
| 主服务 E2E | 107 条真实正向请求、23 条 HTTP 负例 | 原生 35 条＋混淆 72 条，未 mock 模型或 sampler |
| 核心约束请求 | 48 条中 32 条完成 schema，16 条合法前缀达到长度上限 | 截断不算 schema 成功；核心 16 条无约束请求通过 |
| 补充并发 | 两个 profile 各 4 条 256-token 请求＋各 1 条 warm-up | 实测 engine running-request 峰值均为 4，补充 10 条真实请求 |
| E2E 完整位图 | 主服务与并发补充共 5,754 次比较，零差异 | 两份报告合计 117 条正向和 23 条预期拒绝请求 |

生成源中有 21 个组合自然耗尽，合计记录 2,994 个互异合法前缀；另有 78 次真实 reset/fill 复查，合计 3,072 次 API checkpoint。复查不增加状态覆盖。JSON 独立 oracle 只对完整 JSON 值做 Schema 判定，未冒充独立的 JSON 字节前缀判定器。

## 建议代码审阅顺序

1. `grammar_ir.py`：区间集合像、边组顺序、原 σ/trie、AST 清理、nullable/引用和尾递归校验。
2. `patches/xgrammar-0.2.8-scheme3-byte-grammar.patch`：四处适配及诊断 trace；确认原生 Matcher 未修改。
3. `grammar_build.py`、`grammar_gate.py`：原生前端支持范围、已知缺陷族门禁、profile 和句柄封装；诊断制品不能进入正常服务。
4. `grammar_runtime.py`：默认最小版本/布局/选项绑定、不可变快照与编译结果 LRU、完成后才发布缓存、每请求独立 Matcher；Debug 显式开启全 ID 字节交叉核验与每次读盘诊断。
5. `patches/vllm-0.32.0-scheme3-grammar-handle.patch`：四个 Python 文件中的句柄路径，原生停止控制和未适配能力拒绝。
6. `scripts/run_task03_consistency.py`、`run_task03_e2e.py`、`run_task03_concurrency.py`：测试输入、期望、实际数据、完整 mask 比较及截断记账。

详细设计、四处适配的错误反例与修改依据见 [实现增补](task03_design.md)。离线 profile/Grammar 导出、两个补丁、真实服务和 API 复现见 [复现指南](task03_reproduction.md)。机器结果保存在 `docs/results/task03/`，原始大量逐步 dump 留在本机 `artifacts/t03/`，可按正式 runner 重新生成。

## 已知原生限制和修正

F13 的 Unicode lookahead 会出现 mask 允许 ID 4494，但 accept 拒绝；F14 的 CR CR LF 会出现 mask 拒绝 ID 5744，但 accept 接受。混淆编译复现固定原生行为；正常构建按结构拒绝这两类缺陷族。F15 的 pattern 与长度组合由 XGrammar 忽略长度，原 vLLM 已有拒绝检查；离线新入口已恢复该原生检查，并保守覆盖省略显式 type 的已知组合。

真实起服发现并修正 HF TokenizerInfo 的模型宽度空 padding，以及未配置 reasoner 使用空字符串的差异。数值 Grammar 的 epsilon 边第二字段原生不使用且可能为 0，转译器保持原值。失败轮次、修正依据和回归保留于本机证据与报告，不改动已确认的 T01/T02 检查点。

M12 能检出把真实 A CompiledGrammar 直接当 B，或把 A 的数值 Grammar 重新绑定混淆 TI。但 A/B 分类缓存本来应逐值相同，单凭最终产物无法判断某个相同缓存是否由复制得到。缓存来源仍依赖构建过程及输入域审计；不声称该故障已经由黑盒比较完全排除。

## 原生能力与当前 Demo 限制

| 能力 | 当前状态与原因 | 后续优先级 |
|---|---|---|
| 27B 正式权重和 910B3 | 本轮仅完整目标 tokenizer＋固定随机 tiny 的 CPU 实测；没有 NPU 性能或完整模型结论 | T04 必做 |
| 设备异步调度 | 使用原生调度路径，CPU 实测不能代替开启设备异步后的执行；尚无完整异步 row 复用/取消压力验收 | T04 优先 |
| MTP 与其他投机 | 句柄请求明确拒绝；回滚单元检查不等于投机集成已通过 | 按 T05 设计、T06 实现 |
| thinking 和 reasoner | 非空 reasoner 配置拒绝；当前正文从第一枚新 token 起约束 | Agent 常用，后续优先做按 ID 的区间控制 |
| 多模态与工具解析 | 当前混淆服务仅文本 completions；原生多模态控制输入、聊天工具文本解析尚未贯通 | 按真实业务需求优先，需逐控制路径适配 |
| 单 Grammar 多线程编译 | 当前增补开放 1–8，默认 8；每实例 Python 编译锁保留，旧制品不变 | V2已确认，提交记录见CHECKPOINTS；证据见多线程增补 |
| 原生跨规则热缓存 | V3增加混淆最终规则状态的精确键缓存；外部八项完整上下文LRU不同；不含basic结果跨lookahead二次适配 | 已完成论证、实测并获用户确认，见跨规则缓存增补 |
| JSON 空白和排序等编译选项 | 固定紧凑 JSON、strict、any_order=False；请求不能覆盖固定选项 | 按实际 Agent schema 扩展 |
| 非 FSM 和其他后端 | 非尾递归、递归 repeat、TagDispatch、Token/EOS 边、预算、capture、lazy 等拒绝；仅 XGrammar 固定版本 | 单独工程扩展，不宣称不可行 |
| 原生后端不支持的 schema | 保留 vLLM 原有拒绝规则，例如 uniqueItems、multipleOf、若干属性名组合和多分支 allOf | 与上游能力分开管理，不归咎于字节置换 |
| 其他采样与输出能力 | 约束请求的自定义 stop、ignore_eos、min_tokens、logit_bias、allowed IDs、logprob 文本等未开放 | 常用项按独立控制合同补齐 |
| 制品生命周期和安全增强 | 单服务冻结 profile；本地句柄目录，没有网络分发、签名认证或在线换表 | 边云设计阶段安排 |
| 全部 S3 故障和资源验收 | 未宣称完成全部八类接口/异步故障、32 轮生命周期压力、所有资源内/边界/外与硬超时检查 | 后续集中式验收补齐 |

原T03每请求有较重的profile/制品校验开销；后续增补将默认命中路径改为不可变快照复用，额外诊断默认关闭。各轮证据分别见 [校验优化增补](task03_validation_optimization.md)、[多线程增补](task03_multithreading.md) 和 [跨规则缓存增补](task03_rule_cache.md)，不混用不同配置的性能数字。

实测序列化尺寸见 `artifact-measurements.json`：Grammar 本体为 KB 级，当前完整 schema 封装约 3.25–3.27 MB，因为包含重复词表布局计划；不能只拿 Grammar 本体估算网络传输。本轮未开始边云拆分或判定平均 TTFT、吞吐门槛达标。

## 检查点

基线为`848992429596768ab4921eaa0c0acf7b19c424db`，分支为`demo/scheme3`。T03修改只在本分支及独立vendor/环境中演进，没有读取或复用方案3.1产物。V2已提交，V3已获用户确认并授权本地commit；当前检查点由`demo-t03-rule-cache`及`demo-t03-grammar`定位，实际hash在提交成功后记入外层阶段记录，明确不推送。

## 多线程增补代码检查重点

1. `grammar_runtime.py` 的 `_compiler_max_threads`、registry 绑定及 compiler 构造：制品的 canonical `1` 与实际资源 N 分离；运行中不能换线程数。
2. XGrammar 的三个专用入口只放宽至 1–8，仍拒绝原生 cache；普通 API 不增加本项上限。
3. `MultiThreadCompileGrammar` 每状态计算独立，Plan 先完成索引再共享只读；map 和 trace 在同一互斥锁内发布；Join 之前不返回。
4. 测试以规范化缓存和相同 ID 历史完整位图为准；一般 FSM、四适配、已知缺陷门禁、worker 抛错后恢复均有单独记录。

当前独立代码审查未发现新增正确性问题；该结论结合本轮执行证据提交检查，不等于形式化证明整个 C++ 程序无数据竞争。尚未执行 ThreadSanitizer，不应将其写为通过。

## 多线程实测摘要

128 个不同单元方法通过；完整目标词表 32 对编译、1,176 次全位图与 752 次 accept 对照零差异。真实线程1/8小模型 API 共34条主正向（26完成、8合法前缀截断）、16负例、4恢复、1,696次完整位图对照，17组跨线程输出身份一致。大 Coding Agent 混淆冷编译1→8：P4为26.023→22.746ms，P6为30.124→26.762ms；小图无稳定收益。热命中每批1000次的批均值中位数约2.53–2.99微秒。详细口径、限制、代码逻辑、证明、复现和报告见 [多线程增补](task03_multithreading.md)。V2已提交；原生跨规则缓存和T04不在V2交付范围。

## V2 批准后的补丁与恢复边界澄清

XGrammar原生多线程已存在。本轮C++只放宽三个自定义入口原有的单线程硬门禁，并把新增trace的push_back纳入原cache map互斥锁。header和Python接口仅更新注释/docstring；Plan提前索引、每状态私有Matcher、原map锁、ThreadPool和Join均为已有机制，不列作新实现。

16条HTTP负例为4类×P4/P6×线程1/8：wrong_profile、wrong_serializer、invalid_handle（`../grammar.json`）各返回400×4；native_plan_missing_interval在原生入口ValidateAndIndex失败，返回500×4，未进入worker。

4条HTTP恢复为错误后不重启服务，请求此前已编译的合法句柄，可能热命中。它们证明同服务可用性和异常隔离，没有修复错误制品，也没有证明新Grammar冷编译恢复。真实worker异常后同compiler使用健康plan冷编译由原生单元测试另行验证，不能与这4条HTTP请求混计。

## V3 跨规则缓存审查重点

1. `BuildByteRuleCacheContexts`与`MakeByteRuleCacheKey`：包含全部影响最终分类的闭包、状态、Plan与observer输入；局部编号不包含整Grammar摘要，全键字节相等才命中。
2. `RuleLevelCache::ByteKey`：混淆精确域和原生域隔离，复用分片锁与LRU，持久键和值纳入估算预算；预算不是整个编译过程的RSS上限。
3. `MultiThreadCompileGrammar`：命中直接复用最终值，miss旁路原生basic/lookahead二次适配；Validate及worker/Join成功后再发布新条目，异常不得破坏容器不变量。
4. runtime规则缓存默认关闭、显式1开启，原因是本机大图8线程未见性能收益；深层验证和统计诊断也默认关闭。旧canonical `1/False`不变，配置按compiler冻结，完整句柄热命中不读原生统计。
5. 真实不同Grammar命中与完整句柄LRU命中分开；错误后既有句柄可用性与实际worker错误后新Grammar冷编译恢复分开。实际执行数据和独立审查结论见 [跨规则缓存增补](task03_rule_cache.md)。

## V3 最终实测与评审结论

在已支持FSM、固定compiler/TI和有效可信制品条件下，cache-on冷/热/跨Grammar与原生cache-off参考一致。143项全量单元通过（202.144秒）；真实8服务100条主正向中52完成schema、48合法前缀截断，32预期负例、16恢复（8旧句柄、8新编译，均为合法前缀截断）。主正向和恢复共9,568次完整248,320位mask对照、102组完整输出身份一致；56次不同句柄原生编译；四个cache-on服务的RC_B各1hit/3miss。

最终5轮函数级性能中，大图8线程B共享P4为27.643ms，对应同B关闭24.834ms；P6为28.527ms，对应关闭27.147ms。真实命中没有普遍转化为更低时延，所以默认`MIXED_GRAMMAR_RULE_CACHE=0`，显式1保留功能。完整上下文LRU仍启用，其默认关闭规则缓存时批均单次耗时中位数3.011–3.489微秒，不是单请求p95，也不是规则命中耗时。

独立代码审查已核对精确键、namespace、固定TI、当前状态挂接、Join后发布及淘汰释放，未发现新的阻断；分配异常与节点池持有旧值问题已在审查中修复。没有OOM注入或ThreadSanitizer结论。V3已获用户确认并授权本地commit，明确不推送，未进入T04；最终证据和可复现指导见 [跨规则缓存增补](task03_rule_cache.md)。
