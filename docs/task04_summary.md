# T04 集中式验证汇总与审阅入口

状态：T04-B 至 T04-F 及后续性能分析已纳入优化前提交 `ee648c7ced3be2679b978ab4312fda2c31d4b505`（`demo-t04-performance-baseline`）；T04-A 为 `fa6a09498fd4bf6294622d7bd39d95556bd9744d`（`demo-t04a-length`）。2026-11-16 用户确认性能优化并授权本地提交、远端发布，实现已提交为 `695014e937988d3ab8d2e9a345a1b5c03fdb506c`（`demo-t04-optimized`），完整交付为 `demo-t04-handoff`；配套版本见 [T04 交付说明](T04_HANDOFF.md)。本地实现及证据独立来自 `demo/scheme3`，直接推送同名既有远端默认分支，不引入方案3.1、不启动 T05/T06 或边云开发。

本文保留 B–F 的验证内容；其后新增优化和最终回归见 [性能归因与优化报告](design/混淆字节约束解码_方案3_T04性能归因与优化回归报告.docx)。本轮生产增量只在 `bpe.py`、`grammar_runtime.py`，最终 219 项单元、180 条功能请求及 82 次生命周期调用均按预期通过。该结果仍不代表 27B 正式权重、910B3、设备异步或 MTP 已验证。

## 1. 结论与证据层次

集中式 Demo 沿用“原生语义前端 → 混淆 Grammar/构建计划 → 混淆 TokenizerInfo 下原生缓存重建”路线。T04-A 已将 tokenizer 制品与服务上下文长度解耦；本轮 B–F 验证没有增加生产模块、vLLM 或 XGrammar 修改。新增工作为主机时序模拟、真实同步 CPU 服务测试、生命周期与资源测试、测量脚本和报告。

当前完成的 A/B/C/D 证据没有发现已支持域内新的 Token ID、完整 token mask 或 Matcher 状态不一致。最终统一单元回归为 200/200 通过，281.333 s，0 跳过/失败；统一回归前后 `src` 与 `tests` 文件摘要不变，原始日志为 `artifacts/t04-final/unit-console.log`。该结论有明确范围：完整目标 tokenizer 和 248320 个词表槽位，一层固定随机权重 full-attention 模型，正文从第一枚生成 token 开始受约束，一般字节 FSM，固定 profile，非 MTP。不把随机模型的有效结构输出解释为 27B 业务语义能力，也不把分项单元执行数再次叠加到 200。

| 证据层 | 本轮内容 | 可以支持的结论 | 不能替代的验证 |
| --- | --- | --- | --- |
| 源码分析与条件化 S2 | 固定 vLLM 调用链、四处编译适配、长度与生命周期不变量。 | 若原生保持同一已接受 ID 前缀，混淆层保持 mask 等价。 | 所有设备与所有原生交错均已实测。 |
| 真实主机类的受控时序 | B：AsyncScheduler、EngineCore、Manager、Request、真实编译器/Matcher；D：Scheduler、OutputProcessor。 | 指定冷/热/取消/错行/迟到/失败时序没有新增混淆冲突。 | CUDA/NPU event、远程 IPC、设备内存可见性或异步吞吐。 |
| 真实 CPU vLLM 服务 | A/C/D：模型加载、标准 HTTP、实际 sampler、流式输出和 EngineCore。 | 同步 CPU 服务下已测输入、生命周期和约束采样可复现。 | 27B 正式权重、混合注意力、910B3、四卡和 MTP。 |
| 本机测量 | E：冷进程、离线准备、导入/编译、热命中、逐 token、HTTP、制品尺寸。 | 此配置的分层开销和后续边云建模输入。 | 最终平均 TTFT < 3 s、分布式吞吐劣化 < 5% 是否达标。 |

## 2. 系统位置与本轮增量

可信准备程序读取原 schema、原 tokenizer 和字节双射，输出共享 `grammar_profile.json` 与每 schema 的 `mgram_<SHA256>.json`。服务启动加载混淆 tokenizer 与固定 profile；请求提交混淆 prompt 封装和 opaque Grammar 句柄。混淆服务不接收原文 schema，也不在请求路径重新获取原 tokenizer。

运行时 `compile_handle` 导入混淆优化 Grammar 和转译后的构建计划；XGrammar 在混淆 TokenizerInfo 上构建 CompiledGrammar。vLLM 原生 StructuredOutputManager 为每请求创建独立 Matcher，生成 token mask，接受已提交的 ID。CPU 模型、sampler、停止控制继续使用原 ID。客户端按双射逆变换还原输出字节。

| 层次 | 已有实现 | T04 增量 |
| --- | --- | --- |
| 独立 `mixed_tokenizer` 模块 | 混淆制品、tokenizer/renderer 插件、输入输出封装、Grammar 转译、能力门禁、编译与缓存。 | A 修改 `deployment.py`、`vllm_tokenizer.py`、`tiny_model.py`、`service.py`；B–F 无新增生产修改。 |
| vLLM | T03 四个 Grammar 接入文件：`sampling_params.py`、`backend_types.py`、`request.py`、`backend_xgrammar.py`；另保留 T02 CPU slot-mapping 适配。 | 本轮没有新增补丁，尤其没有放开 CPU 异步推理平台门禁。 |
| XGrammar | 沿用 T03 固定源码与九文件累计补丁，包含四处字节编译适配、多线程和规则状态缓存。 | 本轮没有新增源码修改或为每次测试重新编译动态库。 |
| 测试/测量/文档 | 固定真实 vendor 和完整词表资产。 | B 时序 runner；C 准备与 E2E runner；D 生命周期 runner；E pipeline/HTTP/同 compiler 排队测量；本汇总及分项说明。 |

实际加载的 XGrammar 动态库 SHA256 为 `853d473de84263522d4105d5e8d5427b40a41f87c58c0cd86de6342c65ddfd28`。源码、命令和制品 SHA 在各项 review-manifest 中记录，不以 Python import 名称代替实际运行版本证明。

## 3. A 长度解耦的确认基线

新 v2 tokenizer 部署制品不保存服务上下文长度；同一制品在 L=512、2048、8192 下加载。旧 v1 的 512 只是只读兼容元数据，不能截断分词。显式截断作用在解析后的 ID 序列上；保留原生 `max_length=L+1` 分支，防止超长请求被提前截成 L 后错误通过。

已确认结果为 163 个不同单元/集成测试方法、11 次真实服务启动、142 条请求（92 成功、50 预期 400）、104 组原生/混淆比较、208 次完整 mask 比较。163 是去重后的方法数，不能把前后有重叠的两轮日志简单相加。38 条约束请求全部达到 Matcher 终止。

L=8192 小模型仍使用与旧 L=512 相同的随机权重字节，参数量 15,903,904，权重文件 63,617,096 B。位置配置变化不是训练或扩张词表。详细实现与逐例结果见 [T04-A](task04a_context_length.md)。

## 4. B 异步时序与条件化一致性

结果：22/22 测试通过，0 跳过；P4/P6 各 11 项，共 56 次 248320 位逐 word 比较。真实执行固定版本 AsyncScheduler、`EngineCore.step_with_batch_queue`、StructuredOutputManager、Request 和 native/mixed Matcher。模型 forward/sample Future、完成次序和给定 token ID 由测试驱动控制，CPU 服务没有启用异步推理。

关键实际顺序为 `forward → mask(h) → sample → 下一轮 forward → abort queue → accept(t) → mask(h+t) → 下一轮 sample`。原生允许下一轮 forward 提前执行，但 `pending_structured_output_tokens` 分支阻止用旧 mask 提前采样。混淆模块不改变这条依赖链。

| 用例 | 实际验证 | 结果及边界 |
| --- | --- | --- |
| AS01/02 | 冷编译 Future、异常完成、乱序完成、完整句柄热命中。 | 未完成不采样；异常得到 FINISHED_ERROR/零输出；同上下文的 Matcher 独立。Future done 不能独自代表编译成功。 |
| AS03/04 | 提前 forward、前轮 accept、两 Grammar 行重排。 | 下一 mask 对应更新后的前缀；身份与行绑定正确。 |
| AS05 | 编译等待取消、活跃取消、真实 abort queue、迟到结果、EOS/length。 | 已取消请求不复活，不推进 Matcher；不把测试给定 ID 解释为设备采样实测。 |
| AS06/07 | 活跃上下文淘汰、真实 compile_handle 线程失败后旧/新句柄恢复。 | 旧 Matcher 可继续；失败后新的冷编译也成功。异常是导入失败，不是 C++ 线程 crash。 |
| AS08 | 故意注入旧 mask、错行、漏 accept、提前 READY。 | 8 个负例被测试 oracle 或原生检查检出；未给生产服务增加全 mask 对照开销。 |
| AS09 | 原始 NumPy view 直接交给原生 MessageQueue.enqueue，随后复用 mask 内存。 | 1/4 行实际 inline 序列化载荷稳定，分别 31,335/124,484 B；未提前 deepcopy。 |

AS09 只验证本地 inline pickle/共享缓冲区写入。分配器和通知由测试替代；大批次触发的 out-of-band 路径、远端 ZMQ `copy=False` 生命周期和设备拷贝没有实测。当前 248320 位每行的 34 行及以上可能超过 1 MiB 阈值，不能由 4 行结果外推 105 并发。

源码入口：`structured_output/__init__.py:126/330/462`，`structured_output/request.py:43`，`core/sched/async_scheduler.py:25/59`，`engine/core.py:698`，`core/sched/scheduler.py:1995/2026`，`distributed/device_communicators/shm_broadcast.py:893`。行号绑定本轮 review-manifest 源码。完整事件、假设和复现见 [T04-B](task04b_async.md)。

S2 归纳不变：相同已接受 ID 前缀 h 对应相同完整 mask；接受相同合法 t 后状态仍对应，因此下一 mask 相同。异步改变墙钟交错，不能省略该依赖。缓存和取消只改变可用时间及请求存活，不应改变仍有效请求的 h。本轮在所列时序中验证了该前提，目标设备异步继续记 DEFERRED。

## 5. C 真实功能、一般 FSM 与长 decode

最终独立完整运行通过：4 次服务启动、180 条请求、90 组原生/混淆配对；每组实际输出也相同，共 21,216 次完整 mask 比较。结果为 88 条 SCHEMA_SUCCESS、56 条 VALID_PREFIX_TRUNCATED、36 条 UNCONSTRAINED_SUCCESS。完整 mask 是在真实输出 ID 历史上调用真实 Matcher 回放，不是截获在线 sampler 的位图。随机采样理论上允许两次合法输出不同；即使发生这种情况，也应在各自实际历史上比较 mask，不能把独立随机文本相等作为唯一一致性定义。

一般 FSM 用例保留无限循环、引用、Unicode 字节展开。`(ab|ac)*d` 可生成任意次数的重复，不是有限枚举；此外以 250 轮 `abac` 加 d 的 Matcher 轨迹验证长循环。真实随机模型未自然结束的无限语言请求记为 VALID_PREFIX_TRUNCATED，不能计为 schema 完成。

| 关键见证 | 输入或约束 | 验收意义 |
| --- | --- | --- |
| W01 工具选择 | object：tool∈{read_file, run_tests}，approved 为 boolean；两字段必需且无额外字段。 | 真实 JSON 完整结束，核对声明字段顺序和结构。 |
| W02 工具执行结果 | `(read_file|run_tests):(ok|error)` | 有限多分支 regex 真实完整输出。 |
| W03 中文决策 | result∈{通过, 失败}，retry∈{0,1}；字段必需且无额外字段。 | UTF-8 字节还原及完整结构。 |
| W04 测试报告 | `tests/(unit|integration)\.py:(PASS|FAIL)` | 路径、分支、固定标点与转义字符。 |
| LONG | 3500 个实际输入 ID；约束 `0{1001}`；输出预算 1000。 | 16 条请求均真实运行 1000 步，含并发 4，不用模型 mock 或 logit_bias。 |
| SHORT | `0{3}` | 同构短文法真实 EOS 完成，区分合法前缀截断与终止。 |

LONG 的证明检查完整词表：仅 token 15 表示单个 `0`，没有更长的纯零 token，所以该文法最短完整输出至少需要 1001 个 token。实际 1000 步输出为 1000 个零、length 结束，Matcher 尚未完成，下一 mask 与原生一致。四个服务均记录真实运行请求峰值 4，而不是用客户端连接数代替引擎并发。

测试准备阶段曾发现一个驱动错误：对 schema JSON 执行全键排序会改变 `properties` 声明顺序，而固定原生 `any_order=False` 保留该顺序。因此同一语义集合的 JSON 可能不再代表同一实际原生编译合同。修正为保留输入字段顺序并以原 schema 字符串提交原生请求，保留失败记录，从新目录完整重跑；不是对编译器增加补丁以掩盖差异。

完整分类、复现和证据见 [T04-C](task04c_functional.md) 与 [结果清单](results/task04c/review-manifest.json)。

## 6. 四处编译适配与缺陷回归

T04 没有删减 T03 的四处必要适配。只将 schema 字符替换后重新解析，或只换 TokenizerInfo，都不足以保持固定原生编译器的实际分类行为。

| 适配 | 不改的具体风险 | 保持一致的方法与回归 |
| --- | --- | --- |
| 导入已优化数值字节图 | 混淆后 0xFF 或拆开的 UTF-8 经 Unicode optimizer/文本重解析会获得新含义。 | 跳过第二次语义优化；直接导入优化图，保留槽位、引用与 nullable。 |
| 原候选次序与区间 | `[a-c]` 经 a→1、b→200、c→2 后不是单一连续区间；原 sorted ID 的 byte 二分失效。 | 按原边组映射，保留顺序/trie，使用转译计划中的原候选区间和计数；阈值 998/999/1000 回归。 |
| ASCII 判定 | a 与 0xFF 互换后 `byte<128` 改变优化分支。 | 使用 π({0…127}) 集合，保持原生快速接受/回退选择。 |
| lookahead 观察 | 仅映射字符集不能保持后缀查询顺序、首次 completed 和固定原生缺陷。 | 可信准备记录有限 observer，转译边标签后重放；缺失查询拒绝；倒序后缀见证回归。 |

固定原生缺陷分列：F13 是特定 Unicode 字符类可达 lookahead 的 mask/accept 不一致；F14 是特定 CRCRLF 合法字串的 mask/accept 不一致；F15 是 pattern 与 minLength/maxLength 组合未按 schema 语义生效。Demo 继续拒绝相应风险族，不把“复制原生错误”当作独立 schema 正确性，也不宣称本轮修复了这些原生缺陷。常规 Unicode literal 与普通 CR/LF 不因此全部禁止。

## 7. D 生命周期、资源与明文边界

D 的最终独立完整 run4 通过。分项单元 10/10 通过，41.376 s，392 次完整 mask 比较；这些方法已包含在最终统一 200 项回归内。真实服务共 3 次启动、82 次 completions API 调用：56 次完整 HTTP 200、9 次预期 HTTP 400、16 次主动断开流和 1 次 EngineCore 故障后的预期失败。52 个约束结果均达到 Matcher 终止，252 次完整 mask 比较一致。

HTTP 主生命周期为 32 轮（16 次断开、8 次完成、8 次拒绝），每轮另有合法恢复请求；原生 12 条回归、echo 阳性校准、warm-up、重启后的旧/新句柄分别列账。早期阳性校准/驱动失败和中断轮不计为最终通过；run4 在新目录从头完整执行，原始记录全部保留。

精确阶段由真实类控制：B 覆盖编译等待/活跃取消；D10 覆盖 Grammar 已就绪但仍在原生 waiting 队列、尚未计算任何 token 的取消。HTTP 关闭响应头只说明客户端断开，不说明请求准确停在编译、排队或 prefill；HTTP 必须结合请求 ID 对应的原生 abort 日志及恢复请求判断。

D 使用 12 个不同 schema 超过 8 项完整上下文 LRU，在线程 1/8 × 规则缓存关/开中检查淘汰、重编译及活跃 Matcher；同一新句柄由 8 个线程并发进入，检查真实编译调用次数与 Matcher 独立性。32 轮真实 OutputProcessor 及 32 轮 HTTP 生命周期分别记录，不能相加成 64 轮真实模型请求。

故障恢复分三类：导入/Plan 拒绝后原进程继续可用；已开始的 Python Future 取消失败后真实编译继续完成并暖缓存；明确 EngineCore 进程被 SIGKILL 后启动新服务恢复。最后一种是重启恢复，不是原进程 fatal 故障后自愈。没有在线 C++ 编译安全硬中断能力。

封装 4 MiB 的实边界与资源阈值降低实验分开。文件 64 MiB、默认最大状态/边数不做容量承诺；测试降低阈值仅验证相同拒绝分支。候选区间目前没有单独的数量配额，其边界来自状态覆盖、词表范围和整体文件约束。

D09 对完整词表实际调用原生 producer，fixture 的最小可用 observer 预算为 1,823,395，而最终序列化 observer 只有 2 个节点。预算同时约束临时 suffix-domain；不能用最终图很小推断准备阶段几乎没有计算或内存开销。

常规隐私验证扫描混淆请求、正常输出、开启请求日志后的 API/EngineCore 日志和错误响应；阳性校准使用隔离原生 echo 响应及受控文本。原生日志可能只含 ID，不预设必有 prompt；`return_token_ids=True` 也会使 echo 文本为空，最终阳性对照显式设置 False。结论仅是所列常规观测面不呈现原文；原 Token ID 保持不变，持有公开原词表仍可能恢复语义，不能宣称密码学保密。

详细方法见 [T04-D](task04d_lifecycle.md)。

## 8. E 本机性能与制品尺寸

本机测量已完整通过并归档：300 次低层编译测量、24 组运行时导入/缓存测量、6 次真实服务启动、861 条主要 HTTP 请求；另有 47 条从可信输入准备之前计时的 P4 补充请求及探针开关诊断。所有数据为本机 CPU 测量，未修改生产代码。详细表格、图及原始样本见 [T04-E](task04e_performance.md) 与 [审阅清单](results/task04e/review-manifest.json)。

**当前热句柄命中开销很小，但冷 schema 导入和同编译器排队是明显成本，不能宣称普遍性能改善。** P4 默认 8 线程、规则缓存关闭时，热 `compile_handle` 五批均值为 2.980–3.057 µs；首次 `compile_handle` 中位数为 59.981–120.679 ms，构造中位数为 350.837–389.299 ms。三个约束按小型 FSM、Coding Agent、较大报告分别测量，不能混成同一阶段时延。

| P4 请求类型 | 并发 | native 平均 TTFT ms | mixed 平均 TTFT ms | native / mixed 输出 token/s |
| --- | --- | --- | --- | --- |
| 新 schema | 1 | 5.518 | 137.514 | 464.0 / 49.7 |
| 新 schema | 4 | 10.286 | 310.078 | 846.5 / 87.9 |
| 热句柄 | 1 | 5.283 | 6.570 | 377.8 / 302.4 |
| 热句柄 | 4 | 9.986 | 12.643 | 743.2 / 643.7 |
| 无约束 | 1 | 4.331 | 5.734 | 732.8 / 577.4 |
| 无约束 | 4 | 8.558 | 10.503 | 1,568.6 / 1,528.3 |

表中每单元 3 批 × 20 请求；TTFT 至首个携带 Token ID 的 SSE 事件。P6、长请求、首个可呈现字符及 TPOT 独立列在分报告。47 条补充在可信前端已初始化后，从 `prepare_text` 前计时，包含混淆输入、封装/请求序列化、HTTP 与输出还原，不含 Grammar 准备或服务启动；与上表不能混为同一批样本。

新增同 compiler 排队诊断共 20 轮，100 次真冷构建、100 次热对象身份检查及 100 次原生 adaptive cache 全字段比较均通过。4 个冷请求的锁等待均值 102.205–107.296 ms；热请求排在持锁大图冷编译之后，等待中位数为 116.270–150.123 ms。8 个原生线程不等于 8 个 schema 并行。该实验含锁代理与显式同步，人工 handoff 和约 0.882 µs 的空锁探针增量单列，不能用来替代无争用的约 3 µs 热命中测量。优化热查找出锁需独立设计和证明，本轮没有实施。见 [队列诊断](results/task04e/queue-notes.md)。

正确性轮次与性能轮次分开。性能使用默认最小校验、8 线程、规则缓存默认关闭，不在服务每 token 路径执行全 mask oracle。原生 HTTP 对照使用其正常 8 线程/缓存默认配置，不采用为了严格冷编译诊断设置的 `MIXED_GRAMMAR_REFERENCE=1`。因此原生“完整 schema 首次出现”仍可能复用其他 schema 的规则缓存，必须据实标注。

分层报告：冷子进程完整 build_grammar；已初始化后的前端/计划导出/转译；共享 profile/TI 和 compiler 初始化；在线读取校验/反序列化/Plan 导入及编译；完整句柄 5×1000 次热命中；线程 1/8、规则缓存关/全冷/共享规则；同 compiler 的多 schema 排队；逐 token accept/fill/mask 应用/载体/还原；HTTP 原生/混淆 × 并发 1/4 × 冷/热及无约束；资源探针开销另列。

完整句柄 5×1000 测量得到“批均单次时延分布”，不标为 5000 个独立单次 p95。客户端 TTFT 至首 token 载体与首个可显示还原字符分别定义；TPOT 按实际输出 token ID 数计算，不按 SSE 包数。独立准备是否计入总时延必须列明。短请求的 p95 仅为此样本描述，长请求列原始值与中位数。

制品分别给出 tokenizer 部署目录、共享 profile、每 schema 的 Grammar、Plan 与完整 envelope；实际整体 gzip1/gzip9 压缩结果不等于字段压缩后相加。诊断 CompiledGrammar 序列化大小、缓存估算字节和进程 RSS 是三个不同指标。当前没有边云传输协议，因此称“序列化载荷字节”，不称网络实际 wire bytes。

当前制品包含重复布局，未实现跨 schema 去重或只传缓存键。它们只可作为后续设计选项，不能提前从实测数据中扣除。

实测完整每 schema 封装为 3,256,130–4,146,423 B，整体 gzip9 后为 1,130,024–1,146,116 B。单独混淆 Grammar 为 1,396–777,445 B，gzip9 后仅 379–11,724 B；当前主要体积来自约 3.25–3.37 MB 的 Plan。gzip1 压缩中位数为 17.102–18.949 ms，而 gzip9 为 516.875–550.682 ms，各测 3 次；不能忽略压缩成本，仅从体积推导端到端收益。

共享部署 5 个 JSON 文件原始合计 P4 为 40,881,839 B、P6 为 42,629,268 B，不含权重；其中共享 `grammar_profile.json` 为 19,029,343 / 20,776,772 B。各文件分别 gzip9 的尺寸之和为 10,355,311 / 10,663,574 B，未把它称为整个目录联合压缩结果。独立新进程完整制品生产调用为 5.532–7.164 s、总墙钟为 6.415–8.299 s；未清 OS 页缓存，每配置一次，不报告可靠分位。

## 9. S3 验收映射与执行边界

旧 S3 按 TK16、GR16、CA12、DF6、RT20、PF4 共 74 个规格项组织；编号不是测试方法数或 HTTP 请求数。T04 在 T03 冻结证据上新增以下映射，不将历史大规模测试计为本轮重跑。

| 规格域 | 本轮证据 | 完成口径 |
| --- | --- | --- |
| TK 分词/资产 | A：LT01–11；同资产跨 L；旧 v1 与新 v2；C 实际输入/输出。 | 原 ID 保持与加载/长度合同；不宣称所有模型 tokenizer 天然适配。 |
| GR 文法/编译 | C 一般 FSM、W01–04、LONG/SHORT；四适配回归及 D F13/F14/F15 门禁。 | 独立语义、原生兼容、正确拒绝分列；超出允许域保持拒绝。 |
| CA 缓存/并发 | B 冷/热/乱序/淘汰；D 12 schema、同句柄并发；E 开关/线程测量。 | 完整上下文缓存与原生规则状态缓存分别统计。 |
| DF 故障/边界 | B AS08 校准；D 资源、取消、晚到、Plan 拒绝、进程重启。 | 负例被检出是预期通过；不解释成产品实际故障次数。 |
| RT 真实运行 | C 基础 RT20 扩展、180 条请求、真实 1000 步和并发 4；D HTTP 生命周期。 | 同步 CPU 实测；异步仅 B 源码与主机时序；MTP/设备异步 DEFERRED。 |
| PF 性能/制品 | E 分层原始样本、HTTP、探针校准、资源与尺寸。 | 本机测量；目标性能门槛尚未验收。 |

最终必须检查各 review-manifest 的源码摘要与当前代码一致。若最终统一回归包含已有测试，报告方法去重规则，不简单相加 A/B/C/D 的各轮执行数量。

## 10. 当前限制及 Agent 应用优先级

### 原生具备相应能力，但 Demo 未适配或未验证

| 能力 | 当前状态与原因 | 下一步优先级 |
| --- | --- | --- |
| thinking 分段 | 当前正文从首个生成 ID 约束；未接入 reasoner 与按控制 ID 切换的生效区间。 | 高：常用 Agent 先思考后输出结构，需要设计/证明/真实测试。 |
| Chat/工具调用 | 服务端只开放 `/v1/completions` 和 `/tokenize`；Chat、tool parser、结构化 tool-call 端点未接入。 | 高：Coding Agent 主路径；不能把客户端生成提示模板等同于端点支持。 |
| 文本 stop、echo、logprobs 文本 | 混淆服务拒绝这些尚未适配的文本语义选项；ID 停止与原生 EOS 单独处理。 | 高/中：先覆盖实际客户端所需参数，保持控制 ID 与正文边界。 |
| 非 FSM、更多 JSON Schema/编译选项 | 当前允许一般字节 FSM；非尾递归、递归 Repeat、tag/token/EOS 边及捕获/预算等元数据拒绝；选项固定。 | 高/中：先按真实 Agent schema 缺口排序；通用性设计不等于已有实现。 |
| 其他 tokenizer/后端 | 当前固定目标 tokenizer、XGrammar 固定版本；其他模型、Guidance/Outlines/lm-format-enforcer 未适配验证。 | 中：模型选择确定后验证完整分词/控制角色与后端中间表示。 |
| 多模态 | 未开放图像/视频/音频或预计算 embedding；encoder 与输出 mask 原理上可组合，但控制 ID/processor/日志边界未验证。 | 按业务需求；先文本主路径，再独立多模态验证。 |
| MTP/其他投机 | 当前明确关闭；并行候选、接受/回滚及多 token mask 的证明与实现未完成。 | 已安排 T05 设计/证明/规格、T06 实现；未经下一阶段确认不启用。 |
| 规则缓存扩展 | 当前精确规则状态键复用已实现；原生 basic 结果跨不同 lookahead 的二次适配未实现。 | 以实测收益决定；不能将原生全部缓存优化都称为已支持。 |
| 服务配置与传输 | 单实例冻结 profile；无请求级换表、边云载荷协议/缓存确认/上传签名。 | 后续边云设计；边侧命中不能推定云侧必命中。 |

以上“原生具备”指 vLLM 及相应模型/后端的适用路径，并不意味着每个模型、每个后端、每个版本支持全部组合。

### 固定原生调用栈的准入限制与已知缺陷

F13/F14/F15 是已知原生行为缺陷；`uniqueItems`、`multipleOf`、部分 `allOf`/属性约束组合则按固定 vLLM 调用栈及 Demo 的准入门禁处理，不能一概解释为 XGrammar 底层完全没有该能力。例如固定 vLLM `backend_xgrammar.py:326–333` 拒绝 integer/number 与 `multipleOf` 的组合，Demo `grammar_build.py:161` 沿用该检查；同一固定 XGrammar 的 `json_schema_converter.cc:942–1037` 已实现部分 integer multipleOf，3218 行起也存在部分 properties、patternProperties、propertyNames 的组合处理。当前没有在 Demo 中放开这些受限输入。

若要放开门禁，需单独界定该组合的支持域、核验原生实际语义、完成混淆一致性证明和回归，不能从底层存在实现推定整条服务路径已经支持。原生 C++ 编译没有当前接口可用的安全硬中断；若有严格编译期限，应设计可终止进程隔离，单加 Future 超时不等于停止计算。

### 本机环境无法给出的结论

一层随机模型不能验证正式 27B 权重的语义效果、混合注意力和真实内存需求。CPU 同步服务不能验证 910B3 四卡、NPU/CUDA 事件、跨设备通信、真实异步吞吐。4 并发短期运行不能证明 105 并发容量或长期内存趋势。AS09 本地小批 inline 发送也不能覆盖大批 out-of-band/远端 ZMQ 传输。

后续目标仍为：云侧 910B3 四卡、边侧额外一卡、2 Gbps、RTT 5 ms、约 3.5K 输入/1K 输出、MTP 开启、请求率 1.4/s、最大并发 105，平均 TTFT < 3 s，边云吞吐较原集中式基线劣化 < 5%。这些是后续目标条件，不是本机 T04 的通过判据；T04 不形成边云方案已达标结论。

## 11. 关键复现入口与审阅顺序

先按 [README](../README.md) 和各分项文档配置固定 `.venv-t03`、vendor 路径及既有动态库。不要为复现复制原 tokenizer 到混淆服务目录，也不要用方案外制品替换冻结输入。

```sh
cd /Users/chuwenjie/Documents/ChatGPT/StructuredOutput/prototype
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/scripts:$PWD/artifacts/t03/vendor/vllm:$PWD/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
export MIXED_TOKENIZER_SOURCE_DIR="$PWD/artifacts/handoff-source"
export MIXED_GRAMMAR_TEST_INPUTS="$PWD/artifacts/t03/e2e-inputs"
unset PYTHONOPTIMIZE
```

B 使用 `scripts/run_task04b_async.py`，观察 `summary.json` 中 22 项、56 次完整 mask 及 `actual_async_model_inference=false`。C/D/E 的具体参数和新输出目录要求见分项说明；E 性能需独占 CPU，不与其他真实服务或重型测试同时运行。

审阅时先确认模块边界与四处编译适配仍保留，再看 B 的真实调用/受控边界、C 的实际请求/合法前缀区别、D 的取消/恢复定义，最后看 E 的分层成本、原始样本及限制。B–F 已固定为优化前基线；用户现已确认后续优化并授权发布，实际结果见当前交付说明，不进入后续 MTP 或边云实现。

整体冻结结果入口为 [T04 最终审阅清单](results/task04-final/review-manifest.json)。可编辑审阅报告为 [T04 集中式验证汇总报告](design/混淆字节约束解码_方案3_T04集中式验证汇总报告.docx)。
