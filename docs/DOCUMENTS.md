# 项目设计、代码增补与审阅资料索引

本目录收录已确认方案3的设计、论证、测试规格及 T01–T04 实现与验证资料，供共同开发与部署复现使用。当前配套仓库、版本和发布状态从 [T04 交付说明](T04_HANDOFF.md) 开始；安装、离线构建、服务启动和 API 调用见 [仓库 README](../README.md)。

## 字符预算修复及最新交付

当前发布状态以[字符预算交付说明](CHAR_BUDGET_HANDOFF.md)为准。修复 `max_chars=5` 的真实反例，增量S1/S2/S3见[设计与测试规格](task04_char_budget_fix.md)，执行结果见[修复报告](task04_char_budget_results.md)和[Word报告](design/混淆字节约束解码_方案3_字符预算修复与回归验证.docx)。此前空白配置报告中的字符预算失败、未提交和未推送状态保留为修复前证据；不能用于描述最新版本。

## 当前执行状态与阅读顺序

2026-11-16 用户已确认 T04 性能优化并授权本地提交及远端发布。发布检查点使用 `demo-t04-optimized`，直接推送既有默认分支 `demo/scheme3`；实际提交与推送结果见 [T04 交付说明](T04_HANDOFF.md)。优化前检查点仍为 `demo-t04-performance-baseline`，提交见 [CHECKPOINTS.md](CHECKPOINTS.md)。本次不新增 CPU 异步平台适配，不启动 MTP 或边云开发，也不引入方案3.1产物。

Word 文档按原已交付版本逐字节归档，未修改正文。因此文档中“待用户检查”“尚未 commit”“尚未进入 S4”等语句表示该文件生成时的历史状态；当前阶段状态以本索引及 CHECKPOINTS 为准。不得把历史文档里的测试规格状态当作最新执行结果。

1. 先读 T04 交付说明、README 和本轮性能优化报告，了解当前版本、CPU 验证范围及 910B 待验证项；仅复现原 T02 时再读 T02 审阅摘要和环境说明。
2. 审核分词与服务集成代码时，对照 T01/T02 代码增补及其结果 JSON。
3. 审核T03时，按S1 → S2 → S3及[实现增补](task03_design.md)、[跨规则缓存增补](task03_rule_cache.md)阅读；四处编译适配及能力门禁共同组成一致性契约。
4. S4/S5 的实施顺序以 [六子任务检查点](CHECKPOINTS.md) 为准；旧 S4–S8 文档用于总体路线和 S6–S8 的测量、拆分及性能目标。

## T04 当前审阅资料

| 文件 | 内容 |
| --- | --- |
| [集中式验证汇总 Word](design/混淆字节约束解码_方案3_T04集中式验证汇总报告.docx) | 设计与证明增补、真实功能、异步时序、性能图表、限制及复现入口。 |
| [汇总与审阅入口](task04_summary.md) | 按证据层次归纳本轮结果，连接分项实现、规格和数据。 |
| [A 长度解耦](task04a_context_length.md) | 已确认并提交；制品与服务长度解耦及原生长度检查。 |
| [B 异步时序](task04b_async.md) | 主机真实类模拟、条件化论证；不含设备异步实测。 |
| [C 功能验证](task04c_functional.md) | 一般FSM、真实3500输入/1000步生成、完整mask回放。 |
| [D 生命周期](task04d_lifecycle.md) | 取消、缓存、资源边界、EngineCore故障重启及常规明文边界。 |
| [E 性能与制品](task04e_performance.md) | 分层成本、HTTP、排队、制品大小、原始数据和图表。 |
| [时延批注修订 Word](design/混淆字节约束解码_方案3_T04时延拆解与优化分析修订.docx) | 对原报告性能章节的修订附件：计时口径、受控热缓存对照、冷导入、逐Token成本与优化边界。 |
| [TTFT和TPOT归因](task04_latency_analysis.md)及[组件测量](task04_latency_components.md) | 固定schema的长度/并发对照、带符号区间占比、真实函数成本、缓存及middleware消融；保留不能归因的残余。 |
| [优化前审阅清单](results/task04-final/review-manifest.json) | 200项统一回归、源文件与证据摘要；保留当时待审状态，现已纳入优化前提交。 |

## T04 性能优化增补

优化前检查点为 `ee648c7ced3be2679b978ab4312fda2c31d4b505`。本轮优化已获用户确认并提交为 `695014e937988d3ab8d2e9a345a1b5c03fdb506c`（`demo-t04-optimized`），完整交付使用 `demo-t04-handoff`。生产改动仅涉及 `bpe.py`、`grammar_runtime.py`；219 项单元、180 条功能请求、82 次生命周期调用均按预期通过。旧报告与原始样本保持冻结，新一轮时序实验不用于倒填旧82.4%区间的精确函数占比。

| 文件 | 内容 |
| --- | --- |
| [性能归因与优化回归 Word](design/混淆字节约束解码_方案3_T04性能归因与优化回归报告.docx) | 热文法时序、1ms空调度干预、冷热阻塞、代码改动、完整回归及无探针对照。 |
| [输入优化设计与证明](task04opt_input_design.md) | 精确短段BPE、有界结果缓存、低命中代价及新增测试规格。 |
| [冷导入与锁隔离设计](task04opt_grammar_design.md) | 规范化复用、冷热锁拆分、等价证明、组件性能及错误/并发边界。 |
| [逐请求时序分析](task04opt_trace_analysis.md) | 15个互斥TTFT区间、跨请求工作重叠、原生Future与空调度、冷锁等待。 |
| [探针与无探针对照分析](task04opt_trace_vs_untraced.md) | 区分请求准备方式、探针影响与真实HTTP收益；保留首次prepared计时异常及连续复核结果。 |
| [本轮证据清单](results/task04opt/review-manifest.json) | 219项单元、真实HTTP、源码/动态库摘要、无探针原始结果和可解压trace。 |

## 设计文件

| 文件 | 用途 | 大小（bytes） |
|---|---|---:|
| [S1 设计](design/混淆字节约束解码_方案3_S1序列化Grammar与一般FSM修订.docx) | 方案3当前总体设计：原生语义前端、序列化混淆 Grammar、原生缓存重建；定义四处编译适配与未来边云边界。 | 380,773 |
| [S2 论证](design/混淆字节约束解码_方案3_S2一般FSM一致性论证修订.docx) | 一般 FSM 的构造性一致性证明、原生缺陷反例、适用域和门禁；不等同于 Grammar 实现已验证。 | 49,559 |
| [S3 规格](design/混淆字节约束解码_方案3_S3一般FSM与编译适配测试规格.docx) | 一般 FSM、四处编译适配、原生缺陷回归、兼容性与语义正确性分别判定的测试规格。 | 74,094 |
| [S3 用例目录](design/混淆字节约束解码_方案3_S3测试用例目录.json) | 可机器读取的规格目录；其中 NOT_RUN 是规格交付时状态，不是本次 T01/T02 执行报告。 | 96,140 |
| [T01 代码增补](design/混淆字节约束解码_方案3_S1子任务1代码实现与验证增补.docx) | 离线双射、词表/merge、bytes BPE、制品校验及 29 项验证；输入输出与集成验收约定。 | 49,470 |
| [T02 代码增补](design/混淆字节约束解码_方案3_S1子任务2vLLM集成与验证增补.docx) | 真实 vLLM 插件接入、离线部署、可信输入输出、最小模型、CPU 修补与分段/端到端验证。 | 50,092 |
| [S4–S8 阶段计划](design/混淆字节约束解码_方案3_S4至S8集中式验证与边云选型计划.docx) | 集中式验证、制品与成本实测、边云拆分设计、理论性能评估；S4/S5 子任务划分以最新六子任务为准。 | 50,948 |

上述七份 T01/T02 交付时归档的设计文件合计 751,076 bytes，不是全部 T03/T04 资料的总大小。资料不含模型权重、原始模型 tokenizer 资产、真实字节置换表或运行时混淆制品；文档中的字节示例属于设计说明。

## 代码说明与验证证据

| 文件 | 用途 |
|---|---|
| [T02 实现说明](task02_design.md) | 模块、接口、数据边界、vLLM 接入和修改理由。 |
| [T02 审阅摘要](task02_review.md) | 已验证结论、限制、代码审阅入口。 |
| [T02 环境说明](task02_environment.md) | 实际 CPU 环境与 vLLM 基线；不能替代 910B 的环境验收。 |
| [分段验证结果](task02_segmented_results.json) | T01 回归及 T02 分段验证：66 项通过。 |
| [真实端到端结果](task02_e2e_results.json) | 原生/混淆真实 vLLM 冷启动及 12 组端到端验证。 |
| [CPU 修补回归](task02_cpu_platform_results.json) | vLLM CPU slot-mapping 原生缺陷修补的验证；该补丁不应直接应用于 910B 运行栈。 |
| [环境证据](task02_environment_results.json) | 已验证环境的机器可读记录。 |
| [T02 审阅快照](task02_review_manifest.json) | 当次验证对应的源码与证据摘要；它是历史验证快照，不会自动覆盖后续交付补充文件。 |

T02历史证据只验证完整目标tokenizer资产与固定随机权重小模型的集中式无约束链路。一般FSM的实际编译及运行证据见后续T03/T04；27B正式权重、910B3、多模态、thinking和MTP仍未验证。

## 归档 SHA-256

以下摘要用于确认归档内容与已交付原文件完全相同：

- `混淆字节约束解码_方案3_S1序列化Grammar与一般FSM修订.docx`
  - SHA-256：`81c25feed0b144f4423470ca45d452bead48fa37634f8b6758c4a67e78c50201`
- `混淆字节约束解码_方案3_S2一般FSM一致性论证修订.docx`
  - SHA-256：`a2c981274c07f489e9f194e1dbdb52aae3b90bfb2ebac99776f35f88635f9f88`
- `混淆字节约束解码_方案3_S3一般FSM与编译适配测试规格.docx`
  - SHA-256：`65b26b7c0487c7af4e430434c36f415523f9cd79e5cbea5f4fc8cb5f25b6dc93`
- `混淆字节约束解码_方案3_S3测试用例目录.json`
  - SHA-256：`d04d19a6c77e1d0d0dc1d6d4ea55a4a0fd65ec9fd486dec73a46342b4cda1efb`
- `混淆字节约束解码_方案3_S1子任务1代码实现与验证增补.docx`
  - SHA-256：`81e6ccb10b5cd2019dfbb82479bedc471647af274bf225e3c3d809d1fc490e7f`
- `混淆字节约束解码_方案3_S1子任务2vLLM集成与验证增补.docx`
  - SHA-256：`9359eb1a51c8054a55863f222fb54cdb0399c9ed22a29d46bcbe7333a51b5131`
- `混淆字节约束解码_方案3_S4至S8集中式验证与边云选型计划.docx`
  - SHA-256：`b6968e725efd2699411256a559864a54f21abde793648f0750e0625af469068e`

文件从本项目 `report/output` 复制，未修改 DOCX 或 JSON 内容。敏感内容检查未发现私钥、常见访问凭据或完整 256 项运行时置换数组；DOCX 未含嵌入的二进制文件。

## 本轮协作交付

- [当前 T04 三仓库交付说明](T04_HANDOFF.md)
- [完整运行 README](../README.md)
- [CPU 复现环境](CPU_REPRODUCTION.md)
- [T01/T02 历史交付审阅摘要](HANDOFF.md)
- [固定原资产归档摘要](source_archive_manifest.json)
- [新随机映射真实 E2E 复验](handoff_e2e_results.json)
- [标准 API 示例实测](handoff_api_results.json)

## 空白配置与未证明范围实际编译复测 待审

- [设计与测试合同](task04_unproven_compile.md)
- [结果摘要](task04_unproven_results.md)
- [完整审阅报告](design/混淆字节约束解码_方案3_空白配置修复与实际编译一致性复测.docx)
- [字符预算实际反例](task04_unproven_character_budget.md)
- [XML编译路径差异](task04_unproven_xml_trace.md)
- [真实HTTP复现](task04_unproven_http.md)
- [结果与源码证据清单](results/task04-unproven/review-manifest.json)
