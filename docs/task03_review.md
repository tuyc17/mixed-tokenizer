# T03 代码和验证审阅摘要

当前方案3已打通集中式 Grammar 序列化转译、原生缓存重建及真实 vLLM 小模型推理。固定 FSM 编译组合与真实推理历史的完整 token 位图均未发现混淆引入的差异。**本轮等待用户检查，不创建 T03 commit，不推送，不启动 T04。** 结果不等于任意 schema 或整个 S3 的所有运行时及性能要求均已通过。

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
| 原生跨规则热缓存和多线程编译 | 原生 cache 关闭、max_threads 固定为 1；外部八项完整编译上下文 LRU 已实现 | 已排入 T03 后续增补；本项通过并提交后，先多线程，再跨规则缓存，每项独立检查 |
| JSON 空白和排序等编译选项 | 固定紧凑 JSON、strict、any_order=False；请求不能覆盖固定选项 | 按实际 Agent schema 扩展 |
| 非 FSM 和其他后端 | 非尾递归、递归 repeat、TagDispatch、Token/EOS 边、预算、capture、lazy 等拒绝；仅 XGrammar 固定版本 | 单独工程扩展，不宣称不可行 |
| 原生后端不支持的 schema | 保留 vLLM 原有拒绝规则，例如 uniqueItems、multipleOf、若干属性名组合和多分支 allOf | 与上游能力分开管理，不归咎于字节置换 |
| 其他采样与输出能力 | 约束请求的自定义 stop、ignore_eos、min_tokens、logit_bias、allowed IDs、logprob 文本等未开放 | 常用项按独立控制合同补齐 |
| 制品生命周期和安全增强 | 单服务冻结 profile；本地句柄目录，没有网络分发、签名认证或在线换表 | 边云设计阶段安排 |
| 全部 S3 故障和资源验收 | 未宣称完成全部八类接口/异步故障、32 轮生命周期压力、所有资源内/边界/外与硬超时检查 | 后续集中式验收补齐 |

原 T03 每请求有较重的 profile/制品校验开销；后续第一项增补将默认命中路径改为不可变快照复用，额外诊断默认关闭。新增实现、测试与性能结果单独记录于 [校验优化增补](task03_validation_optimization.md)，原报告数字仍是原轮次的历史结果。多线程与原生跨规则缓存尚未因此开启。

实测序列化尺寸见 `artifact-measurements.json`：Grammar 本体为 KB 级，当前完整 schema 封装约 3.25–3.27 MB，因为包含重复词表布局计划；不能只拿 Grammar 本体估算网络传输。本轮未开始边云拆分或判定平均 TTFT、吞吐门槛达标。

## 检查点

基线为 `848992429596768ab4921eaa0c0acf7b19c424db`，分支为 `demo/scheme3`。T03 修改只在本分支及其独立 vendor/环境中演进；没有读取或复用方案3.1产物。校验优化、多线程和跨规则缓存按用户后续要求逐项检查，确认通过后分别登记阶段 commit，实际 hash 以 `CHECKPOINTS.md` 为准；本轮待审状态不预填 commit/tag。
