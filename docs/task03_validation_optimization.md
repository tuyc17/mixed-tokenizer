# T03 制品校验优化设计与验证增补

后续状态：本项已获用户确认并提交 `05cb99a44d89eebbd1a18a6e9b5007cb2cc78ea5`（`demo-t03-validation`）。下文保留当时单线程测试与评审口径；当前多线程增补另见 [T03 多线程编译](task03_multithreading.md)，不回改本报告历史数字。

本增补仅处理 T03 的第一项性能优化：减少已加载制品的重复读取、JSON 解析和一致性检查。多线程编译与原生跨规则缓存仍保持原状态，须在本项检查通过并提交阶段 commit 后分别实施。方案 3 独立演进，未使用方案 3.1 的代码、制品或结论。

本项将默认运行模式改为固定服务配置下的不可变内存快照。首次导入保留版本、profile、TokenizerInfo 布局、编译选项和内容摘要绑定；已加载制品通过内存绑定复用。额外诊断由 `MIXED_GRAMMAR_DEBUG_VALIDATION=1` 开启，默认关闭。它用于发现实现或部署中的不一致，不承担文法字节置换正确性的证明责任。

## S1 设计范围和运行合同

### 默认最小校验与 Debug 校验

默认模式的前提是制品由本项目可信准备程序生成，并按内容摘要句柄发布。这里的“可信”表示构建和发布流程受控，不能解释为任意外部 JSON 已经得到语义认证。摘要用于发现内容与版本绑定不一致，不是签名或制品来源证明。

首次导入和缓存命中承担不同职责。首次导入必须确认当前服务能消费该制品；命中只需确认请求仍属于已固定的服务实例和句柄，再返回已经验证的快照。字节转译、候选区间、ASCII 谓词及 lookahead observer 的算法不因本项变化。

| 检查项目 | 默认模式 | Debug 模式 | 保留原因 |
|---|---|---|---|
| 句柄格式与服务实例绑定 | 每次检查 | 每次检查 | 防止句柄或实例混用 |
| 格式、后端版本和编译能力 | 首次导入 | 重新读取时检查 | 拒绝不兼容制品和诊断制品 |
| profile、tokenizer、布局和编译选项摘要 | 首次导入并固定内存绑定 | 每次重新检查 | 保证同一混淆版本使用同一词表与文法 |
| 制品内容摘要和句柄摘要 | 首次导入 | 每次重新检查 | 检出首次导入内容错配 |
| 原生导入必须满足的结构条件 | 首次导入 | 首次导入并复查 | 避免不合法索引或结构进入原生代码 |
| 全词表逐 ID 字节与 tokenizer facade 的交叉核对、Python 深层计划诊断 | 由可信准备阶段保证 | 显式开启后执行 | Demo 排错，不置于默认命中路径 |
| 磁盘内容修改检测 | 已加载快照不重新读盘 | 每次重新读取并拒绝不一致 | 明确性能与诊断模式的区别 |

首次 profile 导入仍检查 TI 的字节载体类型、ID 唯一性与分类、padding、stop ID、布局摘要和模型宽度；仅把每个真实 ID 的字节与已加载 tokenizer facade 逐项交叉比较移入 Debug。首次 Grammar 导入仍运行 `validate_optimized_grammar`，检查数值图结构、AST 清理与本 Demo 子集。Python 计划深层遍历移入 Debug，但实际编译时原生 `ValidateAndIndex` 始终执行。这些最低结构条件不会被开关关闭。

拒绝时机因此可能改变。实测从有效 F05 制品删除一条 intervals 记录并重新计算合法摘要后，原版和 Debug 在入口返回 HTTP 400；默认模式的入口轻检查通过，随后原生编译 Future 失败，API 返回 HTTP 500 和通用错误，紧接有效请求能够成功。这是无效制品的诊断阶段差异，报告不得把全部负例写成 HTTP 400；合法制品的一致性合同不变。

开关在 tokenizer 实例首次建立 registry 时冻结。运行中改变开关、配置目录或 tokenizer 身份会报错，不能借此切换一个已加载实例的校验合同。`0` 或未设置表示默认模式，`1` 表示 Debug；其他值拒绝。

### 快照与编译结果的两个层次

制品快照保存已经绑定的 Grammar 与编译计划内容，用于避免请求入口和编译阶段重复解析。编译结果缓存保存实际生成的 CompiledGrammar，用于避免再次执行 XGrammar。两层均为最多 8 项的 LRU；profile 由 tokenizer 实例拥有，无全局强引用注册表。Grammar 和计划以不可变 JSON 字符串保存在 frozen dataclass 中，不向调用者暴露可变字典。两层都只发布完整结果；原生编译失败还会移除对应准备快照。它们不保存请求的 Matcher 状态。

入口默认路径为：请求句柄 → 固定实例身份检查 → 制品快照查询。编译默认路径为：请求句柄 → 固定实例身份检查 → 已完成编译上下文查询 → 返回 CompiledGrammar → 为本请求创建新 Matcher。编译命中不依赖准备快照仍驻留。编译未命中时才查准备快照，必要时首次导入，随后按现有专用字节编译入口重建，完成后再发布上下文。

已加载文件在磁盘上被修改或删除，不改变默认模式内的旧快照。这是明确的生命周期合同，而不是声称检测到了磁盘变化。新的 Grammar 使用新内容摘要句柄；新的 profile 需要新服务实例。若快照被淘汰，后续首次重新导入仍须通过绑定检查。Debug 模式用于现场复查文件变化。

### 进程边界

vLLM 的请求入口与引擎可以位于不同进程，二者各有自己的只读快照。不能依赖共享 Python 对象实现跨进程一致性。两侧必须依据相同 tokenizer/profile 合同、相同内容摘要句柄和相同 backend/serializer/options 导入制品。若同一句柄下的 payload 不同，首次内容摘要校验应拒绝差异；若一个进程已经缓存旧版本，另一个进程只能导入与该句柄相同的内容。

本轮仍要求部署期间 profile 和制品目录受控，未实现跨进程配置热切换、网络发布或签名认证。

registry 记录创建进程的 PID；fork 继承的 registry 明确拒绝使用，子进程须重新加载 tokenizer，不能沿用父进程锁或内存上下文。该检查用于防止把进程内快照误当作跨进程共享设施；正常 vLLM 各进程独立导入的流程不依赖 fork 共享。PID 门禁已进行源码审查，真实操作系统 fork 路径尚未单独集成验证。

## S2 一致性论证增补

### 前提

设固定服务身份为 I，合法制品内容为 A，内容摘要句柄为 H，确定性绑定校验为 V，既有混淆编译过程为 C。I 包含当前混淆 tokenizer 身份、profile、词表布局、编译选项和后端格式版本。假设 A 由已确认的可信准备流程生成，满足既有 FSM 及编译计划合同，内容摘要未发生碰撞，且进程内的私有快照未被外部代码修改；原 S2 对 C 的字节置换等价结论在其原范围内成立。

本项不推导“尚未发现反例，所以任意 schema 一致”。Debug 检查也不是对上述前提的充分证明。已知原生缺陷族的准入限制、非 FSM 限制、特殊控制集合和词表顺序仍按原合同处理。

### 未命中与命中

首次导入只有在版本和内容绑定有效后才构造快照 S=(I,H,A)。快照对外只提供不可变内容，随后执行的仍是 C(A)，不是另一种编译算法。因此未命中时，既有 S2 的输入与输出关系保持。

命中时，请求的 I 和 H 必须等于缓存上下文的 I 和 H。快照内容在存续期内不变，故再次执行 C 的输入仍是 A。返回此前成功生成的 C(A)，与按相同输入重建的结果在当前单线程、原生缓存关闭合同下对应。磁盘上的同名文件不参与这一推导；默认模式不承诺对其变化即时响应。

每请求从共享 CompiledGrammar 创建新的 Matcher。初态相同，随后接受相同 Token ID 历史时，状态转移函数未修改，故逐步 mask、accept、完成、终止和回滚结果保持一致。共享编译上下文不等于共享 Matcher，也不能把一个请求已经接受的 token 历史带给另一个请求。

Debug 模式增加重新读盘与诊断拒绝条件。对合法且未变化的 A，这些检查通过，C(A) 不变；对损坏或超出合同的 A，可提前拒绝。两种模式对无效制品的诊断覆盖可以不同，不能把这种差异写成合法输入上的文法不一致。

### 边界

本结论是对现有合法 FSM 制品的校验与复用策略的条件化证明，不扩展 XGrammar 的 schema 支持范围，不修复其原生语义缺陷，不证明任意恶意文件安全，也不代表多线程与跨规则热缓存已通过。

## S3 新增测试规格

| 类别 | 输入或操作 | 预期结果 |
|---|---|---|
| 默认命中路径 | 首次编译 F05，随后禁止文件读取、JSON 解析、摘要重算和原生编译，再次调用 | 返回同一已完成 CompiledGrammar；禁止项调用为零 |
| 默认与 Debug 等价 | 同一合法 F05/F07/F11/F12、相同 Token ID 历史 | 全部 248320 位 mask 与 accept/完成状态一致 |
| 首次绑定拒绝 | 错 profile、格式/后端版本、选项或非法句柄 | 默认模式仍拒绝，不能进入编译缓存 |
| 快照生命周期 | 默认首次加载后改写或删除文件 | 已加载快照保持；新实例重新导入按合同检查 |
| Debug 文件变更 | Debug 加载后改写 Grammar 或 profile | 后续校验拒绝；修复后正常路径可恢复 |
| Matcher 隔离 | 同一 CompiledGrammar 创建两个 Matcher，只向第一个接受 token | 第二个仍保持初态 |
| 失败不发布 | 删除一条 intervals 记录并合法重算摘要；失败后发送有效请求 | 原版/Debug 入口 400，默认原生编译失败为 500；有效后续请求正常，无失败半成品命中 |
| fork 隔离 | 子进程继承已建立的 registry | 明确拒绝，重新加载 tokenizer 后创建本进程实例 |
| 容量和淘汰 | 超过快照/编译 LRU 容量后重新访问旧句柄 | 有界保留；必要时重新验证与编译，结果相同 |
| 真实小模型 E2E | P4/P6、默认/Debug，代表约束的首次与重复请求及流式请求 | 原生 API 起服、真实采样、输出可还原；历史全 mask 对照通过 |
| 性能 | 原实现、默认新实现、Debug 新实现的首次与命中调用 | 分开记录入口校验、compiler 初始化、compile_handle 和 HTTP 指标 |

原单元与一般 FSM 回归继续执行；本项不以少量 E2E 代替原编译证明。固定随机 tiny 可能生成合法前缀直到 max_tokens，必须继续记为截断，不能计为完整 schema 成功。

## 实施和结果记录

本节记录本项完成后的实测结果。实现、单元测试、小模型 E2E 和性能对比已完成，当前提交用户检查；尚未创建阶段 commit，尚未进入多线程、原生跨规则缓存或 T04。

### 代码审阅入口

| 模块与接口 | 修改 | 不修改的结果与一致性依据 |
|---|---|---|
| `grammar_runtime._ArtifactRegistry` | 每 tokenizer 固定 profile、目录、模式和最多 8 个制品快照 | 原路径每次解析大型 profile；固定身份后可复用相同内容，不能跨 profile 命中 |
| `_GrammarSnapshot` 与 `_Profile` | frozen dataclass 保存绑定摘要与不可变序列化字符串 | 暴露可变 dict 会允许编译输入在校验后改变；字符串快照保持实际编译输入固定 |
| `_artifact_registry` 与 `validate_mixed_handle` | 同进程、同 tokenizer 的入口复用 registry | 入口和编译调用可重复处理同一 profile；复用后两者仍消费同一内容摘要绑定 |
| `_load_profile` 与 `_load_grammar` | 明确最小检查与 Debug 深检 | 直接删全部检查会接受错版本或错 profile；保留冷导入绑定后才允许热复用 |
| `MixedGrammarCompiler.compile_handle` | 默认先查完整编译 LRU，未命中才取得快照并编译；成功后发布 | 先读盘再查 LRU 仍支付旧开销；提前返回仅适用于同固定实例和同句柄的成功上下文 |
| Debug 分支 | 每次重新导入并检查磁盘 profile/Grammar | 默认快照不检查文件变化；显式 Debug 可保留 Demo 排错能力 |

例如，P4 服务收到绑定 P6 的 Grammar，首次 profile/layout/checksum 校验仍拒绝；F05 的相同有效句柄重复请求则复用同一个 CompiledGrammar。两个请求各建自己的 Matcher，某个请求接受 `d` 后完成，不会使另一个请求也完成。

本项没有新增 vLLM 或 XGrammar 源码补丁，没有修改序列化格式或重新生成 Grammar 制品。现有 XGrammar 适配仍使用 `max_threads=1、cache_enabled=False`，编译锁仍串行保护不同 schema 的构建。

### 已完成专项验证

| 层次 | 本项实际结果 | 证据 |
|---|---|---|
| 全单元回归 | `unittest discover` 共 116 个方法通过，171.142 s；已包含下行的 11 项缓存测试，不重复相加 | `regression-unit.log` |
| 独立校验缓存测试 | 11 个测试方法通过；含命中零重复操作、默认快照/Debug差异、错误绑定、失败恢复及两层淘汰 | `new-unit.log` |
| 默认与 Debug 编译差分 | 8 对真实 CompiledGrammar 的规范化缓存逐字段一致；294 次完整位图、188 次 accept 结果对照 | `equivalence.json` |
| 差分操作范围 | P4/P6 × F05/F07/F11/F12；逐 token rollback 后重放、EOS 后 rollback、reset 均一致 | `equivalence.json`；每侧合计 98 次 rollback、8 次 reset |
| 跨 profile 与新实例 | 两种模式均拒绝真实 P6 Grammar 进入 P4 registry；修改文件后新实例拒绝，已驻留默认快照保持 | `test_task03_validation_equivalence` 共 3 个方法通过 |
| 真实 API 主正例 | 51 条：39 条完整 schema 成功，12 条合法前缀截断 | `validation-e2e.json` |
| API 类型 | 48 条 SSE，3 条非流式；P4/P6、原版/默认/Debug、首次/重复请求 | 6 次独立服务启动；非流式补充在 P4 三模式执行 |
| API 负例与恢复 | 24 条负例；6 条无效计划后有效请求恢复；另 6 条模型 warm-up | 负例包含错误 profile、serializer、句柄及删除一条 intervals 记录 |
| E2E 全量位图 | 主正例及恢复请求合计 2544 次完整 mask 对照，无差异 | 每次 7760 个 uint32 word、248320 位 |

表中可移植交付证据位于 `docs/results/task03-validation/`。294 次差分与 2544 次 E2E 对照属于不同试验，不能将测试方法数、请求数和位图次数混算。原 T03 的全矩阵数字保留为历史证据；本项不是再运行全部 S3 配额后的重新认证。

新增独立编译差分套件的 3 个方法另行通过，用时 17.784 s，不在上述 discover 的 116 项内。因此本轮共 **119 个不同测试方法**，不是把专项重复运行的 7 项或 11 项再次相加。

三个关键复现见证：

1. 运行 `python -m unittest -v test_task03_validation_cache.ValidationCacheTests.test_warm_default_path_has_no_disk_json_hash_or_native_build`。先调用真实原生编译器建立缓存，再把文件访问、JSON、摘要和原生重编译函数设为一旦调用即失败；重复请求 10 次，实际返回相同 CompiledGrammar，未触发禁止项。测试没有制造假的位图或编译结果。
2. 运行 `python -m unittest -v test_task03_validation_equivalence`。F11 合法见证为 `{"action":"run_tests","path":"tests/unit_test.py"}`，原 tokenizer 得到 13 个正文 ID；P4/P6 的默认/Debug 两侧真实编译，逐字段 cache、完整 mask、accept 和回滚对照均通过。正文见证来自测试输入，不冒充随机模型自由生成的结果。
3. 运行 `scripts/run_task03_validation_e2e.py`。P4 默认模式 F07 的首次 SSE 实际还原为 `{"ok":false,"v":"中"}`，12 个生成 ID，完整成功；F11 为 128 个生成 ID后截断，输出仍是合法前缀，未计入 schema 成功。删除一条 intervals 记录并重算摘要的负例，默认 HTTP 500 后的有效请求恢复成功，原版/Debug 则在入口返回 HTTP 400。

专项 E2E 还比较了同模式首次/重复生成和跨模式生成，共 40 项 ID/还原结果一致检查通过。这些受控 greedy 样例的一致，不构成不同硬件或任意随机采样下输出字符串必然相同的保证。

实际 E2E 请求的采样 `temperature` 均为 `0`。结果 JSON 的 `cross_mode_comparisons` 中有一个历史命名键 `temperature`，其值为 `first` 或 `repeated`，表示 Grammar 首次/重复请求阶段，不能理解为采样温度；本次保留已执行脚本及其 SHA，不为字段改名覆盖原证据。

### 缓存命中时延实测

`scripts/benchmark_task03_validation.py` 在相同完整词表、相同 P4 制品和真实原生编译器上，对修改前 runtime 快照、默认新实现与 Debug 新实现进行对照。以下为本轮本机结果，单位均为毫秒；原版和 Debug 每 fixture 3 轮、每轮 5 次命中，共 15 个样本；默认模式每轮 1000 次，共 3000 个样本。

| fixture | 原版 P50 | 默认均值 | 默认 P50 | 默认 P95 | Debug P50 |
|---|---:|---:|---:|---:|---:|
| F05 循环正则 | 229.219833 | 0.003001 | 0.003000 | 0.003333 | 509.396833 |
| F07 JSON 对象 | 234.641041 | 0.003088 | 0.002833 | 0.004208 | 446.766958 |
| F11 Agent 路径 | 228.165083 | 0.002992 | 0.002875 | 0.003458 | 447.521667 |

本机默认模式已编译命中 `compile_handle` 均值约 **3 微秒**。该结果表示固定实例和句柄检查加 LRU 查询，不包含等待另一条首次编译占有编译锁的排队时间、网络、模型计算或首次制品导入。Debug 完整复查比旧实现更慢，因为它按当前完整 profile/TI 与计划诊断合同重新检查；其目的为排错，默认关闭。

F11 的调用分解如下，均为 3 次冷调用的中位数。`compile_cold` 的前提是同一 tokenizer 的请求入口已经导入该制品；跨进程第一次加载仍各自发生。

| F11 调用 | 原版 ms | 默认新实现 ms | Debug 新实现 ms |
|---|---:|---:|---:|
| 首次入口校验 | 417.805 | 394.781 | 737.526 |
| 入口后创建 compiler | 436.950 | 98.485 | 83.793 |
| 首次 compile_handle | 251.792 | 21.955 | 454.966 |
| 其中原生混淆编译调用 | 22.949 | 21.783 | 17.734 |

原生调用包含 C++ 计划反序列化和 `ValidateAndIndex`；默认并未关闭这些检查。首次 TI 初始化仍约 98 ms，首次入口仍约 395 ms；不能将命中的微秒时延写成首次请求时延。

环境为 macOS 26.6.2、arm64、10 逻辑 CPU、Python 3.12.14；测试开始/结束的 1 分钟 load average 约 5.03/5.24。原始样本含 CPU 时间、min/max、P95、源码 SHA，交付归档见 `docs/results/task03-validation/validation-benchmark.json`。此为函数级测量，不是 HTTP TTFT，也不是 910B 性能。冷调用只有 3 个样本，其分位数仅作样本描述。

真实 HTTP 补充观察中，每模式 8 次重复 SSE 的 TTFT 中位数为：原版 726.948 ms、默认 7.632 ms、Debug 1244.725 ms；默认范围为 5.429–58.293 ms。这个小样本包含本机调度与模型处理，测试期间另有单元回归负载，不能当作严格的因果性能实验。首次请求包含 profile/TI/Grammar 首次处理成本，未与重复请求混合汇总。该观察不用于判断 27B/910B 或边云系统的 TTFT、吞吐指标达标。

### 配置与复现命令

基础安装和制品准备按 [T03 复现指南](task03_reproduction.md) 执行。以下命令从仓库根目录运行，先设置该指南中的 `T03_PY`、`PYTHONPATH`、`DYLD_LIBRARY_PATH`、`MIXED_TOKENIZER_SOURCE_DIR` 和 `MIXED_GRAMMAR_TEST_INPUTS`。

```sh
# 独立校验缓存回归
"$T03_PY" -m unittest -v test_task03_validation_cache

# 同时记录原版、默认新实现和 Debug 新实现
"$T03_PY" scripts/benchmark_task03_validation.py \
  --manifest "$MIXED_GRAMMAR_TEST_INPUTS/e2e-manifest.json" \
  --report artifacts/t03/validation-optimization/repro-benchmark.json

# 真实 vLLM 小模型与 HTTP 对照
"$T03_PY" scripts/run_task03_validation_e2e.py \
  --manifest "$MIXED_GRAMMAR_TEST_INPUTS/e2e-manifest.json" \
  --logs artifacts/t03/validation-optimization/repro-e2e-logs \
  --report artifacts/t03/validation-optimization/repro-e2e.json
```

基线源文件随仓库保存在 `tests/baselines/task03_validation_runtime.py`，SHA256 为 `1ab5ad5ec9089a8febf8f7a5648103a02e76e2944897596f7e2bae66661aa2cc`。它仅供原版对照，不会由正常服务入口导入。两个脚本使用相同固定权重和制品；HTTP 脚本为原版创建隔离的临时源码 overlay。

手动服务按原复现指南拉起时，可在原启动命令前设置 `MIXED_GRAMMAR_DEBUG_VALIDATION=0`，或省略此变量以使用默认模式；排错时设置 `MIXED_GRAMMAR_DEBUG_VALIDATION=1` 后重新起服。不能在已运行服务中修改环境变量切换模式。标准 API 请求字段无需增加校验开关，客户端不能按请求覆盖服务固定模式。

```sh
# 先按原指南设置 T03_DEPLOYMENT 和 MIXED_GRAMMAR_DIRECTORY。
# 将下行的 0 改为 1，才会启动 Debug 服务。
MIXED_GRAMMAR_DEBUG_VALIDATION=0 "$T03_PY" - <<'PY'
import os
from pathlib import Path
from mixed_tokenizer.service import service_command, service_environment
command = service_command(Path(os.environ['T03_DEPLOYMENT']), 8129)
command += ['--structured-outputs-config',
            '{"backend":"xgrammar","disable_any_whitespace":true}']
environment = service_environment()
environment['MIXED_GRAMMAR_DIRECTORY'] = os.environ['MIXED_GRAMMAR_DIRECTORY']
environment['MIXED_GRAMMAR_DEBUG_VALIDATION'] = os.environ['MIXED_GRAMMAR_DEBUG_VALIDATION']
os.execve(command[0], command, environment)
PY
```

请求构造、标准 `/v1/completions` 调用及混淆输出还原沿用原指南第 4 节。新的性能优化不改变请求 schema 字段或混淆 prompt 载体。
