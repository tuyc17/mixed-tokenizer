# T03 多线程编译增补（S1 / S2 / S3）

本项在已确认的制品校验优化之后，开放**一个 Grammar 内各状态的原生并行缓存构建**。不是把多个 schema 的编译改为并发，也没有启用 XGrammar 原生跨规则缓存。校验优化检查点为 `05cb99a44d89eebbd1a18a6e9b5007cb2cc78ea5`，tag 为 `demo-t03-validation`。用户于 2026-11-12 确认 V2；本版补充实际补丁、HTTP负例和恢复边界后进行阶段提交，hash 以 `CHECKPOINTS.md` 为准。本项不包含 V3 实现或 T04。

## S1：设计与接口

### 线程数独立于制品语义

旧 profile 和 Grammar 句柄可以继续使用，不需要重新混淆、导出或更改内容摘要。`max_threads` 只决定状态任务由多少工作线程执行，不改变字节表、词表布局、构建计划或约束语言。

| 配置位置 | 本轮含义 | 值与生效范围 |
|---|---|---|
| profile 的 `compile_options` | 可信准备及一致性参考的固定选项，属于已有制品合同 | 保持 `max_threads=1, cache_enabled=False`，不改格式、版本或摘要 |
| Grammar 的 `capability.max_threads` | 同一历史制品合同的声明 | 保持 `1`，不是在线线程数覆盖项 |
| `MIXED_GRAMMAR_MAX_THREADS` | 在线缓存重建实际使用的资源参数 | 默认 `8`；接受字符串 `1` 至 `8`；其他值明确拒绝 |
| 原生 `GrammarCompiler` 实例 | 真正执行状态任务的编译器 | `max_threads=N, cache_enabled=False` |
| 服务 registry / compiler | 固定资源参数的作用域 | 首次加载冻结 N；请求不能指定 N；运行中修改环境变量拒绝，需新服务实例 |

这里保留制品中的 `1` 是为了兼容已经确认的准备合同，不是忽略环境配置。代码显式使用独立资源参数构造在线编译器；两者不得再次混用。最大值 8 是本轮支持和测试边界，不是多线程原理上只能支持 8。XGrammar 普通原生接口的线程范围不被这项门禁收窄。

### 修改范围与执行顺序

**XGrammar 原生已经支持多线程，V2 复用已有实现。** C++ 功能增量只有两项：放宽我们此前加入的三个专用入口单线程硬门禁；把我们新增的诊断 trace `push_back` 放入原有 cache map 互斥锁。Plan 在投递前完成校验及索引、每状态私有 Matcher/临时数据、原 map 锁、ThreadPool 和 Join 机制均在 V2 前已存在。本轮审查并验证这些机制，不把它们列为新实现。

| 模块 / 函数 | 本项修改 | 不修改时的具体问题 |
|---|---|---|
| `grammar_runtime.py` / `_compiler_max_threads`、`_ArtifactRegistry` | 解析并冻结资源参数；热命中时检查未变化 | 只修改 C++ 门禁仍会按 profile 中的 `1` 实例化编译器；在线实际仍为单线程 |
| `grammar_runtime.py` / `MixedGrammarCompiler.__init__` | 用 N 创建 XGrammar 编译器；公开只读 `max_threads` 供诊断 | 若随请求覆盖 N，旧编译上下文与当前配置混用，性能对照也失去可追溯性 |
| `grammar_compiler.cc` / `PrepareByteGrammar`、`CompileOptimizedByteGrammar`、`InspectCompilation` | 专用入口从只允许 1 改为允许 1–8；继续拒绝 `cache_enabled=True` | 合法的 N=8 请求被旧门禁拒绝，缓存重建无法执行 |
| `grammar_compiler.cc` / `MultiThreadCompileGrammar` | 将新增 trace 的 `push_back` 纳入原有 map 互斥锁；原生并行计算算法不变 | 两个线程同时对共享 trace vector 执行 `push_back` 会产生数据竞争；事后排序不能修复内存竞态 |
| `python/xgrammar/compiler.py`、`include/xgrammar/compiler.h` | 仅更新注释/docstring，没有新增编译或调度算法 | 使用者无法区分准备合同、执行参数和关闭的原生跨规则缓存 |

在线顺序为：绑定与句柄校验 → 查完整编译上下文 LRU → 未命中则载入不可变制品快照 → 反序列化 Grammar/Plan → 串行完成 `ValidateAndIndex` → 为每个可扫描状态提交任务 → 各任务计算原生缓存 → 互斥合并 → `Join()` → 成功后发布完整 CompiledGrammar → 每请求创建独立 Matcher。

保留 Python 编译锁，同一个 `MixedGrammarCompiler` 同时只执行一次 `compile_handle` 冷编译。单 Grammar 内才由 C++ 线程池并行。准备阶段、计划解析及索引校验仍是串行工作；编译结果命中不创建线程池，不重建 Grammar 缓存。V1 的默认最小校验、可选 Debug、不可变快照和 LRU 生命周期不变。

### 原生缓存的三个层次

1. 本轮并行构建的是一个 CompiledGrammar 内按状态索引的 token 分类缓存，供后续 Matcher 复用。
2. 已有八项 LRU 复用的是同一固定编译器实例内完整编译结果，命中时无需重新编译。
3. XGrammar 原生跨规则缓存会复用其他规则/其他 Grammar 的中间结果，本项继续关闭。不能把前两项写成已支持第三项。

## S2：一致性论证

结论是：在既有方案 3 支持范围、固定制品及关闭原生跨规则缓存的前提下，线程数 1–8 改变任务调度顺序，不改变规范化后的缓存字段及 Matcher 可观察结果。本项不扩张原 S2 的 schema 支持范围，也不把已知原生缺陷改成正确语义。

### 条件与逐步论证

设 G 为混淆优化图，TI 为冻结的混淆 TokenizerInfo，P 为通过 `ValidateAndIndex` 的构建计划。对于可扫描 ParserState s，该状态的结果记为 `C_s = F(s, G, TI, P)`。

| 条件 | 源码保证 | 对结论的作用 |
|---|---|---|
| G、TI、P 在任务执行期间不修改 | 计划在提交任务前完成索引，以 `shared_ptr<const ByteCompilationPlan>` 传递；词表和图只读 | 同一状态看到相同输入，不依赖先后执行的其他状态 |
| 状态计算临时数据独立 | 每任务创建自己的 Matcher、Earley 状态、临时 ID 列表和 trace | 一个任务的游标、栈或回溯不影响另一任务 |
| 没有历史相关规则缓存 | 三个专用入口继续拒绝原生 rule cache | `F` 不依赖其他任务是否先填充跨规则缓存 |
| 发布共享容器时互斥 | cache map 与 trace vector 在同一个锁内写入 | 消除容器竞态；锁外只做线程私有计算 |
| 完成后才返回 | 原生 `Join()` 等待任务结束并传播异常 | 不把尚未完成或失败的半成品发布到 Python LRU |

因此，每个 s 的计算与单线程相同；遍历所有可扫描状态并按相同状态键合并后，结果集合相同。四处既有适配分别保证优化图、原候选事件、πASCII 判定与 lookahead observer 的输入行为对应。本轮只改变这些独立状态计算的调度，原 S2 的字节/Token ID 对应关系继续成立。

实际序列化 JSON 的 unordered map 项次序可能随插入顺序改变。验收必须按完整 ParserState 数值键归一化缓存，再比较 accepted/rejected/uncertain、位集及分类方式；不能要求序列化文件逐字节相等，也不能只比较文件 hash。诊断 trace 在 `Join` 后排序，仅用于结果可重复阅读；排序不替代发布时的锁。

### 异常与恢复

工作线程抛出异常时，原生线程池收集异常，`Join()` 完成等待后向调用者传播；`compile_handle` 只有成功返回后才写完整结果 LRU。失败编译可能在局部 map 中留下部分条目，但局部 CompiledGrammar 不被返回或缓存。原生单测在实际 worker 查询 observer 时制造错误，再在同一 compiler 上用健康 plan 直接执行冷编译；原生 cache 关闭，故该调用确实重建缓存。

HTTP恢复请求则使用此前已成功编译的合法句柄，可能直接热命中，不要求或证明新Grammar冷编译恢复。计划入口校验失败、实际worker异常、HTTP同服务可用性是三种不同证据，必须分别记录。

证明依赖固定版本原生 ThreadPool 的异常机制和现有只读调用合同；它不是 C++ 全程序无数据竞争的形式化证明。本轮给出代码审查、重复并行差分和异常恢复证据，不把没有执行的 ThreadSanitizer 检测写成已通过。

## S3：新增测试规格

| 编号 | 场景与方法 | 必须观察的结果 |
|---|---|---|
| MT01 | 专用三入口，线程数逐个取 1–8；原生准备、混淆编译、诊断 | 准备产物对应；规范化缓存和 trace 与线程 1 一致 |
| MT02 | 0、负数、9 及服务配置非整数；有效线程数配 `cache_enabled=True` | 专用入口明确拒绝；普通原生 API 范围不被收窄 |
| MT03 | 原生 A1、混淆 B1、混淆 B2/B4/B8；一般 FSM 和完整目标词表 | 全 word 位图、accept、EOS/完成/终止、rollback/reset 一致，不只比较最终文本 |
| MT04 | 四处适配见证：低层优化图、候选 N=998/999/1000、全字节 πASCII、lookahead 后缀/首次完成 | 缓存及分支事件一致；不因位图碰巧相同漏掉事件变化 |
| MT05 | F13/F14 已知原生缺陷与 F15 前端能力门禁 | COMPAT/SEMANTIC/GUARD 分开记录，仍拒绝不应开放的输入 |
| MT06 | 8 线程重复诊断；工作线程故障后同编译器健康恢复 | trace 无缺失/重复或非确定内容；失败不发布半成品，后续成功 |
| MT07 | 旧 profile/handle 不重建，服务线程 1 与 8；环境运行中变更 | 旧内容摘要不变且可用；固定实例拒绝更换资源参数；缓存命中仍不执行编译 |
| MT08 | tiny 真 vLLM API，固定完整词表、权重、prompt/profile/schema/采样参数；单线程与8线程 | 两种服务都真实采样；同 ID 历史回放全位图等价；长度截断不计 schema 成功 |
| MT09 | 相同旧制品，线程 1/2/4/8，单线程基准与小图/复杂图；冷入口及 LRU 热命中 | 报告样本数、均值/中位数/p95、计时边界和资源条件，不承诺 8 倍或每种 schema 都更快 |
| MT10 | 现有 T01/T02/T03 单元回归 | 逐项统计本轮方法数与单独运行项，避免重复累计为新增覆盖 |

## 实测结果与复现

### 单元与源码审查

主回归执行 127 个测试方法，158.188 秒，全部通过；补充最终 5 组多线程测试，20.409 秒，全部通过，其中 4 个方法与主回归重复、1 个原生缺陷方法新增，因此合计 **128 个不同方法**。`test_task03_thread_native.py` 的 4 项包含在主回归内，不再额外相加。

| 证据 | 实际结果 | 计数说明 |
|---|---|---|
| 四适配与阈值 | 22 个 hook/profile 组合 × 4 线程数，88 对 native/mixed | 比较规范化全缓存与诊断 trace；含 998/999/1000 及 5 种 observer |
| 生成一般 FSM | 64 个源 × P4/P6 × 4 线程数，512 对 | 使用包含全部 256 字节的测试词表；与下面目标模型完整词表分开统计 |
| 完整目标词表 | F05/F07/F11/F12 × P4/P6 × 1/2/4/8，共 32 对 | 1,176 次 248320 位完整 mask 比较；752 次 accept 结果比较，零差异 |
| 原生缺陷 | F13/P4、F14/P9、F15/P4 各 1/2/4/8，共 12 诊断 | 固定原生行为对应；正常准入仍拒绝 |
| 同图并行诊断 | 线程 8，native 和 mixed 各 20 次，共 40 次 | 排序 trace 与完整缓存逐次一致 |
| 真实 worker 故障 | 线程 2/4/8，compile 与 inspect 两入口 | 缺失 observer 查询在 worker 抛错；同 compiler 健康恢复 |
| 资源与旧制品 | 默认 8、有效 1–8、9 种非法环境值、运行中变更 | 旧制品字节不变，正常复用，非法/变更拒绝 |
| 补丁可部署性 | 干净基线累计、V1 加增量两条 git apply 路径 | 两条路径最终六文件与测试 checkout 一致 |

测试代码第一轮对 F15 的拒绝文案假定过严；实际由原生不支持检测先行拒绝。最终测试记录实际拒绝原因，未改变产品能力或放宽门禁。初轮日志被最终重跑覆盖，本轮保留上述最终通过日志，不声称初轮失败报告已归档。

独立审查确认：Plan 只读共享、每任务 Matcher 和临时状态独立、map/trace 同锁发布、Join 成功后返回、Python 成功后发布 LRU；未发现新增正确性问题。未执行 ThreadSanitizer。

### 性能与真实 E2E

性能测量已完成。环境为 macOS arm64、10 逻辑 CPU、Python 3.12.14，使用完整目标词表；每个冷配置 5 轮，共 24 配置。构造 compiler、加载 TI 和可信准备不计入下面冷编译函数时延；原生缓存关闭，真实计算，没有 mock。改变 trial/domain 顺序减轻固定执行顺序的影响。

| 场景 | 线程数 | 原生冷编译中位数 ms | 混淆 P4 中位数 ms | 混淆 P6 中位数 ms |
|---|---:|---:|---:|---:|
| F05 小循环 | 1 | 0.078 | 15.963 | 15.674 |
| F05 小循环 | 2 | 0.076 | 15.887 | 16.082 |
| F05 小循环 | 4 | 0.110 | 15.938 | 15.863 |
| F05 小循环 | 8 | 0.146 | 15.867 | 15.883 |
| Coding Agent | 1 | 8.242 | 26.023 | 30.124 |
| Coding Agent | 2 | 5.806 | 23.068 | 26.614 |
| Coding Agent | 4 | 5.742 | 22.670 | 26.297 |
| Coding Agent | 8 | 5.571 | 22.746 | 26.762 |

大图混淆 8 线程比 1 线程约快 1.144× / 1.126×，P4/P6 时延分别减少约 12.6% / 11.2%。小图没有稳定并行收益；原生小图 8 线程还慢于 1 线程。4 线程在大图上略快于 8 线程，但差别小且仅测 5 轮，不据此判定最优。默认 8 对齐原生资源设置，部署时可按 CPU 配额和 schema 测量选择 1–8。

小图为 `(ab|ac)*d`，实际分类缓存有 3 个条目。大图为 Coding Agent 的多文件检查报告：最多 16 个 file，每个包含 16 种检查的状态，path/note 使用无界正则；不是有限枚举。大图有 62 个规则、41,726 个 per-rule 序列化图状态累计，真正用于分类缓存的条目为 536，不能混淆两种数量。

| 串行阶段中位数 ms | F05 小图 | Coding Agent 大图 |
|---|---:|---:|
| 原生语义前端 | 0.035 | 0.383 |
| prepare 导出图与计划 | 273.529 | 285.116 |
| P4 转译与序列化 | 122.819 | 343.697 |
| P6 转译与序列化 | 122.893 | 349.140 |

原生冷入口包含 optimizer，混淆冷入口包含 Plan 解析及索引校验，因此两种入口的总数值不是同一工作集的并行内核对比。线程加速比按同一 domain 对 1 线程计算；串行准备不随此参数并行。

最小校验热 `compile_handle` 测量为 P4/P6 × F05/F11 × 1/2/4/8，共 16 配置，每配置 5 批，每批 1,000 次，共 80,000 次调用。每批总时长除以 1,000 后，各配置五批中位数为 **2.53–2.99 微秒**，均值为 **2.52–3.40 微秒**；默认 8 线程四组合均值为 **2.53–3.04 微秒**。结果中的 p95 是五批“平均每调用时延”的 p95，不是单次调用或 HTTP 请求的尾延迟。热命中不创建工作线程，不构建缓存。

真实 E2E 最终通过。P4/P6 分别以 1 和 8 线程启动，共 4 个实际服务；启动日志核实 1/1/8/8，实际服务进程加载本轮动态库。共 **34 条正向（32 SSE、2 非流式）、16 条负例、4 条失败后恢复**，另有 4 条模型预热。34 条主正向中 **26 条完成 schema，8 条 F11 为合法前缀截断**，不能写成 34 条 schema 成功。

16条负例的组成是 **4类输入 × P4/P6 × 线程1/8**，不是16种不同故障。实际状态如下：

| 负例 | 输入或故障及检测位置 | 实际 HTTP 状态与次数 |
|---|---|---|
| `wrong_profile` | 制品与当前 profile 绑定不符，入口绑定检查拒绝 | 400 × 4 |
| `wrong_serializer` | serializer 版本不符，入口版本检查拒绝 | 400 × 4 |
| `invalid_handle` | 传入 `../grammar.json`，句柄格式检查拒绝 | 400 × 4 |
| `native_plan_missing_interval` | 计划缺失 interval，在原生入口 `ValidateAndIndex` 失败，尚未进入 worker | 500 × 4 |

4条HTTP恢复是在上述4个服务中各进行一次：缺失interval请求失败后，**不重启服务，继续请求此前已成功编译的合法句柄**。这些句柄可能命中完整编译缓存，验证的是同服务可用性和异常隔离；没有修复错误制品、重新提交修复后原句柄或强制新Grammar冷编译。因而不能把4条HTTP恢复写成冷编译恢复。真实worker错误后同compiler健康冷编译由原生单测另行覆盖（线程2/4/8、compile与inspect两入口），不混入这4条计数。

实际采样历史由独立原生 Matcher 重放，完成 **1,696 次全 248320 位 mask 对照，零差异**；线程 1/8 的 **17 组对应请求**在 prompt/output Token ID、还原文本、finish_reason 与 outcome 上完全一致。服务启动及重放使用真实 tiny 前向/采样，没有 mock。恢复请求与预热不加进 34 条主正向成功率分母。

E2E 证据采集首轮把 dyld 的弱符号提示误识别为库加载行；实际 1 线程服务测试本身通过。收窄日志正则后完整重跑 1/8，最终 wrapper 通过；运行时实现、C++ 源码及动态库未因此修改。

可移植单元、性能、E2E 及补丁证据保存于 `docs/results/task03-threading/`；本机完整输出位于 `artifacts/t03/multithreading/`。上述函数级性能和 CPU API 结果不用于宣称 910B3 或边云指标达标。Word 评审报告为 `docs/reports/混淆字节约束解码_方案3_T03多线程编译实现与验证增补.docx`。

### 补丁与升级

- 干净基线：累计补丁 `patches/xgrammar-0.2.8-scheme3-byte-grammar.patch`，41,240 bytes，SHA256 `b849c2dadffb654eaaf581df9ac8e484f236fc8b63dd73d39d25b7856811ca71`。
- 已安装 V1：三文件增量 `patches/xgrammar-0.2.8-scheme3-threads.patch`，6,251 bytes，SHA256 `2daa694a7e6a4728d365ca298efbf54c4d26633fe96cdbf9c03224f70465712f`。不要重复应用累计补丁。
- 两条路径已实际 apply 并验证最终源文件一致；应用后重新构建库。原制品和句柄保持不变。

### 复现命令

先按 [集中式复现指南](task03_reproduction.md) 完成独立环境、本轮 XGrammar 补丁重建、完整词表 tiny 和 `e2e-inputs/e2e-manifest.json` 准备。已有 V1 制品可直接复用；不要为了线程数8修改 profile/handle 内的 canonical `1`。以下从仓库根目录执行，`SOURCE_DIR` 指向已校验的原 tokenizer 目录。

```sh
export T03_PY="$PWD/.venv-t03/bin/python"
export MIXED_TOKENIZER_SOURCE_DIR="$SOURCE_DIR"
export MIXED_GRAMMAR_TEST_INPUTS="$PWD/artifacts/t03/e2e-inputs"
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/artifacts/t03/vendor/vllm:$PWD/artifacts/t03/vendor/xgrammar/python${PYTHONPATH:+:$PYTHONPATH}"
# 仅本机macOS源码加载需要；Linux部署按原生库安装方式处理。
export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
"$T03_PY" -m unittest test_task03_thread_native test_task03_threading -v
"$T03_PY" scripts/benchmark_task03_threads.py --trials 5 --warm-iterations 1000
"$T03_PY" scripts/run_task03_thread_e2e.py --max-tokens 128
```

本轮 `run_task03_thread_e2e.py` 使用 macOS dyld 日志核验实际加载库，非 darwin 平台会明确拒绝；这是本机证据采集脚本的限制。910B 的服务仍按标准API流程部署，在 T04 补充对应加载库证据，不能把本机 wrapper 可移植性当作算法支持范围。

手工起服务时，在复现指南的原启动命令前设置 `export MIXED_GRAMMAR_MAX_THREADS=8`，或设为 `1` 做对照。服务日志必须出现实际 `max_threads=8 cache_enabled=False`；仅检查环境变量不足以证明配置已传入引擎。两个线程数各启动新服务，不能在同一服务运行中切换。旧库虽然已有专用接口，仍会以旧单线程门禁拒绝8，因此必须重建本轮库；不允许静默回落为单线程后记作多线程测试。

## 仍未开放的能力

原生跨规则缓存、多个 schema 的并行冷编译、运行中改线程数/profile、非 FSM、新前端参数、其他后端均未因本项自动获得支持。27B 正式权重、910B3、多模态、thinking、MTP 及设备异步验证仍按既有阶段计划执行。CPU tiny 的编译耗时和 TTFT 只能用于本机比较，不能当作 910B3 或未来边云指标达标结果。
