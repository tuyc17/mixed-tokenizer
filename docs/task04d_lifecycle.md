# T04-D 生命周期 资源边界与原生路径验证

状态：实现与验证完成，待整体审阅；10 个单元方法通过（41.376 秒），隔离层 392 次完整 mask 比较一致；最终真实服务 run4 通过，3 次起服、32 轮生命周期、12 个普通原生回归、252 次完整 mask 比较一致。本项只增加测试与复现脚本，没有修改独立运行模块、vLLM 或 XGrammar；未新增 CPU 异步平台适配，未 commit 或推送。基线是 T04-A 检查点 `fa6a09498fd4bf6294622d7bd39d95556bd9744d`，不使用方案 3.1 代码或制品。

本项把真实 HTTP 服务、真实编译器及 Matcher、真实主机控制类模拟三种证据分开。HTTP 连接关闭并不说明请求一定处在编译等待或调度队列；这些精确阶段由原生对象的状态和调用记录证明。服务类名 `AsyncLLM` 表示异步 API，并不表示本机 CPU 启用了异步推理调度。

## 实现位置与验证对象

| 文件 | 作用 | 未替代的计算 |
| --- | --- | --- |
| `tests/test_task04_lifecycle.py` | 12 个不同 schema 的缓存淘汰、活动 Matcher、同句柄并发首次编译、异常恢复、资源界限、32 轮输出清理和未调度取消。 | 使用实际完整目标词表、原生编译器、混淆编译器、Matcher、OutputProcessor 和 Scheduler；不伪造 mask。 |
| `scripts/run_task04d_lifecycle.py` | 顺序启动混淆服务、故障后重启服务、原生服务；运行 32 轮 HTTP 生命周期、原生回归和明文探针。 | 实际固定随机模型、HTTP、sampler、API 取消和 EngineCore 进程；没有替换模型输出。 |

隔离测试中同句柄编译计数只包住原生入口并完整调用原函数。Future 测试在 Python 调度交接点阻塞，然后执行真实 `compile_handle`；它不是 C++ 编译线程可被安全中断的验证。资源测试对部分阈值做临时降低，只验证对应拒绝分支，不证明机器承受默认最大规模。

## 生命周期覆盖与证据边界

| 阶段 | 验证方法 | 应观察到的结果 |
| --- | --- | --- |
| Grammar 编译等待中取消 | T04-B `test_AS05_cancellation_late_future_output_eos_and_length`：真实 manager 生成 Future、真实 Request 进入编译等待、真实 Scheduler 取消；稍后完成原编译函数。 | 请求不重新进入请求表，保持 FINISHED_ABORTED。此项属于主机时序模拟。 |
| Grammar 已完成但尚未调度 | 本项 D10：调用原生 `_handle_blocked_waiting_request` 提升到 WAITING，确认请求确在等待队列且计算和 Matcher 推进数均为 0，再调用原生 `finish_requests`。 | 请求表与等待队列均移除；下一轮 schedule 不分配模型 token。P4/P6 分别验证。 |
| 已调度后迟到结果 | T04-B AS05：实际 Scheduler/EngineCore abort queue 处理和晚到模型结果。 | 已取消请求不生成新输出，不推进 Matcher；不模拟设备 event。 |
| 生成前后断开 HTTP | 本项真实服务：收到 HTTP 响应头后直接关闭，或读到真实 token 后关闭。 | 日志必须出现该请求标识对应的原生 abort 事件；不是只判断客户端 close 成功。关闭响应头时不能精确断言当时处在 prefill、编译或排队的哪一处。 |
| 正常结束及错误拒绝 | 真实 F07 完整结束、错误 profile 的合法形状句柄拒绝；每轮随后提交 F01。 | 正常请求完成，错误请求 400；后续 F01 仍成功且完整 mask 回放一致，无无约束降级。 |
| 输出对象回收 | 32 轮实际原生 OutputProcessor：尚未输出取消、输出不完整 UTF-8 后取消、length 完成、完成后重复取消。原生和混淆两侧共 64 次对象生命周期。 | request_states 和 external_req_ids 清空；重复取消无新增结果；晚到输出被忽略，不污染下一请求。输入的引擎 token 事件是测试给定，不能当成模型实测。 |
| EngineCore 进程故障 | 仅向本测试服务唯一 EngineCore 子进程发送 SIGKILL，然后重启服务。 | 故障后的请求失败；重启后旧句柄与该新服务尚未见过的新句柄都成功。它证明进程重启恢复，不证明原进程在 fatal 故障后继续可用。 |

真实 HTTP 32 轮分为：16 次断开、8 次完整结果、8 次预期拒绝，每轮有独立合法恢复请求。 最终接受的矩阵总计 82 个 completions API 请求：56 个完整 200 结果、9 个预期 400、16 个主动断开的流、1 个 EngineCore 故障后的预期失败；其中 52 个约束请求全部完成并终止。12 个原生回归和一个 echo 校准分别计数。记录原生运行/等待 gauge 回到 0，并结合请求 abort 日志和恢复请求判断；该 gauge 不能替代逐 KV block 的设备回收证明。

## 缓存隔离与一致性

采用 12 个真正不同的原生 EBNF：`root ::= "D00:" [a-z]+ "!"` 至 `D11`。每个约束独立经过原生语义前端、Grammar/Plan 转译和混淆缓存重建；并非给相同文件改名或只修改摘要。词表宽度始终为 248320。

在“线程 1/8 × 规则缓存关闭/开启”四组中，依次编译 12 个 schema，验证完整上下文和准备快照两个 LRU 均不超过 8 项。先让 D00 Matcher 接受 `D00:ab`，再将 D00 从 LRU 淘汰，然后继续接受 `cd!`；实际原生与混淆 mask、accept、完成状态保持对应。重新编译 D00 获得新 CompiledGrammar 对象，而旧请求持有的 Matcher 继续有效。

同一新句柄由 8 个线程同时进入 `compile_handle`，真实原生编译入口只调用一次，返回同一个编译上下文；创建的 8 个 Matcher 分别持有请求状态。推进一个 Matcher 不使其他 Matcher 完成。这里的 8 个调用方不等于 8 个 schema 并行编译，也不等于服务能达到 8 个并发模型请求。

另注入缺少候选状态的 Plan，真实 native 编译拒绝后检查失败句柄未留在上下文或快照缓存；旧句柄仍命中，另一个新句柄真正编译成功。此负例触发的是原生 Plan 校验，不称为 worker 线程崩溃。

结论沿用 S2：缓存只改变编译产物的查找和存活时间，每请求 Matcher 对其已接受 ID 历史负责。淘汰不销毁仍被请求持有的上下文；相同历史逐 word 比较全部 7760 个 int32，即 248320 位，不能用哈希相同替代。

## 资源边界和未实现的限额

| 资源 | 实测方法 | 结论边界 |
| --- | --- | --- |
| 输入 envelope | 原始 4 MiB 上限的前一字节、恰好上限、超一字节；大部分负载是合法 JSON 尾部空白。 | 边界可解析，超界拒绝；截断为 0 不能绕过。不是 4 MiB 文本 BPE 性能或最大 token 容量测试。 |
| JSON 文件与解析器 | 对真实 Grammar 文件将测试阈值设为实际文件字节数前后，调用真实读取和解析；重复键、NaN、非法尾随内容拒绝。 | 验证默认 64 MiB 所用检查分支，但未实际分配 64 MiB 制品做容量压测。 |
| 状态和边 | 对有效 FSM 按实际状态/边数分别设置阈值 N+1、N、N−1。 | 上限内和边界通过，超界拒绝；不是默认十万状态/五十万边容量测量。 |
| Observer 节点 | Python 深层验证器降低节点阈值；另对完整词表调用真实 C++ producer 的 `max_observer_nodes` 参数，实测该 fixture 的最小成功预算为 1,823,395。 | producer 同时限制临时 suffix-domain，所需预算不等于最终序列化 Observer 节点数量；不能按最终 2 节点推断准备开销。 |
| Observer 边 | 有效 fixture 覆盖 0–255；负数、256、布尔值和重复字节拒绝。 | 验证字节域和结构边界，不证明所有最大 Observer 图都能低开销运行。 |
| 候选区间 | 使用真实 Plan，验证负下界、超词表上界、重叠、缺范围及计数不一致。 | 当前没有独立的“候选区间数量”配置；数量受精确可扫描状态覆盖、词表边界与整体文件大小约束。不得声称存在尚未实现的单独配额。 |
| 源 schema | 原生 JSON 嵌套深度上限前后；F13/F14 优化后语义门禁、F15 源 schema 门禁。 | 已知缺陷仍拒绝；未将原生已知缺陷修成新语义后冒称严格兼容。 |

Python `_validate_plan` 属于深层诊断；默认最小校验不重复该遍历。C++ Plan 导入仍执行原有结构与节点限制，原生 producer 的预算已单独调用。当前在线 C++ 编译没有安全硬中断能力：`Future.cancel()` 对已开始的任务返回 False；请求取消后任务可能继续并暖缓存。若需硬期限与资源强隔离，未来应采用可终止的编译进程边界，不能仅增加一个 Python 超时返回值。

## 常规明文边界与原生回归

混淆服务使用两条固定独立探针。可信驱动检查实际提交的 envelope 不含探针；开启原生 request logging 后，扫描混淆 API/EngineCore 日志、正常输出载体和错误响应。非法原文请求必须被 middleware 拒绝，错误消息不能回显该原文。

阳性校准分两层：受控文本注入验证扫描器会命中；独立原生服务的真实 `echo=True` 响应验证一个确实含原文的观测面会命中。原生该版本的 request 日志可能只记录 Token ID，因此不能把“原生日志必含 prompt”作为校准前提。输入 probe 原文及 reference oracle 仅在可信测试目录使用，不加入混淆服务配置。

这些结果验证所列常规观测面不呈现原 prompt，不是内存取证或面对原词表持有者的保密证明。服务仍保持原 Token ID，模型与词表未加扰，本轮没有改变已经限定的隐私目标。

普通原生路径额外运行 12 个请求：无约束、F01、F05、F07 四类，各 3 个实例，包含流式/非流式。另有一个原生 echo 阳性校准，不与 12 个回归请求混计。原生输入经过实际原 tokenizer，输出由原生模型与 sampler 产生；约束案例在真实输出 ID 历史上进行全 mask 回放。

## 复现与结果文件

沿用 [T04-A 环境命令](task04a_context_length.md)，并把 `$T04A_ROOT/scripts` 加入 `PYTHONPATH`。输入为 T03 完整资产及 T04-A 的 `artifacts/t04a/e2e-run2/inputs.json`。不重新安装或编译第三方包，不修改历史制品。

```sh
cd /Users/chuwenjie/Documents/ChatGPT/StructuredOutput/prototype
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/scripts:$PWD/artifacts/t03/vendor/vllm:$PWD/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
export MIXED_TOKENIZER_SOURCE_DIR="$PWD/artifacts/handoff-source"
unset PYTHONOPTIMIZE
.venv-t03/bin/python -m unittest test_task04_lifecycle -v
.venv-t03/bin/python scripts/run_task04d_lifecycle.py \
  --output artifacts/t04d/reproduction-01
```

E2E 输出目录必须不存在。脚本会关闭自己启动的服务，并只终止它自己服务树内明确识别的 EngineCore 子进程。运行期间不要同时进行性能测量。必须核对最终 `summary.json.status=PASS`，而不是凭脚本文件存在或部分请求完成判定。

归档结果入口为 [审阅清单](results/task04d/review-manifest.json)、[单元结果](results/task04d/unit-summary.json)、[真实服务结果](results/task04d/e2e-summary.json)。全部源码及证据 SHA 在审阅清单中。最终计数和耗时以这些文件为准，短单次样本不作为吞吐结论。

run1 的末尾阳性校准假定原生日志含 prompt，实际未打印 prompt，故整体记 FAIL。run2 改用 echo，但沿用 helper 的 return_token_ids=True；固定原生 completion/serving.py 在该组合下明确清空 prompt_text，故该轮也整体记 FAIL。run3 在启动时被静态检查发现缺失导入后，由本任务中断并清理，未采纳。随后用独立原生服务最小实测 echo=True、return_token_ids=False，两条探针都出现在真实 text 中，才执行完整 run4。最终仅 run4 算通过，先前记录保留，不拼接部分结果。Observer 预算搜索初稿在指数增长跨过默认上限时提前断言，修正为先测试上限后继续二分；不涉及产品代码变动。

## 本轮未覆盖及后续优先级

| 类别 | 项目 | 后续建议 |
| --- | --- | --- |
| 原生支持但 Demo 未适配/验证 | 服务端 chat/tool 解析、thinking 分段、文本 stop、logprobs 文本、多模态。 | Agent 场景优先处理 chat/tool、thinking 的 ID 控制边界与文本 stop；不因本轮取消测试开放这些功能。 |
| 当前方案工程边界 | 在线编译硬中断、强内存隔离、独立候选区间配额。 | 先保留进程重启恢复和现有最小校验；有硬 SLA 时再设计编译进程隔离及配额。 |
| 当前后端/语义边界 | F13/F14/F15、非 FSM、其他编译后端。 | 门禁继续生效；分别做语义与工程扩展，不能由缓存/生命周期结果推导支持。 |
| 本机无法验证 | 27B 正式权重、910B3、设备事件和四卡通信、MTP、真实异步推理吞吐。 | 保留目标设备和后续 MTP 阶段；本项不新增 CPU 异步平台适配。 |
