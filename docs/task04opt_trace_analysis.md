# T04 性能优化：真实 HTTP 逐请求时序诊断

结论：纯热文法的主要新增延迟位于输入处理、renderer 排队和 API 协程恢复路径，不能继续统称为 Grammar 编译开销。冷文法混入时，原编译器锁确实使已命中缓存的请求等待冷构建；将热查找与冷构建锁分开后，这项等待基本消失。

这些是**开启测试探针后的归因数据**。最终性能收益须以另行执行的无探针 N/B/O/O/B/N 对照为准。本报告不把先后启动服务之间的全部差值解释为优化因果。

## 1. 范围与计数

基线 commit：`ee648c7ced3be2679b978ab4312fda2c31d4b505`。固定 checkout 为 `../worktrees/scheme3-perf-baseline`；运行器优先导入该 checkout 的 src 和 scripts，并检查真正导入的 mixed_tokenizer 文件路径。原始数据记录每次运行的源码 SHA，运行结束再次检查源码未变化。当前源码中包含事后新增的交错干预接口，旧矩阵以旧 SHA 为准。

完成 14 个串行服务、541 个真实 HTTP 请求，其中 436 个为测量请求，其余为预热。所有请求验证了完整原始 prompt Token ID 和输出 Token ID，全部通过。测试探针另有 5 项小单元测试通过。没有新增 CPU 异步平台适配，也没有修改生产代码或 vendor 来安装探针。

统一条件：随机权重小模型；CPU 同步模型执行；vLLM 0.32.0 的实际多进程 executor；max_model_len=8192、max_num_batched_tokens=512、max_num_seqs=4；prefix cache 关闭；混淆编译 max_threads=8、混淆规则缓存关闭、完整句柄缓存热命中；原生后端保持既有 XGrammar 缓存配置；输出一个 token。冷混跑每批 1 个首次出现的 schema 和 3 个已热 schema，冷请求输出至合法结束。不同输出预算不作纯缓存对照。

`prepared` 在计时前构造请求体，并用 Barrier 同时开始 HTTP；`inline` 保留各客户端线程先 prepare/serialize 再发 HTTP 的路径。两者到达同步方式不同，不能把两种模式的所有差值命名为客户端 GIL 开销。

## 2. 互斥 TTFT 区间

下表为 prepared、3500 输入 Token、并发 4，每种服务 4 批、16 个请求的均值，单位 ms。N=原生，B=优化前混淆，O=优化后混淆。每请求 15 个区间严格相加等于实际 HTTP TTFT。

| 区间 | N | B | O | B−N | O−B |
|---|---:|---:|---:|---:|---:|
| 客户端发出→API收到 | 1.259 | 1.581 | 1.207 | +0.322 | -0.374 |
| API收到→renderer提交 | 0.664 | 10.935 | 7.916 | +10.271 | -3.019 |
| renderer线程池排队 | 3.208 | 5.329 | 2.348 | +2.122 | -2.982 |
| renderer执行 | 2.132 | 6.624 | 3.124 | +4.492 | -3.500 |
| worker结束→await恢复 | 0.049 | 3.187 | 1.816 | +3.138 | -1.372 |
| await恢复→InputProcessor开始 | 0.353 | 8.516 | 4.192 | +8.163 | -4.324 |
| InputProcessor执行 | 0.189 | 0.131 | 0.103 | -0.058 | -0.028 |
| InputProcessor结束→EngineCore收到 | 0.287 | 0.395 | 0.313 | +0.108 | -0.082 |
| EngineCore请求预处理 | 0.031 | 0.043 | 0.030 | +0.012 | -0.013 |
| 预处理结束→首次非空调度 | 22.898 | 28.412 | 23.603 | +5.514 | -4.808 |
| 首次调度→首token引擎输出 | 20.015 | 24.085 | 20.367 | +4.070 | -3.718 |
| 引擎输出→API输出处理开始 | 0.274 | 0.429 | 0.299 | +0.155 | -0.131 |
| API输出处理 | 0.415 | 0.323 | 0.278 | -0.092 | -0.044 |
| 输出处理结束→ASGI发送 | 0.164 | 0.351 | 0.268 | +0.187 | -0.083 |
| ASGI发送→客户端收到 | 0.284 | 0.235 | 0.277 | -0.049 | +0.041 |
| **合计** | **52.222** | **90.576** | **66.141** | **+38.354** | **-24.435** |

同模式 inline 的 B→O 为 112.749→88.137 ms。prepared 的 B→O 为 90.576→66.141 ms。两种模式都改善约 24 ms，但不能因此把每个子区间下降都归因于同一个函数。

热 `compile_handle` 的 prepared B/O 均值分别为 0.0205/0.0216 ms。Grammar worker 为 0.0649/0.0554 ms；N 为 0.1796 ms。B 的空调度次数为每请求 0.125，N 为 0.250。此组没有“混淆编译更慢导致更多空调度”的证据。

## 3. 输入端如何影响其他请求

prepared B 的 renderer 本身执行 6.624 ms，O 为 3.124 ms。然而它还影响其他请求的恢复与入队时机：

| 每请求等待区间 | B 等待 | B 与其他请求 renderer 工作重叠 | O 等待 | O 重叠 |
|---|---:|---:|---:|---:|
| worker 结束→await 恢复 | 3.187 | 3.098 | 1.816 | 1.782 |
| await 恢复→InputProcessor 开始 | 8.516 | 7.024 | 4.192 | 3.038 |

这证明等待期间其他请求的 renderer 正在运行，支持输入计算向事件循环恢复和后续入队传播的解释。结合混淆分词中的 Python 循环，可将 GIL 竞争列为机制之一；本探针没有直接测量 GIL 持有者，不把所有等待都算成 GIL。OS 调度、HTTP 解析、协程调度也可能参与。

每批 4 请求按 `(pid,tid,start_ns,label)` 去重：N/B/O 均为 **28 次非空 model step、14000 个 scheduled token、27×512+176 的分块、25 次单请求 step 加 3 次双请求 step**。模型计算量及本组观测到的组批形状没有改变。B/O 模型执行总 wall 为 65.108/55.674 ms，主执行线程 CPU 为 62.741/55.260 ms；该 CPU 不包含全部 OMP 线程。相同工作量的运行速度也有变化，不能把这部分全部归因于输入优化。

API 收到同批请求的时间跨度 N/B/O 为 0.491/0.323/0.134 ms，而 EngineCore 收到它们的跨度为 6.355/1.785/1.250 ms。混淆路径的 API 恢复延后，会使多个请求更集中地进入引擎；原生路径能更早交付已完成分词的请求。不能仅凭“EngineCore 收到请求后等待更长”推断 Scheduler 本身增加了计算。

## 3A. API 收到请求到 renderer 提交的进一步拆解

这里只分析既有 prepared、L3500/c4 的 48 条请求，不新增探针或服务。N/B/O 各 16 条。所有时间均为 wall，单位 ms；`Request.body` 与 `Request.json` 是包含子调用的时间，不是 CPU 时间。

| 指标 | N | B | O |
|---|---:|---:|---:|
| HTTP 请求体字节数 | 7182 | 164971 | 164971 |
| API 收到→renderer 提交 | 0.664 | 10.935 | 7.916 |
| Request.body 调用次数 | 2 | 4 | 4 |
| Request.body inclusive wall | 0.094 | 4.456 | 4.151 |
| Request.json 调用次数 | 1 | 2 | 2 |
| Request.json inclusive wall | 0.012 | 0.553 | 0.472 |
| JSON 方法扣除其嵌套 body 调用后的 wall | 0.012 | 0.552 | 0.471 |
| 与同批其他请求 renderer 工作重叠的 union | 0.013 | 4.480 | 2.249 |
| body、json 与其他 renderer 时间段的 union 覆盖 | 0.119 | 9.488 | 6.871 |
| 未被上述 union 覆盖的区间 | 0.545 | 1.447 | 1.045 |

混淆输入在该测试中的请求体是原生的约 **22.97 倍**。这是当前 envelope 表达造成的开销：每个预分词片段包含 `kind`、`bytes_b64` 等字段，片段字节使用 Base64，整个 envelope 再作为字符串放入外层请求 JSON。它不是字节置换本身必然需要的膨胀比例。B/O 字节数完全相同，所以本轮收益不是通过减少传输量获得的。

混淆路径的 guard 读取/解析请求体后，原生框架继续取得请求体并解析外层 JSON，因此观测到两次 JSON 方法调用。四次 `Request.body` 并不代表四次网络传输：按调用顺序，B 的 wall 为 3.027401、0.000464、1.427472、0.000560 ms；O 为 3.066862、0.000375、1.083071、0.000406 ms。第 2/4 次是 JSON 方法中的嵌套 body 调用，返回已有请求体；其余调用包含实际请求体收集或中间件重放。`Request.body` wall 同时可能包含读取等待、事件循环调度和中间件通道等待，不能全算网络耗时，也不能全算 CPU 复制。

JSON 方法扣除嵌套 body 后仍只是方法剩余 wall，包含解码、Python/框架操作及可能的调度延后，不能直接改名为 JSON 解码 CPU。该项 B/O 仅下降约 0.081 ms，不能解释 API 前段约 3.019 ms 的改善。相较之下，该区间与其他请求 renderer 的重叠由 4.480 降至 2.249 ms，减少约 **2.231 ms**，与输入计算缩短后共享事件循环更早推进的解释一致。

本样本中 body/json 时间段与其他 renderer 重叠为 0，因此 union 覆盖可以明确计算；这不是一般情况下可以直接相加的保证。没有覆盖到的 1.447/1.045 ms 仍保留为区间残余，不能强行分给 GIL、JSON、HTTP 或编译。该分析补充了主要阻塞位置，不宣称已经获得所有函数的排他 CPU 分摊。

复现：`python scripts/t04opt_trace_api.py artifacts/t04opt/diagnostic-v1/baseline-prepared`，以及同样分析 `optimized-prepared`。结果为相应目录下的 `trace-api.json`，包含每请求调用顺序、嵌套区间、union、交集和明确的未覆盖部分；新分析脚本不修改 runner、trace 或服务进程。

## 4. 1 ms 空调度让出 CPU 的交错干预

源码边界：`vllm/v1/engine/core.py` 的 `EngineCoreProc._process_engine_step` 在本轮没有执行模型、但仍有请求时执行 `time.sleep(0.001)`。该分支原生就存在。诊断将连续空 step 聚合计数，并同时记录同步 wall 和线程 CPU，避免为每个空循环单独序列化日志。

单服务、L64/c1、固定 seed=20261113，四种干预各 20 次随机交错。测试 hook 仅在 Grammar worker 入口增加指定 sleep 或 busy 时间，不改变真实编译。80 次请求全部命中完整句柄缓存，低层 `compile_optimized_byte_grammar` 调用为 **0**。

| 注入设置 | 实际注入 wall | 注入线程 CPU | 每请求空 step | TTFT 均值 | TTFT 中位数 |
|---|---:|---:|---:|---:|---:|
| 0 μs sleep | 0.000 | 0.000 | 0.55 | 6.861 | 6.609 |
| 100 μs sleep | 0.177 | 0.017 | 1.00 | 8.937 | 7.502 |
| 1000 μs sleep | 1.264 | 0.014 | 1.00 | 7.833 | 7.565 |
| 1000 μs busy | 1.001 | 1.001 | 0.30 | 7.539 | 7.228 |

100 μs sleep 实际约 0.177 ms，却把进入空 step 的比例由 55% 提高至 100%，中位 TTFT 增加约 0.893 ms。存在调度轮询阈值效应，不能假设额外开销总是线性叠加。1000 μs busy 与 sleep 的 CPU/调度行为不同，必须分开解释。均值保留了 20–24 ms 的离群请求，没有删除异常值或按结果挑选样本。该干预说明机制可能发生，不能用来反证热 L3500/c4 的主要损失来自编译；那组实际编译并不更慢。

## 5. 冷 schema 与热请求混跑

每种服务三批，每批一个冷 schema、三个热 schema。下表为混淆 B/O，均为 prepared、L3500/c4。单位 ms。

| 指标 | B | O |
|---|---:|---:|
| 冷请求 TTFT（3 请求） | 175.867 | 139.249 |
| 同批热请求 TTFT（9 请求） | 148.077 | 90.430 |
| 热请求 compile_handle wall | 22.968 | 0.025 |
| 热请求 compile_handle 线程 CPU | 0.024 | 0.024 |
| 热请求编译器 LRU 锁等待 | 22.950 | 0.003 |
| 冷请求 InputProcessor wall | 56.341 | 40.668 |
| 冷请求编译 worker wall | 69.373 | 56.583 |
| 冷请求低层原生混淆编译 wall | 17.091 | 19.181 |

这里可以明确识别跨请求阻塞：B 的热句柄查找只消耗约 0.024 ms CPU，却等待编译器锁约 22.950 ms。拆分热查找锁和冷构建锁后，热请求不再排在冷构建后面。冷请求 API 与 EngineCore 是不同进程，各自首次读入一次制品，因此 snapshot 两次不是同一进程的重复调用。两次 snapshot 的 wall 合计 B/O 为 108.259/77.765 ms，不能将该合计与包含它们的 InputProcessor/worker 再相加。

优化后仍有冷请求在 API 事件循环同步验证制品的区间，不能声称冷/热请求已完全隔离。本组 cold request 的编译产物不同于固定 0{1001} 热文法，且输出至合法结束；不要把两组 TTFT 差值全称为冷导入开销。

## 6. 复现与证据

```sh
.venv-t03/bin/python scripts/t04opt_trace_tests.py -v
.venv-t03/bin/python scripts/benchmark_task04opt_matrix.py \
  --baseline /Users/chuwenjie/Documents/ChatGPT/StructuredOutput/worktrees/scheme3-perf-baseline \
  --output artifacts/t04opt/diagnostic-reproduction --group all --repeat 4
.venv-t03/bin/python scripts/benchmark_task04opt_trace.py \
  --runtime-root /Users/chuwenjie/Documents/ChatGPT/StructuredOutput/worktrees/scheme3-perf-baseline \
  --output artifacts/t04opt/interleaved-delay-reproduction --domains P4 \
  --trace on --prepare-mode prepared --lengths 64 --concurrencies 1 \
  --repeat 80 --interleaved-delays
.venv-t03/bin/python scripts/t04opt_trace_summary.py artifacts/t04opt/interleaved-delay-reproduction
```

原始证据：`artifacts/t04opt/diagnostic-v1/`，`artifacts/t04opt/interleaved-delay-v1/`。每个服务的 `events-*.jsonl` 记录本机共享的 monotonic_ns、请求 ID、pid/tid；同步调用另记录 thread_time_ns。没有记录 prompt/schema 明文或 token 字节。`summary.json` 是客户端/配置/SHA证据，`trace-summary.json` 是互斥区间及重叠辅助指标，`trace-cohorts.json` 是去重的批次统计。机器可读检查清单与可选绘图请求 ID 位于 `artifacts/t04opt/trace-review-checklist.json`。

辅助 span 是包含子调用的 wall/CPU，不能跨层相加，也不能按请求重复累加共享 batch。跨首 token 边界的 wall 可裁剪；CPU 无法按比例拆分，单列为未分配。`grammar_init_to_worker_ms` 包含提交开销，不是纯线程池排队；`grammar_wrapper_end_to_first_schedule_ms` 只是两个可观测边界间距，不等于 Future 发布完成到调度的等待。聚合空循环的状态仅为该聚合首次捕获的状态，不宣称逐轮状态均已核验。
