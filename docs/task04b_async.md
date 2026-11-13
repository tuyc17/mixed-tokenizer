# T04-B 异步调度时序模拟与一致性论证

在已支持的非 MTP、固定 profile、正文从第一个生成 Token 起受约束、每请求独立 Matcher 条件下，本轮没有发现混淆逻辑与原生异步调度之间的新冲突。P4/P6 两组共 22 项主机侧模拟通过，执行 56 次原生与混淆的完整 248320 位位图比较；真实原生 EngineCore 队列逻辑保持“接收前轮 Token → 更新 Matcher → 生成后轮位图 → 后轮采样”的依赖。本结论是源码论证及主机时序模拟结论，不是 CPU 或加速卡异步推理实测结论。

本项仅新增测试、证据脚本和本文档，没有修改 mixed_tokenizer 运行模块、vLLM 或 XGrammar，也没有开启 CPU 平台的异步推理。代码基线是 T04-A 提交 `fa6a09498fd4bf6294622d7bd39d95556bd9744d`。正式设备事件、通信和吞吐仍需设备环境验证。

## 实际运行了哪些代码

测试入口为 `tests/test_task04_async_timing.py`，证据脚本为 `scripts/run_task04b_async.py`。运行使用固定 vLLM 0.32.0 源码、T03 既有补丁、完整目标词表和原有 P4/P6 的 F01、F05、F07 Grammar 制品。

| 组件 | 本轮执行方式 | 不能据此声称的内容 |
| --- | --- | --- |
| AsyncScheduler | 直接创建真实类；实际调用 schedule、update_from_output、finish_requests、get_grammar_bitmask，使用原生 KV 元数据管理。配置仍是 async_scheduling=False；测试明确断言这一点。 | 没有通过 CPU 服务启动一个异步模型执行器。直接测试主机算法不等于平台能力开放。 |
| EngineCore | 通过未加载模型的测试对象，执行原生 step_with_batch_queue 和 _process_aborts_queue。仅替换统计、日志上下文，以及模型执行器。 | 没有真实 forward、模型采样、设备 event 或跨进程模型 worker。 |
| StructuredOutputManager / Request | 实际 grammar_init、Future 读取、文法失败检查、fill mask 和 accept_tokens。大部分用例由测试控制编译任务完成先后，完成时执行真实编译函数。 | 控制完成顺序不是编译性能或线程调度概率测量。 |
| XGrammar 与混淆编译器 | 完整 TokenizerInfo、原生和混淆 CompiledGrammar、原生 XgrammarGrammar/Matcher；不使用伪造位图。AS07 另执行真实 ThreadPoolExecutor 工作线程失败及恢复。 | AS07 故障是无效句柄导致导入失败，不是 C++ 工作线程崩溃或进程被杀。 |
| MessageQueue.enqueue | 对 manager 返回的原始可复用 NumPy 视图执行原生序列化及本地缓冲写入；测试仅提供缓冲分配和通知接口。写入之后再推进 Matcher 并复用原位图。 | 没有真实 socket、共享内存跨进程可见性或远端 ZMQ 完成回调测试。 |

测试没有构造 CUDA 对象，也没有修改 CPU 平台的能力判断。真实服务功能和生命周期结果由 T04-C/T04-D 另行报告。

## 原生调用链与关键判断

以下路径均相对于 `artifacts/t03/vendor/vllm/`，行号对应本轮固定源码；文件摘要记录在证据中。

| 位置 | 对正确性的作用 |
| --- | --- |
| `vllm/v1/structured_output/__init__.py:126` grammar_init | 将编译任务提交到 executor，或在同步模式包装编译结果/异常。请求持有自己的编译 Future。 |
| `vllm/v1/structured_output/request.py:43` _check_grammar_completion | Future 未完成时返回未就绪；完成后保存 Grammar 或 Exception。**is_grammar_ready=True 只表示 Future 已完成，也可能是失败，不能单独用它判定请求可采样。** |
| `vllm/v1/core/sched/scheduler.py:3191` 等待文法分支 | Grammar 为 None 时继续等待；Exception 进入 grammar_compile_error_reqs。update_from_output 的失败处理将其结束为 FINISHED_ERROR，无约束回退不会发生。 |
| `vllm/v1/core/sched/async_scheduler.py:25` _update_after_schedule | 对已有未回收 Token 的约束请求设置 pending_structured_output_tokens；输出 placeholder 只用于调度，不作为正文 Token 送入 Matcher。 |
| `vllm/v1/engine/core.py:698` step_with_batch_queue | 可提前下发下一轮 forward；如果文法仍等待前轮结果，则暂不执行 sample_tokens。先回收前轮结果并处理取消，然后更新 scheduler，再生成后轮位图和采样。 |
| `vllm/v1/core/sched/scheduler.py:2026` update_from_output | 忽略已取消/不再存在请求的迟到结果；对仍有效的生成结果更新请求，再调用 StructuredOutputManager.accept_tokens。 |
| `vllm/v1/structured_output/__init__.py:462` accept_tokens | 本轮配置无 reasoning parser，正文 Token 从起点进入该请求的 Matcher；多个请求不共用 Matcher 状态。 |
| `vllm/v1/core/sched/scheduler.py:1995` get_grammar_bitmask | 按当前 scheduler_output 的请求顺序收集仍有效的约束请求，生成匹配的请求 ID 列表和位图行。取消后空集合返回 None。 |
| `vllm/v1/structured_output/__init__.py:330` grammar_bitmask | 使用每请求 Matcher 生成位图，返回共享张量的 NumPy 视图；底层存储以后可以被下一轮覆盖。 |
| `vllm/v1/executor/multiproc_executor.py:354,382` sample_tokens / collective_rpc | 将本轮 GrammarOutput 传到消息队列，发送动作进入 enqueue，而不是把可变视图留给未来任意时刻处理。 |
| `vllm/distributed/device_communicators/shm_broadcast.py:893` enqueue | 本轮 1/4 行位图小于 1 MiB 阈值，NumPy 数据随 pickle 主体同步固化为 bytes，随后写入本地缓冲。本轮注入缓冲验证这一确定性过程。 |

真实 EngineCore 用例记录的顺序如下。数字是请求已接受的输出 Token 数，不是调度轮次。

```text
forward
mask:0 → sample:0
下一轮 forward
处理 abort 队列
accept 前轮输出
mask:1 → sample:1
```

取消用例在第二次调用前将请求放入真实 abort 队列。随后虽然前轮模型 Future 返回一个 Token，scheduler 不再将它追加到请求或 Matcher；本轮约束请求列表为空。测试执行器仍可收到一次空 GrammarOutput 的采样调用，这不代表被取消请求复活：它是原生已下发批次的后续调用，本测试检查请求没有输出、没有 Matcher 推进、没有再次进入请求集合。

## S2 条件化一致性论证

令 h 为请求已实际提交的正文 Token ID 历史。T03 已建立原生及混淆编译产物在相同 h 下的位图和接受状态等价；T04-A 保持 ID、TokenizerInfo 和文法绑定不变。缓存命中与线程完成先后仅影响 Grammar 何时可用，不改变内容。

1. 编译尚未完成或失败时，原生等待/失败分支禁止该请求进入合法采样状态。失败 Future 的“完成”与 Grammar 成功就绪必须区分。
2. 初始 h 为空，两侧 Matcher 初态对应，完整下一 Token 位图相同。
3. 原生 EngineCore 允许提前执行 forward，但 pending_structured_output_tokens 要求等待前轮结果才能生成后轮采样位图。对未取消请求，将实际提交的 Token t 接受后，两侧 Matcher 状态均对应 h+t。
4. 后轮在 h+t 上生成相同位图。若请求被取消，迟到结果不进入 h，也不进入其他请求的 Matcher；结束状态遵循原生 EOS/长度处理。
5. 每请求 Matcher 独立。批行重排时按实际请求 ID 顺序生成位图；编译缓存可共享不可变 CompiledGrammar，但不能共享可变 Matcher。
6. sampler 消费的本批次位图必须已在发送边界成为稳定载荷。当前 1/4 请求规模的 NumPy 数据同步写入 pickle bytes，后续复用 manager 位图缓冲不会改变此前载荷。

因此，满足上述依赖和原生执行器合同的异步交错不改变混淆文法的正确性。混淆模块不需要新增异步专用状态机。本论证不声称已穷举任意线程/设备交错，也不以模拟结果替代原生执行器设备侧同步正确性。

上下文缓存淘汰后，活跃 Matcher 仍持有原 CompiledGrammar；重编译返回新上下文不会改写旧对象。取消时已开始的编译任务可以继续执行并暖缓存，只要其迟到结果不重新激活已取消请求；“后台编译仍运行”与“请求取消失败”应分开判断。

## S3 用例与实际结果

记录运行 `artifacts/t04b/final-run3`：22/22 通过，0 错误、0 失败、0 跳过；耗时 7.696 秒。每个 profile 执行 11 项：AS01–08 各一个，AS05 另增加真实 EngineCore abort 队列用例，AS09 分别验证 1/4 请求。实际完成 56 次原生/混淆完整位图逐元素比较；传输载荷核对和故障校准另记，不把 hash 相等当成位图比较。

| 编号 | 具体输入与交错 | 预期及实际结果 |
| --- | --- | --- |
| AS01 | F05 请求的 Future 未完成→成功；另一请求 Future 以 ValueError 完成。 | 未完成请求不调度；成功后产生首位图；失败无正文输出并转 FINISHED_ERROR。PASS。 |
| AS02 | 先提交 F05，再提交 F01；先完成 F01。随后再提交同 F05 热句柄。 | 后提交但已完成的请求先可调度；热命中共享 ctx，对象级 Matcher 仍独立。PASS。 |
| AS03 | F05 接受前缀 a；第二轮 forward 提前下发，模型输出 Future 由测试注入。 | 实际 EngineCore 严格按上面的顺序接受前轮再生成下一 mask。P4/P6 均 PASS。 |
| AS04 | F05 `(ab|ac)*d` 和 F01 的请求均先接受 a；下一批请求顺序反转。 | 原生/混淆行按 b、a 请求次序对应；两种文法的下一行不同，逐行完整比较一致。PASS。 |
| AS05 | 编译等待时取消后完成 Future；生成时取消后回收迟到 Token；另测 length=1、F01 完成后 EOS；再测真实 EngineCore abort 队列。 | 取消不复活、不推进 Matcher；长度/EOS分别得到原生结束状态。PASS。 |
| AS06 | 活跃 F05 已接受 a；测试中将上下文 LRU 阈值降至1，再编译 F01淘汰F05，然后重新编译F05。 | 新旧 ctx 是不同对象，旧 Matcher 在原 h 上继续产生正确完整 mask。PASS。生产上限仍为8，未修改。 |
| AS07 | 真实单线程 ThreadPoolExecutor 中提交不存在的句柄，随后提交旧 F01 和本实例尚未编译的 F07。 | 失败 Future 抛出导入异常；旧 ctx 可用，新 F07 确实冷编译并通过完整初态 mask 对照。PASS。不是进程崩溃或 C++ 异常恢复测量。 |
| AS08 | 正常初态/接受后位图作健康对照，再注入旧位图、交换请求行、未执行 accept 的旧状态；另将未完成请求强制改成 WAITING。 | 前三种被测试侧完整位图 oracle 检出；提前 READY 被真实 manager 在无 Grammar 时拒绝执行。P4/P6 共8次故障校准通过；不声称运行服务有额外的逐步差分检测器。 |
| AS09 | 直接将 manager 返回视图送入原生 enqueue，再接受 a、生成下一 mask 覆盖原存储，最后解码已写入载荷。 | 原/后视图确实共享内存，但已发送内容仍是前一状态。1行载荷31,335字节，4行载荷124,484字节；两profile均一致。PASS。 |

事件记录包含测试身份、递增事件号、请求行顺序、混淆句柄、已接受 ID 历史及长度；主机排序依据事件序列，不伪造设备时间戳。AS08 的旧 mask 与未 accept 使用同一个实际旧状态见证，代表两种违反依赖的原因，不宣称两个独立算法缺陷。

## 复现与证据

先使用已安装的 T03 环境及冻结资产。以下命令从仓库根目录运行，不启用 CPU 异步能力：

```sh
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/scripts:$PWD/artifacts/t03/vendor/vllm:$PWD/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
unset PYTHONOPTIMIZE
.venv-t03/bin/python scripts/run_task04b_async.py \
  --output artifacts/t04b/reproduction-01
```

输出目录必须不存在。脚本记录完整测试日志、实际动态库、源文件 SHA、事件轨迹及计数；出现失败或跳过即返回失败。单独调试某个测试可执行：

```sh
.venv-t03/bin/python -m unittest -v \
  test_task04_async_timing.AsyncTimingTests.test_AS03_engine_core_defers_sampling_until_previous_accept \
  test_task04_async_timing.AsyncTimingTests.test_AS09_native_queue_preserves_four_request_rows
```

归档证据：[summary.json](results/task04b/summary.json)、[unit-console.log](results/task04b/unit-console.log)。初次开发时遇到 SchedulerConfig 缺少 is_encoder_decoder 的测试夹具配置错误，补齐后执行了完整矩阵；没有对应运行产品修改。final-run1 为20项通过，final-run2在其基础上增加P4/P6各一个四请求传输验证；final-run3另核对注入模型Future中的下一Token确实属于当前mask允许集合，22项完整重跑通过，最终以run3为准。

## 未覆盖与后续边界

没有真实 CPU 异步推理、GPU/NPU event、跨进程缓冲可见性、TP/PP通信、910B四卡、MTP、reasoning parser或多模态异步验证。没有测试34行及以上位图触发大于1 MiB的独立 OOB 缓冲、ZMQ copy=False 的异步传输寿命；当前最大4并发合同不进入该路径，扩大并发时应单独审查和测量。AS07不代替 T04-D 的进程生命周期验收。

这些限制不构成当前字节映射方案的已知反例；它们规定本轮证据的适用范围。异步平台实现保持原样，不能依据本报告打开 CPU 异步配置或宣称目标设备吞吐达标。
