# T04-E 同 compiler 多 schema 排队诊断

结论：当前 `MixedGrammarCompiler.compile_handle` 的同一实例仍串行处理不同 schema。将原生线程数设为 8 不会变成 8 个 schema 并行；完整句柄热命中也位于同一把锁之后，会等待已经持锁的冷编译。该等待没有造成句柄、编译上下文或 token cache 串扰。

本项没有修改生产模块、vLLM 或 XGrammar。新增脚本 `scripts/benchmark_task04_queue.py` 在测试中代理已有的 `runtime._lock`，每次获取及释放均委托给同一个原始 `threading.Lock`，不替换锁语义。用线程本地记录测量调用总时延、实际等待原锁的时间、锁内正文时间；先完成所有计时调用，再验证完整的原生 adaptive token cache 字段，避免 oracle 与编译争用 CPU。

## 实际执行

- P4/P6 × 原生编译线程 1/8，每配置 5 轮，共 20 轮。规则缓存关闭、默认最小校验、无逐 token 诊断。
- 每轮创建新的 compiler 和 registry，4 个不同冷句柄同时通过 barrier 进入真实 `compile_handle`：small A/B、coding_agent A/B。源码、原生编译器、制品读取、反序列化及缓存重建均真实执行。
- 4 个结果对象互不相同，并逐个匹配正确 handle/profile；与相应原生 CompiledGrammar 的所有 adaptive token cache 字段相等。其后 4 次热调用返回同一对象，原生规则缓存统计不变。
- 再让第五个大图 `large_report A` 的冷调用先持有原锁，通过 event 确保热请求已经尝试获取该锁，再继续真正冷编译。原始时间戳证明 `cold acquired ≤ hot attempt ≤ cold body start ≤ cold body end ≤ hot acquired`。人工 handoff 时间单列，没有把它混入“正常生产工作”。
- 总计 **100 次冷编译、100 次热对象身份检查、100 次原生 adaptive token cache 全字段比较**，全部通过。所有临界区均无重叠。这里不是新增完整 248320 位 Matcher mask 比较，不能与功能测试的 mask 次数相加。

## 带探针的原始测量摘要

以下单位为 ms；冷请求每配置 20 个样本，热请求等待冷编译每配置 5 个样本。`冷锁内`包括真实读取、导入、编译和上下文写入，并非仅 C++ 内核耗时。冷请求总时延和等待量是均值，热请求及 handoff 是中位数。

| profile / 线程 | 冷请求总时延 | 冷锁等待 | 冷锁内正文 | 无争用热调用 | 热请求等待冷编译 | 人工 handoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P4 / 1 | 176.325 | 106.753 | 69.551 | 0.006792 | 123.814 | 0.057583 |
| P4 / 8 | 169.032 | 102.205 | 66.802 | 0.005604 | 116.270 | 0.045500 |
| P6 / 1 | 176.744 | 107.296 | 69.424 | 0.005542 | 128.259 | 0.059667 |
| P6 / 8 | 174.438 | 105.146 | 69.270 | 0.005646 | 150.123 | 0.045250 |

空临界区校准采用 5 批 × 2000 次：原锁批均单次中位数 0.00006835 ms，代理锁及记录为 0.00095083 ms，差值 **0.00088248 ms（约 0.882 µs）**。它只描述无争用的计时探针开销，不覆盖 GIL/线程切换/event 的成本。禁止将本表当作无探针在线性能、HTTP TTFT 或 910B 性能，也不根据 5 轮宣称可靠 p95/p99。正式热命中时延应使用 pipeline 的无此锁探针测量。

规则缓存关闭时，原生统计中 enabled=False，lookups/hits/misses/inserts/entries 等计数均为 0；这不表示没有发生编译。不同冷 handle 的返回新上下文和缓存全字段检查独立证明实际构建结果，不能将原生规则缓存统计混同完整句柄 LRU。

## 复现与证据

待其他服务和重型测试退出后，在仓库根目录执行；必须指定不存在的新结果文件。本轮原始结果为 `artifacts/t04e/queue-run1/summary.json`，归档为 [queue-summary.json](queue-summary.json) 和 [queue-console.log](queue-console.log)。源码、输入配置与实际加载动态库摘要均记录在 JSON 中。

```sh
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/scripts:$PWD/artifacts/t03/vendor/vllm:$PWD/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
export MIXED_TOKENIZER_SOURCE_DIR="$PWD/artifacts/handoff-source"
unset PYTHONOPTIMIZE
.venv-t03/bin/python scripts/benchmark_task04_queue.py \
  --inputs artifacts/t04e/inputs/inputs.json \
  --output artifacts/t04e/queue-reproduction/summary.json --trials 5
```

预期结果：20 行配置/轮次 PASS，最终 `status=PASS`；`critical_sections_overlap=false`、`hot_identity_preserved=true`、`hot_native_stats_unchanged=true`。实际结果符合。没有 HTTP 模型请求、没有异步 CPU 平台、没有真实设备 IPC/MTP/分布式测试；是否值得把热句柄查找移出冷编译锁，应在后续单独设计和证明，不属于本次修改。
