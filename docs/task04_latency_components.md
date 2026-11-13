# T04 时延组件分解与优化依据

结论：已测 3500-ID 重复输入的额外分词计算约为 2.7–2.9 ms，可信 prompt 准备另约 5.2 ms；冷 Grammar snapshot 的主要成本是 JSON 解析及两次 canonical 序列化。混淆 Fuse 的首步解码和稳态解码均未比原生 ByteLevel 更慢。当前数据不能把此前观察到的 TPOT 差值认定为固定的混淆开销。

本项新增两个测试侧脚本，没有修改生产代码、既有 T04 结果或 vLLM/XGrammar。所有 token ID 与输出还原 oracle 均在对应计时范围之外执行；没有加载模型或执行 HTTP。真实请求的端到端差值和归因见 [HTTP 归因报告](task04_latency_analysis.md)，本组件样本不得直接合并成某次 HTTP 的完整时延。

## 1. 计时边界与复现证据

- 组件主测：[完整原始 JSON gzip](results/task04-latency/components-summary.json.gz)、[控制台](results/task04-latency/components-console.log)、[SHA 与归档清单](results/task04-latency/components-review-manifest.json)。解压后为原始 23,538,742 B JSON；gzip1/mtime=0 为 813,001 B，解压逐字节相等。原始文件仍在 `artifacts/t04-latency/components-run1/summary.json`。
- 低扰动补测：[批量重放 JSON](results/task04-latency/input-batches-summary.json)、[控制台](results/task04-latency/input-batches-console.log)。L3500/7000 各 10 批，轮换阶段执行顺序，仅在整个阶段外计时一次，没有逐 segment 探针。
- 生产与脚本源码摘要在清单中冻结；主测每格 5 轮，不以这些小样本声称可靠 p95/p99。完整无内部探针计时与带探针的诊断分列。除另行说明，表中为中位数。
- 复用旧 [T04-E 原始 pipeline](results/task04e/pipeline-raw.json.gz) 中真实 native TI/Grammar 反序列化、Plan parse/validate/index/cache build 记录；新 JSON 同时记录实际引用路径、摘要及字段。没有重跑旧结果或将其叠加计为本次新测。

## 2. 输入编码：完整调用与低扰动组件尺度

使用实际 `CachedHfTokenizer` 与 `MixedVllmTokenizer`。native 保持原有暖态实例；不更改 Rust BPE 缓存容量。重复输入为 `" a" * N`，实际恰好 N 个 ID；两侧全部 ID 相同。下面各列都是独立完整函数调用，prepare/serialize 与 encode 不来自同一次 HTTP。

| 实际输入 ID | native encode ms | mixed encode ms | 可信 prepare ms | serialize ms | prepare＋serialize ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.046833 | 0.091333 | 0.062250 | 0.039167 | 0.101209 |
| 512 | 0.306500 | 0.733917 | 0.478917 | 0.267625 | 0.756584 |
| 3500 | 1.981500 | 4.877875 | 3.539000 | 1.744083 | 5.220458 |
| 7000 | 4.049083 | 9.903250 | 7.303333 | 3.447500 | 10.634000 |

可信 prepare 包含原 normalizer/pre-tokenizer、ByteLevel 拼写还原、字节置换和 base64；serialize 会再次验证 segment/base64 并生成 canonical JSON。服务的 `encode_envelope` 再做内层 JSON 解析、base64 解码、身份与边界校验，然后执行 Python ByteBPE。3500 输入的原文/内层 envelope/仅 prompt 字段外层 JSON 分别为 7000/136692/164719 B；7000 输入为 14000/273192/329219 B，segment 元数据和外层转义也带来线性成本。

低扰动补测对相同的 N 个真实 segment 分别执行生产 `parse_json`、全部 `decode_bytes` 和全部 `encode_segment`。结果在计时后与完整生产 encode 及原生 ID 对照。下表表达处理同样数据的计算量尺度；因为中间数据复用、对象存活与分配顺序不同，禁止把各阶段相加并称为精确闭合。

| ID/segment 数 | JSON parse ms | 全部 base64 解码 ms | 全部 ByteBPE ms | 完整 mixed encode ms | 完整 native encode ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3500 | 0.681021 | 0.736646 | 2.687604 | 4.731770 | 1.988521 |
| 7000 | 1.395750 | 1.467958 | 5.494333 | 9.726729 | 4.005645 |

### 带探针百分比与扰动必须一起读

下列百分比分母是同一组带探针完整 encode 的均值，分子为互不重叠的叶子时长均值；其他项保留参数检查、segment 遍历、结果扩展及未计入叶子的探针工作。它们是诊断样本组成，不是无探针生产耗时占比，更不是 HTTP TTFT 占比。

| 输入 | 诊断总均值 ms | JSON % | base64 % | ByteBPE % | 其他含探针 % | 无内探针均值 ms | 两组均值增幅 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| repeat_64 | 0.141525 | 11.04% | 14.19% | 40.94% | 33.84% | 0.094550 | 49.68% |
| repeat_512 | 1.106075 | 9.38% | 14.50% | 41.93% | 34.19% | 0.737875 | 49.90% |
| repeat_3500 | 7.361408 | 9.18% | 14.63% | 41.78% | 34.41% | 4.884725 | 50.70% |
| repeat_7000 | 14.806967 | 9.10% | 14.65% | 41.56% | 34.68% | 9.839383 | 50.49% |
| distinct_3500_words | 14.725609 | 4.85% | 8.12% | 68.10% | 18.93% | 12.277525 | 19.94% |

空 span 调用的增量中位数约 0.273 µs/次；主计时器空调用中位数约 0.042 µs。数千次 probe 会积累明显成本。3500 时诊断总均值为 7.361408 ms，无内部探针均值为 4.884725 ms，增加约 50.7%。两组是分开采集的，差值还含执行阶段波动，不能机械扣除成“校正后的精确生产时间”。低扰动批量重放用于补充真实函数的成本尺度。

## 3. 冷 snapshot：互斥独占分项

共享 profile 已驻留；每轮清除该测试实例的 snapshot 缓存，再调用实际 `_ArtifactRegistry.snapshot`。默认最小校验开启，debug 深遍历关闭。无内部探针中位数：small 46.328959 ms，Coding Agent 46.040375 ms，large_report 79.287042 ms。

以下每格为“同组诊断独占均值 ms / 占该组诊断总均值 %”。所有父调用已经扣除已记录子调用；残余包括未细分检查、缓存发布、对象释放及探针工作。表中各列可在同组诊断内相加，但不能替换无探针中位数。

| 分项 | small | Coding Agent | large_report |
| --- | ---: | ---: | ---: |
| 实际文件 read | 0.334500 / 0.71% | 0.342900 / 0.73% | 0.421800 / 0.46% |
| JSON parse | 14.928408 / 31.78% | 15.016892 / 32.11% | 36.524000 / 39.53% |
| checksum 前 canonical | 15.353625 / 32.69% | 14.376225 / 30.74% | 20.338442 / 22.01% |
| digest 除去 canonical 的残余 | 1.083000 / 2.31% | 1.092358 / 2.34% | 1.408742 / 1.52% |
| envelope 其他检查 | 0.081033 / 0.17% | 0.070058 / 0.15% | 0.157816 / 0.17% |
| Grammar/Plan 域检查等残余 | 0.238300 / 0.51% | 0.358400 / 0.77% | 11.260167 / 12.19% |
| snapshot Grammar/Plan 再 canonical | 13.038309 / 27.76% | 13.431809 / 28.72% | 19.669050 / 21.29% |
| 其余 snapshot/释放/探针残余 | 1.910183 / 4.07% | 2.076224 / 4.44% | 2.618775 / 2.83% |
| 诊断总均值 | 46.967358 / 100% | 46.764866 / 100% | 92.398792 / 100% |

典型 Coding Agent 中 JSON parse、checksum canonical、snapshot canonical 合计约 91.57%；真正 read 仅约 0.73%，digest 扣除 canonical 后约 2.34%。因此把整个 checksum 函数说成“SHA 太慢”不准确。digest 残余还含 hexdigest/函数开销，不是纯 SHA 内核测量。大图的必要 Grammar/Plan 域检查等残余达约 12.19%，没有依据直接删掉。

固定服务的 API 进程与 EngineCore 各有自己的 registry/snapshot；前者验证通过不代表后者已导入。每处的冷/热及等待时间需按真实 HTTP PID/request_id 定位。已有 native compile_handle 分段数据只作引用：Plan 索引与缓存重建仍是实际 native 调用，不能把单独 Python Plan JSON 诊断算成生产额外步骤。

## 4. Fast 解码：首步随 prompt 增长，但混淆未增加成本

两侧均满足 `uses_fast_detokenizer`，实际走 Rust `DecodeStream`；当前路径不逐 token 调用 Python `convert_tokens_to_string`。每个场景 5 轮，给定实际 ID 15，执行 1000 步；原生输出和混淆还原均为 1000 个 `0`。以下为规定 ID 重放，不是模型采样。

| prompt IDs | 域 | 初始化中位 ms | 首 decode_next 中位 ms | 第2–1000均值的中位 µs | 完整 update＋delta 1000步中位 ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | native | 0.003084 | 0.008167 | 0.678 | 0.831125 |
| 64 | mixed | 0.002417 | 0.005375 | 0.563 | 0.749000 |
| 512 | native | 0.004375 | 0.052834 | 0.666 | 0.873083 |
| 512 | mixed | 0.005208 | 0.030500 | 0.565 | 0.777708 |
| 3500 | native | 0.024167 | 0.339459 | 0.672 | 1.177875 |
| 3500 | mixed | 0.023375 | 0.198000 | 0.552 | 0.943167 |
| 7000 | native | 0.042208 | 0.673708 | 0.666 | 1.485125 |
| 7000 | mixed | 0.042500 | 0.381167 | 0.550 | 1.120250 |

直接 decode_next 不含嵌套 Rust 探针；完整 update＋delta 不含内部探针，包含第一步。另行保留 Fast.decode_next→Rust.step 的嵌套 span、delta 字符串、carrier_to_bytes、可信逆映射/UTF-8 还原的原始样本。父子时间不能重复相加。首步在 L3500 为 native 0.339459/mixed 0.198000 ms，L7000 为 0.673708/0.381167 ms；说明输出解码器首步处理 prompt ID 上下文有长度成本；这不是模型的 Prefill 计算。该样本混淆更快。它无法解释混淆增加几十毫秒 TTFT，稳态微秒结果也无法单独解释历史 0.3 ms/token 的差值。

## 5. 缓存消融与可实施优化顺序

混淆 ByteBPE 当前逐 segment 重新做 Python 合并，无结果缓存。测试侧用4096项LRU保存真实混淆BPE结果的tuple，并返回新list；每请求模式在计时前清空缓存，不修改生产实现。原生oracle只比较，未参与结果生成。

| 场景 | 原mixed中位 ms | 每请求新memo ms | 跨请求暖memo ms | 每请求hit/miss |
| --- | ---: | ---: | ---: | --- |
| repeat_64 | 0.091333 | 0.047209 | 0.045375 | 63/1 |
| repeat_512 | 0.733917 | 0.354958 | 0.812833 | 511/1 |
| repeat_3500 | 4.877875 | 2.401750 | 2.370292 | 3499/1 |
| repeat_7000 | 9.903250 | 4.787042 | 4.831667 | 6999/1 |
| distinct_3500_words | 12.198250 | 12.588958 | 2.458334 | 0/3500 |

3500重复segment的每请求memo约减少2.476ms完整encode，但3500不同词（实际9369ID，仅分词、不进8192服务）冷memo反而略慢，说明高命中是收益前提。512跨请求暖memo本轮还有反向波动，保留所有原始值，不宣称所有长度/缓存状态都受益。缓存需按不可变profile/词表实例隔离并设条数及字节预算；不能直接用“segment恰好在词表”替代BPE合并，因为当前ignore_merges=False。

| 顺序/适用场景 | 建议 | 一致性和工程前提 |
| --- | --- | --- |
| 1 冷schema占比高 | 优先减少整份Plan反复Python JSON解析/canonical序列化；考虑冻结序列化字符串或版本化二进制/共享布局。 | 新制品版本保持相同Grammar/Plan值、内容摘要、profile/版本绑定与必要域校验；native仍执行实际Plan校验/索引。需重新做设计/测试，不能直接省掉检查。 |
| 1 热schema、长prompt | 优先验证有界segment memo；对多数新词继续评估native/Rust BPE实现与更紧凑的保边界输入封装。 | 只缓存真实混淆BPE结果；固定映射、无dropout、实例隔离、输出ID完全一致；紧凑封装不得合并原分词边界。 |
| 2 冷热请求混跑 | 缩短热context查找受冷编译锁阻塞的范围。 | 保持单次首次编译发布、独立Matcher、活跃对象寿命、LRU与失败恢复合同；参考T04-E真实排队诊断。 |
| 2 HTTP流式 | 通过实际guard消融确认BaseHTTPMiddleware的SSE转发成本，再决定纯ASGI或整合原生验证入口。 | 不能删除能力门禁/明文拒绝；观察到的dispatch总wall含下游等待，不能当guard CPU。 |
| 3 需profile证明热点 | 补静态tokenizer属性缓存或优化特定输出路径。 | 原生缓存all_special_ids/tokens/get_vocab/len等，未缓存convert_tokens_to_string；当前fast路径绕过多数Python属性，先以调用计数确认收益。 |

不可直接给混淆tokenizer套原生 `get_cached_tokenizer`：该包装会按实际词表计算并覆盖 `max_chars_per_token`，而混淆适配器故意返回 MAX_INPUT_BYTES，以避免原生字符预裁剪破坏JSON封装。任何缓存优化必须保留T04-A的长度合同、显式L+1检查和当前tokenizer类别，确保仍走FastIncrementalDetokenizer。

## 6. 真实请求占比的归因规则

一个请求中，仅将互斥的关键路径区间分摊到同一TTFT/TPOT分母。CPU计算、锁/线程池等待、编译Future等待、模型/IPC及网络分别记录。多请求并行时不能将每请求wall求和充当进程wall，也不能把异步parent等待与child计算重复计数。

已确认的路径为：可信prepare/serialize → HTTP外层JSON与guard → renderer线程队列/tokenizer → API句柄验证 → EngineCore Grammar就绪 → 原生mask/sample → Fast输出解码 → SSE转发 → client还原。第一次profile/compiler初始化、冷schema、完整句柄热命中须分别标识。无约束输入没有Grammar步骤。不同请求的独立microbench均值不能塞入上述时间线并强求闭合。

若要计算“新增开销占比”，应以同输入、同schema/缓存状态、同输出预算和配对顺序的native/mixed请求为基线。真实输出TPOT还受批次、调度和模型噪声影响；可以出现负差值，应保留未归因残余，不能强迫所有分量为正或合计100%。

## 7. 复现

在prototype仓库根目录、其他服务退出后执行；不复用已有输出文件。下面两脚本只读取冻结制品，输出新测试结果。

```sh
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/scripts:$PWD/artifacts/t03/vendor/vllm:$PWD/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
export MIXED_TOKENIZER_SOURCE_DIR="$PWD/artifacts/handoff-source"
unset PYTHONOPTIMIZE
.venv-t03/bin/python scripts/benchmark_task04_latency_components.py \
  --output artifacts/t04-latency/components-reproduction/summary.json --trials 5
.venv-t03/bin/python scripts/benchmark_task04_input_batches.py \
  --output artifacts/t04-latency/input-batches-reproduction/summary.json
```

预期与实际均为PASS：主测5个输入场景、8个domain/length输出场景、3种cold snapshot；批量补测2种长度各10批，全部ID相同。脚本与生产源码SHA匹配；没有生产缓存改动、没有新增CPU异步适配、没有commit或push。
