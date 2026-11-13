# T04 延迟归因补充：热缓存、分段时钟与middleware控制

本文P4仅为公开测试双射的域标识，指方案3的混淆实现，不是“方案4”。

结论：旧42.953/118.507ms都是3500个输入Token，差别是客户端并发1/4，并不是两个输入长度的编译时延。Grammar编译接口不接收prompt；本轮热格实际进入native混淆编译的次数为0。输入增长会增加输入处理与prefill工作，不能据TTFT随输入增长认定Grammar重新编译。

本轮对齐热Grammar、输入长度和输出预算后分别测量可信输入准备、服务前端、排队、prefill及decode。所有数据来自本机CPU随机参数小模型；没有修改生产算法，也没有覆盖910B、MTP或边云部署。历史T04-E报告及原始数据保持不变。

无探针ABBA共704个测量请求，独立profiling共160个测量请求，原生middleware ABA共48个测量请求。预热不并入这些样本；原始逐批数据和所有测量脚本摘要均归档。

| 3500输入、1输出 | 原生含准备TTFT ms | P4含准备TTFT ms | P4−原生 ms |
| --- | --- | --- | --- |
| 并发1 | 27.435 | 37.141 | +9.707 |
| 并发4 | 58.991 | 97.700 | +38.709 |

## 一、无探针ABBA：同长度、同schema、同预算

服务顺序为原生A1→混淆B1→混淆B2→原生A2；所有请求使用 `0{1001}`，关闭prefix caching，每格显式预热Grammar。输入为实际64/512/3500/7000个ID，输出预算1与1000分开分析。四服务均保留原生模型、完整词表、采样器和固定线程配置。“无探针”仅指没有启用服务函数profiling和周期metrics探针；客户端逐请求及SSE计时始终存在，批次前后也读取metrics。

| 输入 | 并发 | 原生请求数 | P4请求数 | 原生HTTP TTFT ms | P4 HTTP TTFT ms | 原生含准备TTFT ms | P4含准备TTFT ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 1 | 40 | 40 | 6.583 | 6.225 | 6.612 | 6.465 |
| 64 | 4 | 40 | 40 | 11.093 | 10.862 | 11.114 | 11.046 |
| 512 | 1 | 40 | 40 | 8.640 | 6.884 | 8.678 | 7.938 |
| 512 | 4 | 40 | 40 | 12.562 | 18.174 | 12.586 | 19.244 |
| 3500 | 1 | 40 | 40 | 27.394 | 30.561 | 27.435 | 37.141 |
| 3500 | 4 | 40 | 40 | 58.956 | 90.719 | 58.991 | 97.700 |
| 7000 | 1 | 40 | 40 | 54.520 | 73.208 | 54.571 | 90.337 |
| 7000 | 4 | 40 | 40 | 126.681 | 190.029 | 126.727 | 210.857 |

![热TTFT长度对照](results/task04-latency/latency_hot_ttft.png)

每单元的无探针1-token结果来自两个服务各5批×4请求；它不是可靠尾分位数估计。固定并发下请求数量有限，保留A/B顺序漂移而不把一次差值写为普适开销。

| 输入 | 并发 | A1含准备TTFT | B1含准备TTFT | B2含准备TTFT | A2含准备TTFT |
| --- | --- | --- | --- | --- | --- |
| 64 | 1 | 5.926 | 6.325 | 6.605 | 7.298 |
| 64 | 4 | 9.322 | 9.621 | 12.471 | 12.906 |
| 512 | 1 | 10.057 | 6.585 | 9.291 | 7.299 |
| 512 | 4 | 13.386 | 18.865 | 19.623 | 11.786 |
| 3500 | 1 | 25.624 | 38.088 | 36.195 | 29.245 |
| 3500 | 4 | 58.772 | 90.996 | 104.403 | 59.210 |
| 7000 | 1 | 60.896 | 96.703 | 83.972 | 48.246 |
| 7000 | 4 | 139.436 | 234.722 | 186.991 | 114.017 |

## 二、TTFT区间恒等式与带符号差值

同一测量批的客户端均值和服务端histogram样本数逐一核对。定义：

`含准备TTFT = 可信准备 + 请求构造 + (HTTP TTFT−服务端TTFT) + (服务端TTFT−排队−prefill) + 排队 + prefill`

可信准备包括原生预分词、字节置换及envelope序列化；请求构造包含请求JSON等发送前工作。后两个差值是观测边界之间的残余，不能命名为JSON解析、编译器、进程通信或某一个函数。服务端prefill为首次SCHEDULED至首Token事件的时间区间，含chunked prefill及可能等待，不是模型算子净耗时。服务端和客户端只按同批同样本数对齐，没有逐请求跨进程trace。

3500输入、1输出的各观察区间均值如下，单位ms；各行六项相加等于该行含准备TTFT。

| 域 | 并发 | 可信准备 | 请求构造 | HTTP−服务端残余 | 服务端其余区间 | 排队 | prefill | 含准备TTFT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1 | 0.001 | 0.040 | 2.026 | 4.318 | 1.384 | 19.666 | 27.435 |
| native | 4 | 0.001 | 0.034 | 2.641 | 9.445 | 23.744 | 23.126 | 58.991 |
| P4 | 1 | 6.343 | 0.237 | 3.728 | 7.287 | 0.545 | 19.001 | 37.141 |
| P4 | 4 | 6.570 | 0.410 | 17.448 | 26.528 | 24.220 | 22.523 | 97.700 |

下表为3500输入、1输出的P4−原生差值；正负项均保留，单位ms。

| 并发 | 可信准备 | 请求构造 | HTTP−服务端残余 | 服务端其余区间 | 排队 | prefill | 净TTFT差值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | +6.343 | +0.197 | +1.702 | +2.968 | -0.839 | -0.665 | +9.707 |
| 4 | +6.569 | +0.377 | +14.806 | +17.083 | +0.476 | -0.603 | +38.709 |

只有净差值同时大于1ms且大于原生均值5%时，才列出“该区间差值÷净差值”。这只是避免小分母的展示规则，不是统计显著性标准。这些比例带符号，可能为负或超过100%，不是函数因果贡献；其余情况只保留毫秒差值，不给出劣化占比。

| 并发 | 可信准备比例 | 请求构造比例 | HTTP−服务端残余比例 | 服务端其余比例 | 排队比例 | prefill比例 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | +65.3% | +2.0% | +17.5% | +30.6% | -8.6% | -6.8% |
| 4 | +17.0% | +1.0% | +38.3% | +44.1% | +1.2% | -1.6% |

![3500并发4区间差值](results/task04-latency/latency_signed_intervals.png)

## 三、decode指标及原生middleware ABA控制

HTTP TPOT按首末Token事件跨度除以实际输出数减一；服务端decode TPOT按完成请求的decode区间累计除以对应输出数减一。两者分开报告；客户端JSON解析/还原累计或probe函数耗时不能再强行加到其中。1000-token请求仍未完成 `0{1001}`，只是合法前缀截断，业务完整schema吞吐为0。

| 输入 | 并发 | 原生HTTP TPOT ms | P4 HTTP TPOT ms | 原生服务端decode TPOT ms | P4服务端decode TPOT ms | P4客户端JSON/请求 ms | P4客户端还原/请求 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 1 | 1.964 | 1.976 | 1.964 | 1.976 | 11.404 | 4.578 |
| 64 | 4 | 3.746 | 3.865 | 3.746 | 3.865 | 8.403 | 3.161 |
| 3500 | 1 | 2.102 | 2.047 | 2.103 | 2.047 | 11.879 | 4.769 |
| 3500 | 4 | 3.869 | 3.692 | 3.870 | 3.693 | 7.434 | 2.734 |

同一ABBA中的3500输入、1000输出也直接记录了TTFT；每个域/并发各8请求。下表与本节TPOT来自同组请求，单位ms。前文输出预算1的详细区间分解用于隔离首Token，不能将两个输出预算的批次时间直接混算。

| 并发 | 原生HTTP TTFT | P4 HTTP TTFT | 原生含准备TTFT | P4含准备TTFT |
| --- | --- | --- | --- | --- |
| 1 | 25.986 | 30.435 | 26.030 | 37.920 |
| 4 | 80.127 | 101.979 | 80.159 | 117.807 |

另以完全原生输入/模型运行A→B→A。B仅新增 `BaseHTTPMiddleware.dispatch` 并执行 `await call_next(request)`，不读请求body、不解析JSON、不做混淆或准入校验。它观察额外task/SSE流路径的本机影响，不等于完整MixedRequestGuard的总成本，也不能直接从P4差值中减掉该控制量。

| 输入 | 并发 | A1 HTTP TPOT | B透传 HTTP TPOT | A2 HTTP TPOT | B−两A均值 | B相对两A均值 | A1/B/A2服务端decode TPOT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 1 | 1.762 | 1.913 | 2.183 | -0.060 | -3.0% | 1.762/1.913/2.183 |
| 64 | 4 | 3.479 | 3.933 | 4.255 | +0.066 | +1.7% | 3.479/3.933/4.255 |
| 3500 | 1 | 1.936 | 1.970 | 2.203 | -0.099 | -4.8% | 1.937/1.971/2.204 |
| 3500 | 4 | 3.940 | 3.389 | 3.783 | -0.472 | -12.2% | 3.941/3.391/3.784 |

本次B相对两A均值的TPOT变化范围为-12.23%至+1.70%，方向不一致；A前后漂移为-3.99%至+23.92%。这些结果不支持稳定的middleware新增成本，也不能据负值宣称稳定加速；不能据此把旧TPOT差值固定归因middleware。

每格只有4条实际1000-token请求，A1与A2是漂移参考，不能据此宣称可靠置信区间或在其他平台同幅度变化。所有请求真实输出ID均为15×1000，完整prompt ID摘要在A/B/A间一致；12条显式预热独立保存。

## 四、独立profiling证据及边界

P4的16个热批次逐批确认 `compile_handle` 调用数等于请求数，`compile_optimized_byte_grammar` 调用数为0。因此这些热批没有重新进入混淆native字节编译。逐批只保存count/inclusive/exclusive差值，没有entry_tags或PID差值；不能宣称逐格实测context_present。以下按PID列出服务整个生命周期的终态计数（含预热），作为交叉核对。

| P4进程 | 按实际调用推定角色 | validate次数 | snapshot次数 | compile_handle次数 | 进入时present/absent | native字节编译次数 |
| --- | --- | --- | --- | --- | --- | --- |
| 16374 | engine | 0 | 18 | 94 | 76/18 | 18 |
| 16369 | API | 94 | 94 | 0 | 0/0 | 0 |

API与engine各有进程本地snapshot；终态计数不能拆成某个冷批的逐PID耗时。进入时present/absent为未加锁观察，在并发下不是精确cache miss定义；实际native入口计数是补充证据。

API热请求仍调用snapshot，但命中进程本地缓存，不代表每次重新读文件。

冷schema单并发另用两个顺序发生的主调用分解HTTP增量：API `InputProcessor.process_inputs` 在提交engine之前完成，engine `XgrammarBackend.compile_grammar` 在首个合法调度前完成。每个冷请求两者各调用一次；主调用本身不重叠，分别保留inclusive时长，其子函数不能再加到该分解中。下表都是有服务函数探针的诊断样本，不替代上面的无探针性能。其他区间保留符号，包含未分段部分和探针扰动，不能强归因。

| 输入/并发 | 原生HTTP TTFT ms | P4 HTTP TTFT ms | ΔAPI主调用 ms | Δengine主调用 ms | Δ其他 ms | ΔHTTP TTFT ms | 对应带符号比例(API/engine/其他) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64/1 | 9.322 | 140.949 | +57.496 | +75.925 | -1.793 | +131.627 | +43.7%/+57.7%/-1.4% |
| 3500/1 | 26.908 | 158.703 | +55.537 | +72.821 | +3.437 | +131.795 | +42.1%/+55.3%/+2.6% |

对应的嵌套子函数另表只累计同线程互斥exclusive区间，不叠加inclusive；跨线程/进程的累计墙钟仍可能重叠，不能直接相加等同HTTP时延。

| 域 | 输入 | 冷格方法 | count | 累计exclusive ms | 每次exclusive µs |
| --- | --- | --- | --- | --- | --- |
| P4 | 64 | `MixedGrammarCompiler.compile_handle` | 8 | 1.597 | 199.620 |
| P4 | 64 | `_ArtifactRegistry.snapshot` | 16 | 324.281 | 20,267.583 |
| P4 | 64 | `grammar_runtime._load_grammar` | 16 | 595.008 | 37,188.016 |
| P4 | 64 | `grammar_runtime.validate_mixed_handle` | 8 | 0.560 | 70.011 |
| P4 | 64 | `BaseRenderer._tokenize_prompt` | 8 | 1.552 | 193.989 |
| P4 | 64 | `InputProcessor.process_inputs` | 8 | 0.583 | 72.854 |
| P4 | 64 | `XgrammarBackend.compile_grammar` | 8 | 0.302 | 37.734 |
| P4 | 64 | `GrammarCompiler.compile_optimized_byte_grammar` | 8 | 150.398 | 18,799.745 |
| P4 | 3500 | `MixedGrammarCompiler.compile_handle` | 8 | 1.438 | 179.782 |
| P4 | 3500 | `_ArtifactRegistry.snapshot` | 16 | 307.733 | 19,233.323 |
| P4 | 3500 | `grammar_runtime._load_grammar` | 16 | 576.797 | 36,049.828 |
| P4 | 3500 | `grammar_runtime.validate_mixed_handle` | 8 | 0.153 | 19.104 |
| P4 | 3500 | `BaseRenderer._tokenize_prompt` | 8 | 45.187 | 5,648.385 |
| P4 | 3500 | `InputProcessor.process_inputs` | 8 | 1.011 | 126.364 |
| P4 | 3500 | `XgrammarBackend.compile_grammar` | 8 | 0.291 | 36.323 |
| P4 | 3500 | `GrammarCompiler.compile_optimized_byte_grammar` | 8 | 142.981 | 17,872.677 |
| native | 64 | `BaseRenderer._tokenize_prompt` | 8 | 2.010 | 251.312 |
| native | 64 | `InputProcessor.process_inputs` | 8 | 1.450 | 181.203 |
| native | 64 | `XgrammarBackend.compile_grammar` | 8 | 1.275 | 159.407 |
| native | 64 | `GrammarCompiler.compile_grammar` | 8 | 2.638 | 329.740 |
| native | 3500 | `BaseRenderer._tokenize_prompt` | 8 | 24.827 | 3,103.437 |
| native | 3500 | `InputProcessor.process_inputs` | 8 | 1.095 | 136.911 |
| native | 3500 | `XgrammarBackend.compile_grammar` | 8 | 0.575 | 71.834 |
| native | 3500 | `GrammarCompiler.compile_grammar` | 8 | 1.868 | 233.510 |

3500输入、1000输出的probe每次调用统计如下。单位µs；`Fast.update`包含其调用的`Fast.decode_next`，两者inclusive不能相加。fill和accept为实际文法接口调用，不将OutputProcessor的批次调用数冒称token数。

| 域/并发 | 方法 | 实际次数 | 每次inclusive µs | 每次exclusive µs |
| --- | --- | --- | --- | --- |
| native/1 | `XgrammarGrammar.fill_bitmask` | 4000 | 6.798 | 6.798 |
| native/1 | `XgrammarGrammar.accept_tokens` | 4000 | 2.546 | 2.546 |
| native/1 | `FastIncrementalDetokenizer.decode_next` | 4000 | 2.582 | 2.582 |
| native/1 | `FastIncrementalDetokenizer.update` | 4000 | 4.971 | 2.390 |
| native/4 | `XgrammarGrammar.fill_bitmask` | 4000 | 6.252 | 6.252 |
| native/4 | `XgrammarGrammar.accept_tokens` | 4000 | 2.511 | 2.511 |
| native/4 | `FastIncrementalDetokenizer.decode_next` | 4000 | 2.551 | 2.551 |
| native/4 | `FastIncrementalDetokenizer.update` | 4000 | 4.388 | 1.837 |
| P4/1 | `XgrammarGrammar.fill_bitmask` | 4000 | 8.661 | 8.661 |
| P4/1 | `XgrammarGrammar.accept_tokens` | 4000 | 5.868 | 5.868 |
| P4/1 | `FastIncrementalDetokenizer.decode_next` | 4000 | 6.307 | 6.307 |
| P4/1 | `FastIncrementalDetokenizer.update` | 4000 | 11.267 | 4.960 |
| P4/4 | `XgrammarGrammar.fill_bitmask` | 4000 | 7.432 | 7.432 |
| P4/4 | `XgrammarGrammar.accept_tokens` | 4000 | 3.834 | 3.834 |
| P4/4 | `FastIncrementalDetokenizer.decode_next` | 4000 | 3.867 | 3.867 |
| P4/4 | `FastIncrementalDetokenizer.update` | 4000 | 6.995 | 3.128 |

完整累计诊断保留于 `latency-summary.json`。这些span可跨进程或线程并行，probe本身也增加计数和定时开销，不能把其每次平均耗时机械加到engine TPOT。初始化、首步和稳态的独立控制见组件附录；这里不将函数调用计时当作无探针系统的因果成本。

## 五、旧42.953/118.507ms的精确解释

它们是同样3500输入Token的P4补充组，分别并发1的3条与并发4的4条，运行于原主long组之后；中间只访问hot和long两个句柄，无重启或淘汰，因此按执行路径使用已热CompiledGrammar。旧补充关闭probe，且未采集histogram，不能拿旧主组queue/prefill分解其耗时。

| 并发 | 可信准备ms | 其余发送前ms | HTTP TTFT ms | 含准备首Token事件ms | 含准备首还原字符ms |
| --- | --- | --- | --- | --- | --- |
| 1 | 7.057 | 0.228 | 35.669 | 42.953 | 43.185 |
| 4 | 9.937 | 0.221 | 108.349 | 118.507 | 118.714 |

42.953/118.507ms的终点是携带ID的SSE事件到达，位于JSON解析和逆映射之前；首个还原字符对应43.185/118.714ms。旧主long没有显式预热，P4并发1三条HTTP TTFT为167.053、32.853、27.980ms，混合首次冷请求和后续热请求；原75.962ms均值不可称为热态TTFT。主组与补充组的缓存、探针和批次条件不同，差值不能全归因某一个因素。

## 六、组件附录、复现和限制

独立组件实测见[输入、分词、detokenizer组件说明](task04_latency_components.md)，原始摘要及批量低扰动补充位于同目录的 `components-review-manifest.json`、`components-summary.json.gz`、`input-batches-summary.json`。该附录的微基准不是HTTP差值的因果分摊；生产流程无需为本轮分析改变。

先按[T04-E环境与输入准备](task04e_performance.md)设置源码PYTHONPATH、DYLD_LIBRARY_PATH和 `.venv-t03`；下列命令明确依赖已经准备且验证PASS的 `artifacts/t04e/inputs/inputs.json`。各服务和CPU测量须独占窗口，不并行运行；每个输出路径使用新目录，保持断言开启。组件低扰动补测命令见组件附录。

```sh
.venv-t03/bin/python scripts/benchmark_task04_latency_http.py \
  --inputs artifacts/t04e/inputs/inputs.json --output artifacts/t04-latency/reproduce-http
.venv-t03/bin/python scripts/benchmark_task04_latency_components.py \
  --inputs artifacts/t04e/inputs/inputs.json --output artifacts/t04-latency/reproduce-components/summary.json
.venv-t03/bin/python scripts/benchmark_task04_latency_http.py --instrumented \
  --inputs artifacts/t04e/inputs/inputs.json --output artifacts/t04-latency/reproduce-probe
.venv-t03/bin/python scripts/benchmark_task04_latency_guard.py \
  --inputs artifacts/t04e/inputs/inputs.json --output artifacts/t04-latency/reproduce-guard
```

归档入口：[latency-review-manifest.json](results/task04-latency/latency-review-manifest.json)。`latency-request-samples.csv`保留每个新无探针/probe/guard请求；原始JSON无损gzip保存。所有阶段耗时均保持原始符号，不删除负差值、不把观察残余赋予未经测量的函数名。目标设备、MTP、边云5ms RTT/2Gbps和真实27B质量及性能仍未验收。
