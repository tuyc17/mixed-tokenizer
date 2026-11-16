# T04 trace 与无探针结果的交叉核对

结论：**重复短片段场景的无探针 inline 对照没有复现 trace 中约 24 ms 的总体收益。**最终对外结论必须使用无探针数据。trace 可以支持“输入执行、协程恢复和锁等待发生在哪里”，不能把某次 trace 的改进百分比作为部署收益。

本分析仅离线读取现有 JSON；未修改运行器、探针、服务或生产代码。范围为 L3500/c4、输出 1 token。trace 的 B/O 各 1 个服务、16 请求；无探针按 N/B/O/O/B/N 顺序，B/O 各 2 个服务、32 请求。两组并非同一服务内开关探针的实验。

## 1. 无探针结果优先

| 输入 | B HTTP TTFT | O HTTP TTFT | 相对变化 |
|---|---:|---:|---:|
| 重复短片段 | 85.295 | 84.340 | -1.12% |
| 自然中英代码 | 128.767 | 86.190 | -33.07% |
| 变化输入 | 98.366 | 86.165 | -12.40% |

单位 ms。重复短片段的 B 两个服务均值分别为 80.155、90.434；O 分别为 87.813、80.868。前一 B/O 服务对的 O 更慢，后一对 O 更快；-1.12% 小于此处的运行波动，不宣称稳定收益。

自然中英代码的两个 B/O 服务分别为 B=131.286/126.249、O=84.766/87.613，两轮方向一致且差值较大。变化输入的 B=96.901/99.831、O=91.202/81.129；它仍可能含可复用的公共片段，不能将其 HTTP 改善解释为“完全未命中的 BPE 路径也更快”。纯未命中开销以专门微测为准。

## 2. 重复短片段为何只剩约 1 ms

下表使用同一批生成请求对应的 Prometheus histogram sum/count，不拼接不同测试的单函数微测。定义 `server_other = server TTFT − queue − prefill`；这仍是边界剩余区间，不是编译耗时或 CPU。单位 ms。

| 区间 | B | O | O−B |
|---|---:|---:|---:|
| server_other 边界区间 | 25.876 | 18.088 | -7.789 |
| HTTP−server 边界区间 | 13.761 | 17.972 | +4.211 |
| 原生 queue 指标 | 23.515 | 25.708 | +2.193 |
| 原生 prefill 指标 | 22.143 | 22.572 | +0.429 |
| HTTP TTFT | 85.295 | 84.340 | -0.954 |

server_other 改善了 7.789 ms，但 HTTP−server 边界增加 4.211 ms、queue 增加 2.193 ms、prefill 增加 0.429 ms，抵消后总收益只剩 0.954 ms。原生 histogram 的 prefill 是首次调度到首 token 的区间，包含模型执行及相关等待，不能直接称为模型算子 CPU。

补充两个同客户端时钟的边界：B/O 发出请求至收到响应头为 37.634/33.789 ms，收到响应头至首 token 为 47.661/50.551 ms。前段下降约 3.845 ms，后段增加约 2.891 ms。该证据同样显示前后区间抵消，但响应头到达时间包含客户端读取/调度，不能代替服务端某个函数边界。

## 3. server 指标的真实起点

固定源码 `vllm/renderers/base.py` 的 `BaseRenderer.render_cmpl_async` 在 tokenize 之前设置 `arrival_time`（1268 行），随后 `process_for_engine_async` 将它写入 `engine_input`（1230 行）。`InputProcessor.process_inputs` 读取这个已有值（404 行），只有缺失时才使用当前时间。

因此本 HTTP 路径的 server TTFT 包含 renderer 分词和等待，**不是从 InputProcessor 开始才计时**。`vllm/v1/metrics/stats.py` 将首 token 的 API 统计时间减去 arrival_time；queue 使用引擎 QUEUED→首次 SCHEDULED，prefill 使用首次 SCHEDULED→首 NEW_TOKEN。server_other 可以包含 renderer、提交前处理、IPC 和引擎输出到 API 统计的区间，不能只归入 Grammar。

## 4. trace 扰动与运行漂移不能直接分开

| 服务类型 | trace HTTP TTFT | 无探针 HTTP TTFT | 差值 | queue 差值 | prefill 差值 |
|---|---:|---:|---:|---:|---:|
| N | 92.121 | 63.427 | +28.694 | +14.060 | +7.980 |
| B | 112.749 | 85.295 | +27.455 | +8.883 | +5.152 |
| O | 88.137 | 84.340 | +3.797 | +2.274 | +1.547 |

trace 中 B/O 改善 24.612 ms，无探针改善 0.954 ms，相差 23.658 ms。其中 queue+prefill 的 B/O 变化在 trace 中为 -7.591 ms，在无探针中为 +2.623 ms，两组差异约 10.214 ms。原生 N 本身也从 trace 的 92.121 ms 变成无探针的 63.427 ms，其 queue+prefill 差异约 22.040 ms；不能只把混淆路径的变化归咎于某个新增函数。

探针增加了 wrapper 调用、计时、缓冲区锁、后台 JSON 写出和线程上下文传播，可能改变 GIL/事件循环竞争及调度阈值。与此同时，独立服务中的模型执行速度、系统调度和请求实际到达形状也会变化。本实验没有同一运行环境内的受控探针开关，所以不能得出“探针纯开销就是 23.658 ms”，也不能将这部分全部改名为模型 prefill 漂移。

已完成的 trace cohort 去重表明相应 N/B/O 测试的模型计算量与分块数量一致，但它只证明那些 trace 批次，没有为当前无探针批次新增逐步事件证据。当前无探针数据确认相同输入/输出 Token ID、计数、预算和配置；没有直接观测每个模型函数的 CPU。

## 5. inline 客户端改变了到达形状

B/O 客户端 prepare wall 为 10.699/10.967 ms，平均值几乎相同；线程 CPU 为 6.291/7.885 ms。prepare 路径没有本轮生产功能改动，却观察到执行时间差异，说明不能忽略运行条件和线程调度。

更直接的证据是同批 4 请求发出时间跨度：B 为 13.033 ms，O 为 22.127 ms。inline 的多个客户端线程完成 prepare/serialize 后立即发送，不能保证四个请求以同样间隔到达服务。更分散的发送既会改变 HTTP 边界，也可能改变引擎排队及分块 prefill 的交错。不能根据 HTTP−server 的 +4.211 ms 单独确定是客户端 GIL、网络、API 处理还是服务端竞争。

prepared 额外复核会在计时前完成请求体构造并统一 Barrier 发出，以减少临时准备和发出顺序差异；它采用另一个明确的到达口径，不会覆盖或替换 inline 的原始结果。

## 6. prepared 无探针复核

### 6.1 第一轮：功能通过，但性能比较条件不足

`untraced-v1/prepared` 按 N/B/O/O/B/N、每服务 8 批、每批 4 请求完成，manifest 为 PASS，输出 Token ID 检查全部通过。保留其原始 HTTP TTFT 均值如下，单位 ms。

| 服务顺序 | 脚本状态 | 测量请求数 | HTTP TTFT 原始均值 |
|---|---|---:|---:|
| 00-N | PASS | 32 | 103.924 |
| 01-B | PASS | 32 | 123.897 |
| 02-O | PASS | 32 | 104.182 |
| 03-O | PASS | 32 | 157.783 |
| 04-B | PASS | 32 | 188.287 |
| 05-N | PASS | 32 | 141.279 |

同类型前后重复明显漂移：N 约 +36%，B 约 +52%，O 约 +51%。服务日志的墙钟范围跨 11 月 13 日 17:57 至 11 月 14 日 00:24，不能将该轮直接视为连续、稳定条件下的配对性能比较，也不据此计算可交付的稳定收益。

更直接的异常是两套计时指标出现巨大分歧：04-B 原生 server TTFT histogram 均值 **123126.892 ms**，而客户端 monotonic HTTP TTFT 均值 **188.287 ms**；05-N 分别为 **115347.392 ms** 与 **141.279 ms**。异常集中在 04-B 的第 4 批、05-N 的第 7 批（JSON repeat 从 0 开始分别为 3、6），对应 server histogram 批均值 983929.159/921976.711 ms，而客户端分别为 330.457/293.686 ms。

这些原始值不删除，但不能继续拿它们计算正常的 HTTP−server 边界，更不能将负的巨量残余解释为性能收益。两类计时边界不一致说明本轮时间窗口不满足正常归因前提；客户端 monotonic 原值也不能未经核验就当作完整墙钟用户等待。现有证据**不能确定确切休眠、时钟调整或其他系统原因**，不作单一原因断言。manifest/ID 的 PASS 证明功能执行完成，不证明性能数据可比较。

机器核对记录为 `artifacts/t04opt/prepared-v1-review.json`。

### 6.2 第二轮：连续复核通过，prepared 与 inline 分开报告

第二轮在不修改源码的条件下，用 `/usr/bin/caffeinate -i` 执行同一冻结脚本，完整 N/B/O/O/B/N、每服务 8 批均 PASS，输出在 `artifacts/t04opt/untraced-v2/prepared`。该运行措施不构成第一轮具体异常原因的证明。

| 服务顺序 | 脚本状态 | 测量请求数 | HTTP TTFT 均值（ms） |
|---|---|---:|---:|
| 00-N | PASS | 32 | 55.294 |
| 01-B | PASS | 32 | 85.150 |
| 02-O | PASS | 32 | 65.238 |
| 03-O | PASS | 32 | 66.863 |
| 04-B | PASS | 32 | 74.212 |
| 05-N | PASS | 32 | 52.224 |

每个版本共 64 条测量请求，合并均值 N=53.759、B=79.681、O=66.050 ms，O 相对 B 改善 **17.11%**。两轮 B/O 服务比较均改善，但仍保留 B 的 85.150/74.212 ms 等运行波动，不宣称该百分比在所有负载和机器上恒定。

| prepared-v2 区间 | B | O | O−B |
|---|---:|---:|---:|
| server_other 边界区间 | 24.459 | 15.402 | -9.057 |
| HTTP−server 边界区间 | 8.054 | 8.149 | +0.094 |
| 原生 queue 指标 | 25.314 | 22.420 | -2.895 |
| 原生 prefill 指标 | 21.854 | 20.080 | -1.773 |
| HTTP TTFT | 79.681 | 66.050 | -13.631 |

本轮 server_other 下降约 9.057 ms，queue/prefill 合计下降约 4.668 ms，HTTP−server 边界基本不变。相比 inline 的 B/O 发出时间跨度 13.033/22.127 ms，prepared-v2 的跨度为 0.147/0.110 ms；这是明确减少了客户端临时准备和发出形状差异的对照。它支持“固定同时到达条件下，输入相关优化可转化为整体收益”，但不能将全部 server_other 或 queue/prefill 下降归给 BPE 函数。

**最终必须保留两条结论：**本机这组 prepared repeat 改善 17.11%；真实 inline repeat 仅改善 1.12%，未显示稳定总体收益。prepared 不替代 inline，也不把 trace 的约 24 ms 改善追认为部署收益。

`timing-audit.json` 对 hot、TPOT、cold 与 prepared-v2 未检出跨时钟上界异常；prepared-v1 有两批异常，已明确排除于延迟收益结论。该 audit 只是必要的一致性检查，**不等于宿主机无噪声、计时完全无偏或环境绝对稳定**。当前证据足以区分可用结果与明显计时异常，不能消除所有性能不确定性。

机器核对记录为 `artifacts/t04opt/prepared-v2-review.json`。此前 `trace-vs-untraced.json` 是 inline 对照快照，其生成时 prepared 尚待追加；prepared 最终结论以本节、prepared-v2 原始 summary 和 timing audit 为准。

## 7. 证据与复现

- 原始无探针：`artifacts/t04opt/untraced-v1/hot/`。
- prepared 原始记录：`artifacts/t04opt/untraced-v1/prepared/`（不用于收益结论）、`artifacts/t04opt/untraced-v2/prepared/`。
- 跨时钟检查：`artifacts/t04opt/timing-audit.json`。
- 原始 trace：`artifacts/t04opt/diagnostic-v1/baseline-inline/`、`optimized-inline/`。
- 机器可读交叉核对：`artifacts/t04opt/trace-vs-untraced.json`。
- 离线重算：`python scripts/t04opt_trace_vs_untraced.py`。脚本检查 histogram 请求计数对应样本数，保留每服务及每批均值，不启服务、不加探针。
