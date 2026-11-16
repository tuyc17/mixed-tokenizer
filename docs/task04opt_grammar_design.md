# T04 性能优化：冷制品序列化与热命中锁隔离

本次只修改独立模块 `grammar_runtime.py`。制品格式、公开句柄、XGrammar 编译输入、默认最小校验和 debug 校验范围保持不变，不新增 vLLM 或 XGrammar 补丁。

## 1. 冷 snapshot 只规范化一次

原流程在 `_read_envelope` 中执行 `digest_json(payload)`，规范化整个 payload 来校验 SHA；随后 `_ArtifactRegistry.snapshot` 再次规范化其中的 Grammar 和 Plan。大词表 Plan 的数组被重复处理。此前典型 snapshot 诊断中，第二次规范化约占28.72%；该比例是组件诊断，不是HTTP TTFT贡献。

新流程由 `_digest_and_retain_fields` 按排序后的顶层字段依次规范化并更新 SHA，同时保留 `grammar_json` 和 `plan_json` 的字符串。`_load_grammar` 完成原有校验后，snapshot 直接使用这些字符串。JSON仍通过原严格解析器读取；对象重复键、非标准数值、超限、非普通文件及符号链接限制不变。

等价依据：若顶层键按原序列化器的规则排序为 k1…kn，则 canonical(payload) 恰为 `{`、各 `canonical(ki):canonical(vi)` 以逗号连接、`}`。新旧 SHA 输入逐字节相同；保留的两个子值仍调用原 `canonical_json`，传给原生反序列化/编译器的字符串也逐字节相同。空对象、Unicode、转义字符和数值使用同一规则。

不能直接用文件里的原始JSON片段代替规范化值。比如同一有效制品可以有不同缩进、键顺序或Unicode拼写，原校验针对规范化内容。本次继续接受这些合法输入，也继续拒绝错误摘要；没有将“某个原始片段的hash恰好等于自带hash”当作新的接受条件。

这只消除重复规范化，不消除第一次严格JSON解析、完整内容摘要、必要Grammar检查或C++ Plan校验/索引。首次profile导入流程也未改变。API和Engine各自保有进程本地snapshot，不共享Python可变对象。

## 2. 热命中不再持有冷工作锁

原 `MixedGrammarCompiler._lock` 同时保护完整上下文LRU和整个冷编译。一条已热F05请求即使只查句柄，也会等待另一条F07的制品导入和原生编译。原 registry 同样让热snapshot等待冷文件读取/解析。

新锁分工：

| 位置 | 短锁 `_lock` | 冷工作锁 |
| --- | --- | --- |
| `_ArtifactRegistry` | snapshot查找、LRU顺序和完整发布 | `_load_lock`：文件读取、严格解析、校验、冷导入；仍串行 |
| `MixedGrammarCompiler` | context查找、绑定检查、LRU顺序和完整发布 | `_build_lock`：冷编译与缓存统计；仍串行 |

默认热请求先检查服务绑定，再在短锁内取强引用并调整LRU，直接返回。冷请求拿到冷工作锁后再次查缓存，避免等待期间其他调用已构建同一句柄而重复编译。编译失败不发布context；discard取得load锁后再清除snapshot，防在途导入于清理之后重新发布失败输入。

锁顺序为 build→load→短LRU锁；没有持有短LRU锁再获取load/build锁的路径。文件I/O、registry调用及原生编译均不在context短锁中执行。debug模式绕过热快速返回，继续每次读盘与诊断；它的性能不等同默认模式。

冷构建数量、原生worker预算及跨规则缓存写入顺序不变。已经返回的context/snapshot使用强引用，LRU淘汰不能销毁正在使用的对象；每个请求的Matcher仍由原生后端独立创建。该修改不新增两个同时进行的native编译，也不改变编译器的失败发布边界。

## 3. 仍须区分的等待来源

短锁仅消除组件内部的队头阻塞。它不能保证热请求立刻占到Python线程、线程池worker或CPU，也不能消除JSON解析持有GIL的影响。若vLLM编译线程池已经被冷请求占满，热请求可能在进入 `compile_handle` 前排队；这一部分必须由请求级trace另行量化。

固定热文法且没有冷构建时，原生编译入口次数应为0。不能把这两项优化写成对此前82.4%区间残余的完整归因；也不能把事件门控单元中的“热返回先于冷释放”写成真实HTTP加速百分比。

## 4. 新增测试规格与回归

`tests/test_task04opt_grammar_runtime.py` 覆盖：

| 测试 | 预期 |
| --- | --- |
| 顶层规范化拆分与原算法对照 | 空对象、键排序、Unicode、转义、数值的SHA完全一致；保留字符串与原canonical子值相同 |
| 编码次数与输入不变性 | 每个Grammar/Plan对象只规范化一次，原payload不被修改 |
| 非规范文件拼写 | 有缩进、不同键序和原始Unicode的有效文件仍可加载 |
| 无效封装 | 摘要错误、重复键、NaN及非对象payload继续拒绝 |
| 冷导入事件门控 | 冷load暂停时，另一已热snapshot可返回；冷释放后仍调用真实loader |
| 冷编译事件门控 | 冷native调用暂停时已热context可返回；两个同冷句柄调用只产生一次真实native编译 |
| discard与在途导入 | 完成失败清理后不残留该snapshot，后续可重新正常导入 |

事件门控只控制操作顺序，不伪造Grammar、mask或模型结果。既有 `test_task03_validation_cache` 继续验证debug每次检查、磁盘篡改、摘要/profile绑定、原生Plan失败恢复以及LRU有界性；T03规则缓存与T04生命周期/完整位图回归仍需纳入最终验证。

性能评估应使用同样的冻结制品和优化前提交，分别测冷snapshot、完整冷compile、热句柄命中和冷热混跑；同时保留无探针HTTP对照。组件计时不能直接相加冒称请求级因果分解。

## 5. 本地组件实测与复现

优化前固定为 `ee648c7ced3be2679b978ab4312fda2c31d4b505`。`scripts/benchmark_task04opt_grammar.py` 以四个独立进程执行 baseline→candidate→candidate→baseline，每进程每项3次，合并后每版本每项6个冷样本、6批每批1000次热调用。固定P4完整词表、同一制品和实际加载的原生库；默认debug关闭、跨规则缓存关闭、编译线程8。没有在时钟内读取诊断计数、做完整正确性比较或序列化CompiledGrammar。

结果文件为 `artifacts/t04opt/cold/components/comparison.json`。以下为墙钟均值，单位ms；冷热指标分别测量，不能按列相减推算内部函数耗时。

| 约束 | 制品原始bytes | 冷snapshot：原→优化 | 降幅 | 完整冷compile_handle：原→优化 | 降幅 | 热compile_handle：原→优化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 3,256,130 | 48.427→33.997 | 29.80% | 62.850→50.496 | 19.66% | 0.003184→0.003173 |
| coding_agent | 3,277,707 | 48.983→35.734 | 27.05% | 70.840→55.607 | 21.50% | 0.003867→0.003290 |
| large_report | 4,062,879 | 97.762→73.763 | 24.55% | 122.628→108.233 | 11.74% | 0.003131→0.003438 |

冷snapshot每次使用新registry，profile初始化在计时外。完整冷compile_handle每次使用新compiler，包含冷snapshot、Grammar反序列化和真实原生编译；profile、TokenizerInfo和compiler初始化在计时外。文件系统页缓存未清空，因此“冷”指应用缓存未命中，不表示磁盘物理冷读。thread_cpu_ms仅是调用线程CPU，不能代表8个原生worker合计CPU。

热命中仍约3—4微秒，large_report本次观测增加0.307微秒，保留该反向结果；本实验没有证明纯热单请求加速。锁拆分的目的在于隔离另一冷请求，不在于减少纯热查找的算法工作。

时钟外核对三种约束的Grammar字符串、Plan字符串、规范化CompiledGrammar JSON和完整首步token位图，其SHA在所有trial及前后版本中完全相同。实际加载的 `libxgrammar_bindings.dylib` SHA为 `853d473de84263522d4105d5e8d5427b40a41f87c58c0cd86de6342c65ddfd28`；原生库没有变化。

另列的事件门控实验中，原版两轮的热snapshot和热context均不能在冷工作释放前返回；优化版两轮均可返回。门控至多等待30ms再释放，实际门控持续时间单独记录；这些诊断耗时不作为普通请求延迟或HTTP加速比例。这个结果只证明短锁消除了已进入组件后的冷锁等待，不能消除进入组件前的线程池排队或Python GIL竞争。

复现命令（在prototype根目录执行，先确保没有其他CPU性能负载）：

```sh
.venv-t03/bin/python scripts/benchmark_task04opt_grammar.py \
  --baseline ../worktrees/scheme3-perf-baseline \
  --trials 3 --threads 8 --hot-iterations 1000 \
  --output artifacts/t04opt/cold/components-reproduce
```

脚本检查各worker实际导入的源码路径、实际加载原生库、冻结制品内容和前后编译产物。它不启动模型或HTTP服务；完整请求性能仍以本轮独立HTTP实验为准。新增7项及既有validation-cache11项已合计通过；最终总回归记录由主任务统一汇总。
