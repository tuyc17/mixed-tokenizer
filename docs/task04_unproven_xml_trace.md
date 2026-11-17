# XML01：最终结果一致，但 TagDispatch 编译快路径未保留

**XML01 在本轮测试中没有出现功能差异，但混淆编译失去了原生 TagDispatch 专用优化，进入普通逐 token 校验分支的次数明显增加。** 这说明当前方案尚未保持该功能的全部原生编译优化；本轮未进行此用例的专项性能测量，不能把次数比例解释为耗时比例。

用例是 `qwen_xml` 风格的工具参数，合法输出为：

```text
<parameter=path>src/main.py</parameter><parameter=dry_run>true</parameter>
```

## 观察口径

| 指标 | 原生 | P4 混淆 | P6 混淆 |
|---|---:|---:|---:|
| trace 中的状态条目数 | 80 | 80 | 80 |
| rule_id=0、state_id=0 的 fallback 列表长度 | **355** | **120849** | **120849** |
| 80 个状态的 fallback 列表长度之和 | 136182 | 2962217 | 2962217 |
| 与原生 trace 不同的状态数 | — | 12 | 12 |
| 序列化编译字段归一化是否一致 | 参考 | 是 | 是 |
| 实际回放的完整 token mask 是否一致 | 参考 | 是 | 是 |
| inspect 前后最终缓存是否一致 | 是 | 是 | 是 |

最初发现的 **355 → 120849 是第一个状态的列表长度**，并非全编译过程的总次数。12 个差异状态均属于原生 `xml_string` 规则（rule_id=0），state_id 为 0–11。聚合数按状态累加，同一词表 token 可以在多个状态计入，不是去重 token 数，也不是逐字节推进次数。

`fallback_indices` 在 `cpp/grammar_compiler.cc:667` 记录 token 进入通用校验分支。后续仍有最长公共前缀复用等优化，因此列表长度也不能直接当作完整 Earley 模拟的工作量或推理耗时。未执行额外计时，不报告性能倍数。

## 源码与真实中间产物解释

1. 原生 Grammar 的 rule 0 名为 `xml_string`，`body_expr_id=2`。对应表达式原始值为 `[7,2,0,1]`，类型 7 是 `TagDispatch`；其 exclude 包含结束字符串 `</parameter>`。
2. 当前 `src/mixed_tokenizer/grammar_ir.py:359–363` 将所有原始 AST 表达式替换为 `[5,0]`，即类型 5 的空 Sequence，并匿名化规则名。执行用字节 FSM 仍被保留并转译，但 AST 中的 TagDispatch 类型与字符串信息不再存在。
3. 原生 `cpp/grammar_compiler.cc:1438–1476` 的 `TagDispatchOptimization` 依赖该 AST 类型，预计算“token 从第 2 个字节起不包含触发串或排除串”的位图。混淆 Grammar 的表达式已是 Sequence，函数在 1442–1443 跳过这项预计算。
4. `GetSpeculativeCalculation` 的 490–505 行也依据 TagDispatch 类型构造专用字节集合；在 597–602 行选择专用位图，634–646 行可直接接受满足条件的 token。混淆编译进入 508 行起的普通 FSM 自环分析及 648–664 行的普通 ASCII 快路径；更多 token 到达 667 行后的通用校验。
5. 通用校验仍使用转译后的执行图和既有辅助计划，本例的最终 adaptive cache、归一化 Grammar/TI/Plan 以及实际位图仍一致。因此该 trace 差异是**原生优化适配缺口**，本例尚未体现为功能错误。

注意：trace 的 `fast_accepted_indices` 只在普通快路径 661 行追加；TagDispatch 的直接接受分支 643–646 行没有写入该数组。原生 rule 0 的此数组为空，并不表示原生没有使用快路径，也不能用两个数组的长度直接比较全部优化命中率。

## 后续适配边界

若要恢复这项原生优化，需要在不泄露原始字符串的前提下，保留并转译足够的 TagDispatch 类型、trigger/exclude 字节序列与规则引用信息，或通过等价辅助数据提供给编译器。之后应重新验证专用接受条件、完整缓存和在线位图一致性，并单独测量含/不含该优化的编译耗时。当前报告只定位差异，没有实施该扩展或修改冻结库。

证据目录：`report/work/scheme3_unproven_compile/results-structural-transport/XML01/`。各 profile 的 `comparison/trace.native.json`、`trace.mixed.json` 保存原始列表；`dumps/original_optimized_grammar.json` 和 `mixed_optimized_grammar.json` 保存 AST 差异。精确统计与文件 SHA256 见同目录报告文件 `xml01_trace_summary.json`。
