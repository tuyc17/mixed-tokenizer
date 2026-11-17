# T03 XGrammar 最小补丁与构建记录

此补丁仅服务本项目方案 3：原生语义前端 → 序列化优化 Grammar 字节转译 → 反序列化 → 原生缓存重建。它不依赖方案3.1。当前字符预算增补同时修改编译和在线Matcher的字符计数来源；状态迁移及预算判定语义仍与原生一致，详见[字符预算修复](task04_char_budget_fix.md)。

| 项目 | 固定值 |
|---|---|
| 上游 | `https://github.com/mlc-ai/xgrammar.git` |
| 源码提交 | `97787376faee5ed8466cfad57c99855e4ce2f6aa` |
| 评审基线 | XGrammar v0.2.8，序列化版本 `v16` |
| 补丁 | `patches/xgrammar-0.2.8-scheme3-byte-grammar.patch` |
| SHA-256 | `54d5e4d73b2b878e2dbe2854703691f72916747f89f40f823dd1aef358ec8ea3` |
| 补丁大小 | 含实验诊断及字符预算修复的累计80,458 bytes；14个源码文件 |
| 编译选项 | 线程1–8；V3在线`compile_optimized_byte_grammar`支持cache-on；准备和inspect仍cache-off；制品参考合同仍为`1/False` |

补丁和机器清单`patches/xgrammar-0.2.8-scheme3-byte-grammar.manifest.json`配套交付。V2已提交`6d50d84993358b716e098b352509a751ddd3e545`。V3两条安装路径均已在独立干净checkout实际执行`git apply --check`和apply，逐文件核对9份最终源码与测试checkout相同；证据为`artifacts/t03/rule-cache/patch-verification/result.json`。实现、测试及评审状态见 [跨规则缓存增补](task03_rule_cache.md)。

## 当前字符预算修复升级方式

全新固定上游应用当前累计补丁一次。已经安装上轮unproven实验增量的环境，只应用 `xgrammar-0.2.8-scheme3-char-budget.patch`：8文件、16,110 bytes，SHA256 `885fa43f1dd2408ebf245fe850dab8d63a541249ba03e533f142939ceaafca3c`，前置累计补丁SHA256 `f4f40d85693d94fc10591c6cb34e718e1848268be9a72a564f40d073aa6373a4`。仅部署V3的环境先应用unproven增量，再应用字符预算增量。已检出最新fork的环境不再应用补丁。

两条当前安装路径均实际apply并逐文件校验，14份最终源码与测试运行checkout一致，证据随本轮报告归档。重建XGrammar一次后重启服务；旧进程不会自动使用新动态库。旧混淆字符预算Grammar必须重新prepare，普通无字符预算Grammar和tokenizer制品不需要重建。

新Plan可选字段 `utf8_start_bytes` 表示原UTF-8起始字节集合经双射后的结果。CompiledGrammar持有独立只读计数视图，编译Parser使用相同转译谓词，在线Matcher使用计数视图；反序列化时从配套TI重建计数。该字段需要保留在产物等价比较中，不能忽略。详细兼容边界、成本及证明见[设计增补](task04_char_budget_fix.md)。实验模式仍关闭原生跨规则缓存，完整句柄LRU保持可用。

## 上轮实验诊断增量升级方式


以下只记录历史unproven终点，升级至本轮还需追加char-budget增量；全新部署按上一节使用最新累计补丁。已部署 V3（本项目提交 `4b9b8076148c94ece0597e9fd2d6f3607739e932`）的环境只应用 `xgrammar-0.2.8-scheme3-unproven.patch`。本轮增量为6个源码文件、22,784 bytes，SHA256为 `6f1f93493e9092c9c1cd598c6834b8ce29558c21bc7e12e66d206f69a96a8526`；前置V3累计补丁SHA256为 `a4bb28436f8e17f6ea6c67048d63f555d422a538c0e06ec54f498ab1684b8347`。两条路径均已实际检查、应用并逐文件校验一致，证据为 `artifacts/t03/unproven/patch-verification/result.json`。不能对同一环境同时应用当前累计补丁和本轮增量。

新增 `experimental_unproven=False` 参数不改变已有调用默认值。显式开启时仅放行此前未证明的特性范围，保留结构和计划校验，且必须关闭规则缓存。普通原生参考编译保持原流程。部署需重建XGrammar，但原严格模式profile/handle保持可读；新前端参数与实验制品使用新句柄。说明与测试规格见 [未证明范围实际编译诊断](task04_unproven_compile.md)。

## 历史V3升级方式

以下描述V3历史检查点，不代表当前累计补丁只包含V3。已经部署V2的环境应用 `xgrammar-0.2.8-scheme3-rule-cache.patch` 可升级至V3，再应用本轮unproven增量。V3增量28,650 bytes，SHA256为`ab0afcb347f750ea1a2e4827fbac19fd6d12e3b65f001e95b9fbc64d5c2e16d7`；前置V2累计补丁SHA256为`b849c2dadffb654eaaf581df9ac8e484f236fc8b63dd73d39d25b7856811ca71`。V3已提交为 `4b9b8076148c94ece0597e9fd2d6f3607739e932`；历史补丁记录与当前实验诊断增量分别保留。

## 历史V2升级方式

新部署从干净固定源码应用累计补丁 `xgrammar-0.2.8-scheme3-byte-grammar.patch`。已部署 V1 的环境只应用增量 `xgrammar-0.2.8-scheme3-threads.patch`，不要再次应用累计补丁。增量为 3 个文件、6,251 bytes，SHA256 `2daa694a7e6a4728d365ca298efbf54c4d26633fe96cdbf9c03224f70465712f`；前置 V1 累计补丁 SHA 为 `c85119a80fbbd61974b06f5927174ae93502c1452553ae76129a2723236e7a51`。两条路径均已实际 apply 并核对最终文件一致。应用后重新构建 XGrammar，原 profile/handle 不重建。

## 修改范围与接口

| 文件 | 实现与目的 |
|---|---|
| `cpp/byte_compilation_plan.{h,cc}`（新增） | 导出原词表 ID 顺序、原 trie 区间、各编译状态的原 candidate intervals、ASCII 谓词与有限 lookahead 查询 observer；导入时验证布局与边界。observer 由原生 helper 的实际行为生成，保留原生缺陷，不用修正语义替代原生结果。 |
| `cpp/grammar_compiler.cc` | 专用入口直接接收已优化 Grammar；使用保序区间计划、映射后的 ASCII 谓词和 observer，随后实际重建原生 token 分类缓存。诊断接口额外记录原索引与分支选择。多线程增补保留每状态私有计算，并在原 map 合并锁内发布 trace，避免共享 vector 数据竞争。 |
| `cpp/compiled_grammar_impl.h`、`cpp/compiled_grammar.cc`（字符预算） | 构建只读字符计数视图，保存谓词并在恢复时重建派生计数，纳入内存预算。 |
| `cpp/earley_parser.h/.cc`、`cpp/grammar_matcher.cc`（字符预算） | 逐字节推进及字符预算过滤统一使用转译谓词，保持原生计数、回滚和原子Token行为。 |
| `cpp/grammar_functor.{h,cc}`（V3） | RuleLevelCache新增混淆精确键域，缓存最终状态分类，复用分片锁/LRU，统计、估算预算和淘汰释放；普通原生键域隔离。 |
| `cpp/support/container.h`（V3） | 新增限定值类型可无异常move的列表入队方法，供缓存发布回滚使用；原PushBack接口保持。 |
| `include/xgrammar/compiler.h` | 声明三个编译接口及一个规则缓存统计接口，普通编译 API 保持兼容。 |
| `cpp/tvm_ffi/tvm_ffi.cc` | 注册三个编译接口及一个规则缓存统计接口。 |
| `python/xgrammar/compiler.py` | 暴露 Python 接口并检查参数。 |

```python
# 可信原生语义前端：不会生成最终 token mask/cache。
package_json = compiler.prepare_byte_grammar(grammar, max_observer_nodes=2_000_000)
# JSON 对象：grammar_json 与 plan_json 均为 JSON 字符串。

# 接收方：grammar 已完成字节转译并清除源 AST，plan 已同步映射。
compiled = mixed_compiler.compile_optimized_byte_grammar(grammar, plan_json)

# 仅测试：实际编译，同时返回 compiled_grammar_json 和 trace。
# compiler和mixed_diagnostic_compiler均为cache_enabled=False独立实例；
# 后者绑定混淆TI，不能拿cache-on在线实例调用inspect。
native_evidence = compiler.inspect_compilation(native_grammar)
mixed_evidence = mixed_diagnostic_compiler.inspect_compilation(mixed_grammar, mixed_plan_json)

# V3可选观测：在线compiler可以cache-on；prepare/inspect另用cache-off实例。
stats_json = mixed_compiler.get_byte_cache_stats()
```

三个专用入口允许线程数1–8。V3只对`compile_optimized_byte_grammar`允许cache-on；`prepare_byte_grammar`和`inspect_compilation`仍拒绝cache-on。普通原生API不增加这个线程范围限制。`prepare_byte_grammar`仍串行；线程池用于每状态计算。`ValidateAndIndex`在任务前完成，Plan只读共享；全部worker/Join成功后才发布新增规则结果和完整产物。诊断trace排序不能代替线程安全发布。

V3的`BuildByteRuleCacheContexts`从有序规则转引闭包构造不可变上下文，`MakeByteRuleCacheKey`补充当前state/root/interval/count；πASCII、observer等有效输入均在键中。key不包含完整Grammar摘要，全键字节相等才命中。命中复用最终`AdaptiveTokenMask`；miss调用既有cache-off计算，不走原生basic缓存再按另一lookahead适配的路径。详细字段、反例和证明见 [跨规则缓存增补](task03_rule_cache.md)。

`plan_json` 不是原参考 CompiledGrammar，也不包含原最终分类缓存。重新构建缓存仍执行原生算法。`trace` 包括 candidate intervals、possible_token_num、初始/最终 rejected_filled、快速接受索引、回退索引、trie 跳过访问和 lookahead 结果；正常编译不收集这些诊断记录。

导入限制包括：固定 plan 格式、词表宽度与完整 ID 顺序、原 trie 范围、各编译状态完整区间覆盖、128 个唯一 ASCII 映射字节、observer 节点/边与覆盖范围。plan JSON 最大 64 MiB，observer 最多 1,000 万节点；默认导出预算 200 万节点，token suffix 分析最多接受 4,096 字节长的单 token。超限明确拒绝。默认严格模式仍拒绝规则预算、capture、lazy、temperature、TagDispatch、Token/ExcludeToken 等未证明特性；当前实验开关允许实际尝试，不能据放行或成功编译宣称这些特性一致。

## 干净环境构建

在项目 `prototype` 根目录执行。`task_python` 指向专门用于 T03 的 Python 环境，不能指向 T02 环境。构建要求本机 C++ 工具链、CMake/Ninja；Linux/910B 环境应复用该环境已匹配的 Torch/运行时依赖。

```bash
task_python="$PWD/.venv-t03/bin/python"
task_vendor="$PWD/artifacts/t03/vendor/xgrammar"
task_patch="$PWD/patches/xgrammar-0.2.8-scheme3-byte-grammar.patch"

# 首次准备新的独立 checkout；已有已应用补丁的 checkout 不要重复 apply。
git clone https://github.com/mlc-ai/xgrammar.git "$task_vendor"
git -C "$task_vendor" checkout --detach 97787376faee5ed8466cfad57c99855e4ce2f6aa
git -C "$task_vendor" submodule update --init --recursive
git -C "$task_vendor" apply --check "$task_patch"
git -C "$task_vendor" apply "$task_patch"

uv pip install --python "$task_python" scikit-build-core setuptools-scm apache-tvm-ffi
# 普通安装避免依赖 editable 的 .pth；只替换本次环境中的 XGrammar。
CMAKE_BUILD_PARALLEL_LEVEL=2 uv pip install \
  --python "$task_python" --no-deps --no-build-isolation \
  --config-settings cmake.define.XGRAMMAR_ENABLE_CPPTRACE=OFF "$task_vendor"

"$task_python" -c 'import xgrammar as xg; assert hasattr(xg.GrammarCompiler, "compile_optimized_byte_grammar"); print(xg.__file__)'
PYTHONPATH="$PWD/src:$PWD/tests" "$task_python" -m unittest test_task03_gate -v
```

原 T03 构建使用独立 `.venv-t03`，历史首次编译约 48 秒、该轮最后一次增量编译约 23 秒；这些是历史构建记录，不是本轮多线程性能或设备性能承诺。editable 安装生成的包版本显示 `0.2.9.dev0+g97787376f.d20261111`，这是 `setuptools-scm` 对固定源码提交自动计算的版本号；不能据此宣称使用了另一版源码。部署核对应使用固定源码 SHA、补丁 SHA 和序列化版本。

本机采用 editable 安装时，macOS 曾将 `_editable_skbc_xgrammar.pth` 标成 hidden，导致 Python 跳过该文件。可只对本次环境该文件执行 `chflags nohidden`，或在明确使用源码 Python 包时指定：

```bash
export PYTHONPATH="$PWD/src:$PWD/tests:$task_vendor/python"
export DYLD_LIBRARY_PATH="$task_vendor/build/install/platlib/xgrammar${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
"$task_python" artifacts/t03/probe_xgrammar_core.py
```

此 macOS 处理不是 Linux 部署要求。以上 `artifacts` 下最小 probe 属于本地验证证据，正式可移植门禁回归位于 `tests/test_task03_gate.py`。

## 语义门禁

`src/mixed_tokenizer/grammar_gate.py` 提供 `semantic_gate(original_optimized: dict) -> None`。输入必须是已验证、尚未清除 AST 且尚未混淆的原生优化 Grammar。正常制品生成必须调用；受控诊断路径不调用。失败抛出含 `F13` 或 `F14` 的 `ValueError`。

- F13：遍历实际 lookahead 的 AST/规则引用闭包，保守拒绝含非 ASCII 字符类端点的约束；Unicode 字面量不因此被拒绝，F12 正常通过。
- F14：把原 FSM 与识别 `CR CR LF` 子串的四状态自动机组合，通过规则关系固定点识别该子串能否出现在 root 语言中。epsilon、可空规则、规则拆分及有限/无限重复都参与分析；非空分隔字节会打断子串。普通 CR、LF、CRLF 保持允许。

该门禁按缺陷族保守拒绝，可能拒绝某些特定词表并未触发缺陷的 schema；它不等于所有原生语义问题的完备检测。分析预算超过 2,000 万次边访问也拒绝，不能因超限放行。JSON Schema 前端的其他已发现原生限制由前端门禁另行处理。

## 多线程增量验证

独立线程门禁与worker异常恢复测试为`tests/test_task03_thread_native.py`。V2历史证据覆盖全部线程数1–8、三个专用入口、非法线程数、cache拒绝、普通原生9线程及真实worker错误后恢复。V3修改后，只有prepare/inspect继续拒绝cache-on，在线compile改为支持；旧测试应按当前合同调整，不能沿用旧拒绝预期。四处字节适配、ThreadPool和在线Matcher不因V3改变。新增缓存专用测试及实测见 [跨规则缓存增补](task03_rule_cache.md)。
