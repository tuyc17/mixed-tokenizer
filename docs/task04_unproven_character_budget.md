# CHAR01：序列化编译产物相同，运行时字符预算仍不一致

本轮已发现真实语义反例。对“最多 5 个 Unicode 码点”的约束，原生 Matcher 拒绝 `return!`，P6 混淆 Matcher 接受并完成该输出。`return` 有 6 个 ASCII 字符；P6 中的一个映射字节被原生 UTF-8 计数逻辑当成续字节，导致它被计为 5 个字符。该结果来自实际位图和 `accept_token`，不是仅凭源码推测。

此诊断只加载本轮已经独立编译的原生、混淆 CompiledGrammar 存档；没有复制原生缓存生成混淆产物，没有重新编译或修改冻结源码及动态库。

## 1. 最小可读反例

原生 Lark 输入：

```text
start: summary "!"
summary[max_chars=5]: /[a-z]*/
```

`summary` 至多 5 个字符，末尾 `!` 属于外层规则，不计入 summary 的预算。固定词表中，Token ID 671 表示 `return`，Token ID 0 表示 `!`。

| 比较项 | 原生 | P4 混淆 | P6 混淆 |
|---|---|---|---|
| Token ID | 671 | 671 | 671 |
| 对应字节（hex） | `72 65 74 75 72 6e` | `71 64 73 74 71 6d` | `67 fe 21 88 67 cf` |
| 可读形式 | `return` | `qdstqm` | 包含非 UTF-8 文本字节，以 hex 为准 |
| 原生谓词对每个字节的结果 | `1 1 1 1 1 1` | `1 1 1 1 1 1` | `1 1 1 0 1 1` |
| 按原生算法重新计算的字符数 | 6 | 6 | **5** |
| 空前缀位图是否允许 ID 671 | 否 | 否 | **是** |
| `accept_token(671)` | false | false | **true** |
| 继续接受 ID 0 后是否完成 `return!` | 首 token 已被拒绝 | 首 token 已被拒绝 | **完成** |

原生算法是 `(byte & 0xC0) != 0x80`：`0x88` 的高两位为 `10`，因此不增加字符计数。但它在 P6 中代表原始 ASCII 字节 `0x75`，原本必须增加 1。混淆后字节不必构成合法 UTF-8；继续按混淆字节的 UTF-8 位模式计数，不能代表原文字符数。

这里的计数是从实际 `TokenizerInfo.decoded_vocab` 字节按原生公式独立重算。当前 Python/FFI 没有公开读取 `token_char_counts_` 的接口，因此本报告不把重算结果表述成私有数组的内存 dump。

## 2. 跨 token 的第二个反例

`fixed` 对应 ID 21343，`a` 对应 ID 64。输入序列 `[21343, 64, 0]` 解码为 `fixeda!`，summary 有 6 个字符，必须拒绝第 2 个 token。

| 步骤 | 原生 | P6 混淆 |
|---|---|---|
| `fixed` 的字节 | `66 69 78 65 64` | `42 12 05 fe b4` |
| 按原生算法计算的 `fixed` 字符数 | 5 | **4**，`b4` 被当作续字节 |
| 接受 ID 21343 | 成功 | 成功 |
| 下一步位图是否允许 ID 64 (`a`) | **否** | **是** |
| `accept_token(64)` | false | **true** |
| 再接受 `!` 是否完成 | 不适用，已拒绝 `a` | **完成非法的 `fixeda!`** |

P4 在这两个 ASCII 反例上与原生一致；这不表示 P4 的字符预算普遍正确。CHAR02–CHAR04 的中文、emoji、组合重音用例已经发现 P4 的完整位图差异。

## 3. 为什么序列化 CompiledGrammar 对比没有发现差异

CHAR01 两侧真实序列化结果经过既定逆映射归一化后，Grammar、2 条 adaptive mask 缓存、TokenizerInfo 的可序列化字段、辅助 Plan 与诊断 trace 均一致。这些对比只覆盖可观察的序列化字段，不能等同于“全部内存产物和运行时语义相同”。

原生还有两类按字节重新计算的状态：

| 位置 | 原生处理 | 当前混淆情况下的影响 |
|---|---|---|
| `cpp/tokenizer_info.cc:359–370` `BuildTokenCharData` | 遍历每个 token 的字节，生成 `token_char_counts_` 和 `max_token_chars_` | 直接以混淆字节重新判断 UTF-8 续字节，计数改变 |
| `cpp/tokenizer_info.cc:549–558` `DeserializeJSON` | 反序列化后重建这些未序列化的派生数组 | 即使序列化 TI 逆映射全等，也不能保证派生计数等价 |
| `cpp/grammar_matcher.cc:1743–1782` `FillBitmaskForCharBudgetBoundary` | 在字符预算边界按 token 字符数过滤缓存中的 token | ID 671 的混淆计数 5，使它通过预算 5 的过滤 |
| `cpp/earley_parser.h:454` `StartsUTF8Codepoint` | 使用固定 UTF-8 位模式谓词 | 对混淆字节仍使用同一个固定谓词，无法保存原文计数语义 |
| `cpp/earley_parser.cc:384–408` `Advance` | 按上述谓词推进字符计数，失败时回退 | `fixed` 的混淆字节推进 4 次，导致下一 token 仍有预算 |
| `cpp/grammar_matcher.cc:1110–1121` `AdvanceWithCharacterBudget` | 对被判为字符起始的字节执行预算检查 | 在线接受路径也受同一错误分类影响，不能只修编译缓存 |

原始 CHAR01 全量词表回放证据：P6 空前缀有 **1909 个 32 位 mask word** 不同；接受 `fixed` 后有 **451 个 word** 不同。这里是 word 数量，不是不同 token 的数量。合法的 `fixed!` 在两侧都能完成，因此仅回放一个合法输出而不比较完整位图，会漏掉该反例。

本例无需依赖 AST 清理问题就能解释：预算元数据已保留，字节转移和缓存已归一化一致；差异出现在未转译的字符计数语义。AST 清理对其他特性的影响仍应单独评估，不能据此例一并判定。

## 4. 最小修复方向与尚未实施的边界

若要保持任意字节置换，至少需要增加字符分类的语义转译：对混淆字节 `c = π(b)` 使用 `χπ(c) = χ(b)`，其中 `χ(b) = ((b & 0xC0) != 0x80)`。这可以是 256 项布尔分类表，不要求在线恢复原字节。用相同分类规则生成 TI 派生计数，并覆盖 Matcher/Earley 的逐字节计数、原子 token 计数、预算边界过滤与回滚路径。

只修 `token_char_counts_` 不足以覆盖逐字节接受路径；只修改 Matcher 的谓词也不足以修正位图中的 token 计数快捷路径。限制置换必须保存 UTF-8 字节类别可避免这类计数变化，但会改变允许的置换集合，且不能据此自动覆盖其他未证特性。本轮仅给出诊断和后续设计边界，没有实施上述修复，也没有重建动态库。

## 5. 字符预算用例状态快照

| 用例 | 场景 / 合法见证 | P4 | P6 | 备注 |
|---|---|---|---|---|
| CHAR01 | 最多 5 码点；`fixed!` | 本次轨迹全量位图一致 | 位图不一致 | 两侧序列化编译字段归一化一致；另已证实接受非法 `return!` / `fixeda!` |
| CHAR02 | 最多 3 码点；`已修复!` | 位图不一致 | 位图不一致 | 两侧序列化编译字段归一化一致 |
| CHAR03 | 最多 2 码点；`✅🦋!` | 位图不一致 | 位图不一致 | 两侧序列化编译字段归一化一致 |
| CHAR04 | 最多 2 码点；`x́!` | 位图不一致 | 位图不一致 | `x` 加组合重音计 2 码点；两侧序列化编译字段归一化一致 |
| CHAR05 | structural_tag 内 AnyTextFormat 字符预算；`<summary>OK中</summary>` | 位图不一致 | 位图不一致 | 修正请求传输格式后原生合法、实际编译完成；两侧序列化编译字段归一化一致 |

CHAR05 初次 `COMPILE_FAILED` 是测试将 dict 直接传给要求 JSON 字符串的请求字段，发生于 `native_request`，不是实际编译失败。改为请求接口要求的 JSON 字符串后，使用同一冻结实现重跑，P4 在 token 位置 3 首次出现 2009 个 word 差异，P6 在位置 2 出现 14 个 word 差异；最终证据位于 `results-structural-transport/CHAR05/result.json`。两轮记录均保留。五个字符预算用例共 10 个 profile 配置，其中 9 个已出现实际位图差异；唯一暂未出现差异的是 CHAR01/P4 的本次轨迹。

## 6. 复现与证据

在项目根目录的 `prototype` 下运行：

```bash
DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar" \
  .venv-t03/bin/python ../report/work/scheme3_unproven_report/probe_char01.py
```

脚本直接读取 `results-final/CHAR01/P4|P6/comparison/compiled.native.json` 和 `compiled.mixed.json`，结合各自的 TokenizerInfo 反序列化；不启动 vLLM、不加载模型、不编译 Grammar。输出 `char01_minimal_counterexample.json`，记录每步 mask、accept、完成状态、真实 token 字节、独立重算计数、输入文件 SHA256 和进程实际加载库。

本轮实际加载库 SHA256：`10c533e85e171f25f83fa12f71ea23e4d68e341ca2a74723b979dc36e902dcb2`，通过 macOS dyld 当前进程映像列表核验路径，再计算文件摘要。原生与混淆存档来自独立编译；本诊断只复用各自存档。

主要证据：

- `report/work/scheme3_unproven_report/char01_minimal_counterexample.json`
- `report/work/scheme3_unproven_report/probe_char01.py`
- `report/work/scheme3_unproven_report/probe_char01.log`
- `report/work/scheme3_unproven_compile/results-final/CHAR01/result.json`
- `report/work/scheme3_unproven_compile/results-final/CHAR01/P6/comparison/compiled-comparison.json`
- `report/work/scheme3_unproven_compile/results-structural-transport/CHAR05/result.json`
