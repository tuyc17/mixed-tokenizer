# 字符预算修复的真实 HTTP 回归复现

本目录包含原样冻结的 `run_char_budget_http.py`、5 个字符预算源约束、5 个 JSON 空白回归源约束及源文件 SHA256。脚本独立构建混淆制品，再启动真实 CPU vLLM 服务；不伪造模型输出、不强制输出见证或 Token ID。历史测试脚本未被修改。

## 前置条件

先按项目 README 准备 Python 环境、已适配的 vLLM/XGrammar、目标完整 tokenizer、固定随机权重小模型和 P4/P6 tokenizer 部署目录。这里复用 T04 资产；不需要加载 27B 正式权重。必须使用本轮带 `utf8_start_bytes` 字符计数修复的动态库与配套 Python 实现，不能复用修复前的字符预算 Grammar 制品。

脚本检查方案3基点 `431f482608a354d5ef8f3c494738ec44d4a03f6c` 是当前 HEAD 的祖先，允许新增提交。它记录实际 HEAD、生产 Python/XGrammar 源码 SHA256 和实际加载的动态库 SHA256。`prepare` 与 `run` 之间、单次执行期间的源码或动态库发生改变，会要求重新生成制品。不要禁用 Python 断言。

部署 manifest 使用已有 `artifacts/t04c/inputs-v2/manifest.json`。必要字段为：

- `source_dir`：原生完整 tokenizer 目录。
- `native_model`：固定随机参数小模型目录。
- `profiles.P4.deployment`、`profiles.P6.deployment`：各自包含 `model/` 和 `tokenizer/` 的部署目录。
- `profiles.P4.trusted_map`、`profiles.P6.trusted_map`：对应的受信字节双射表路径。

这些路径必须实际存在，且两种混淆部署的模型权重与原生权重 SHA256 相同。跨机器迁移时修改 manifest 中的绝对路径，再执行 prepare；不能仅复制含旧路径的 prepared 清单。测试需要本机 `127.0.0.1` 临时端口访问权限。

## 命令

以下命令从本仓库根目录执行，不依赖开发机的 `/Users/.../report/work` 目录。若将复现包放到其他目录，只需调整 `CHAR_HTTP_REPRO`。显式设置 `SCHEME3_PROTOTYPE` 后，脚本不依赖自身在仓库中的相对位置。

```sh
# 从本仓库根目录执行；不是从 scripts 子目录执行。
export SCHEME3_PROTOTYPE="$PWD"
export CHAR_HTTP_REPRO="$SCHEME3_PROTOTYPE/scripts/task04_char_budget/http"
export PYTHONPATH="$SCHEME3_PROTOTYPE/src:$SCHEME3_PROTOTYPE/tests:$SCHEME3_PROTOTYPE/scripts:$SCHEME3_PROTOTYPE/artifacts/t03/vendor/vllm:$SCHEME3_PROTOTYPE/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$SCHEME3_PROTOTYPE/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
export OMP_NUM_THREADS=2

"$SCHEME3_PROTOTYPE/.venv-t03/bin/python" "$CHAR_HTTP_REPRO/run_char_budget_http.py" --help

"$SCHEME3_PROTOTYPE/.venv-t03/bin/python" "$CHAR_HTTP_REPRO/run_char_budget_http.py" self-check \
  --character-cases "$CHAR_HTTP_REPRO/character_cases.json"

"$SCHEME3_PROTOTYPE/.venv-t03/bin/python" "$CHAR_HTTP_REPRO/run_char_budget_http.py" prepare \
  --cases "$CHAR_HTTP_REPRO/whitespace_cases.json" \
  --character-cases "$CHAR_HTTP_REPRO/character_cases.json" \
  --manifest "$SCHEME3_PROTOTYPE/artifacts/t04c/inputs-v2/manifest.json" \
  --prepared "$CHAR_HTTP_REPRO/generated-run1/inputs.json"

"$SCHEME3_PROTOTYPE/.venv-t03/bin/python" "$CHAR_HTTP_REPRO/run_char_budget_http.py" run \
  --prepared "$CHAR_HTTP_REPRO/generated-run1/inputs.json" \
  --output "$CHAR_HTTP_REPRO/results-run1"
```

`self-check` 仅校验测试框架的独立语义判断，不启动服务。`prepare` 仅构建 Grammar 制品，产生 30 个逻辑构建记录；CHAR03/CHAR04 在每个 profile 内规范化为同一语言，因此对应 28 个不同文件/handle。本次实物总计 91,945,818 字节。准备完成状态为 `READY_NOT_RUN`。

`run` 使用 prepared 清单中已冻结的源约束、模型与制品路径，不重新读取 `--cases`、`--character-cases`、`--manifest`。prepared 清单文件和结果目录不得覆盖；重复实验请更换 `run1` 后缀。制品可以重复运行，但每次结果目录必须是新目录。

## 覆盖和配置

| 分组 | 每个服务的约束 | 服务 | 请求数 |
|---|---|---|---:|
| 字符预算 | CHAR01—04 为 Lark `max_chars`；CHAR05 为结构化标签 `AnyTextFormat.max_chars` | 原生、P4、P6 | 15 |
| 任意 JSON 空白 | WS01—05，`disable_any_whitespace=false`，前端 `any_whitespace=true,separators=null` | 原生、P4、P6 | 15 |
| 紧凑 JSON | WS01—05，`disable_any_whitespace=true`，前端 `any_whitespace=false,separators=[",",":"]` | 原生、P4、P6 | 15 |

9 个服务串行启动，每次只发送一个请求。服务为 float32、词表宽度 248320、上下文 8192、`max_num_seqs=4`、`max_num_batched_tokens=512`、eager 模式；不启用异步调度或 MTP。每次生成 `temperature=0,top_p=1,seed=20261116,max_tokens=64,ignore_eos=false`。

原生对照启用 `MIXED_GRAMMAR_REFERENCE=1`，实际编译为 1 线程、关闭缓存。混淆编译为 8 线程、关闭原生跨规则缓存，开启 `MIXED_GRAMMAR_EXPERIMENTAL_UNPROVEN=1`；debug 和缓存诊断关闭。这是功能验证，不是不同线程数下的性能对比。

CHAR01 覆盖英文 5 码点预算；CHAR02 为任意文本 3 码点；CHAR03/04 为任意文本 2 码点；CHAR05 限制 `<summary>` 与 `</summary>` 之间内容为 3 码点。源码中的中文、emoji、组合重音见证用于独立检查测试框架，不强制真实随机模型生成这些文本。严格边界、强制跨 Token Unicode、原生已知缺陷另由离线单测覆盖，不能仅凭 HTTP 输出宣称这些轨迹均已触达。

## 判定与证据

每条请求保存原始响应，然后核对输入 ID、输出解混淆、同一组原生/P4/P6 的实际输出 ID/字节/结束原因，以及实际输出轨迹中全部 248320 位 mask、accept、completed/terminated 和 EOS。完整输出另做独立 Unicode 码点预算或 JSON Schema 校验。Unicode 码点计数不等于 UTF-8 字节数、Token 数或视觉字素数；标签外壳不计入 CHAR05 内容预算。

`SCHEMA_SUCCESS` 表示完整输出、实际 EOS 终止且独立语义检查通过。`VALID_PREFIX_TRUNCATED` 表示因 64 token 预算停止，但实际前缀经过全 mask 校验；不等于已生成完整结果。部分 UTF-8 字符跨 Token 的截断不会被显示替换字符误判，实际字节前缀仍需通过 Matcher 回放。

成功执行应得到 `summary.json.status=PASS`、9 个服务、45 条请求、30 组同配置原生/混淆结果一致。完整输出/截断的分布和 mask 比较次数取决于实际模型与输出路径，不是跨模型固定门槛。原始响应、逐 Token 检查、语义计数、配置、源码/动态库摘要与日志位置均保留在结果目录的 `summary.json` 中。若失败，该文件保留原始响应与异常；mask 差异还记录前缀 ID 和差异候选 ID，不会以序列化相同掩盖运行时差异。

复现包不包含可重新构建的大体积制品或模型权重。`source_sha256.json` 核对脚本和两份源约束文件；服务执行证据由本次实际结果清单另行提供。

本次已完成结果见 [HTTP 结果摘要](../../../docs/results/task04-char-budget/http/RESULTS.md)。原始 summary 和服务日志保留实测绝对路径供审计；这些路径不是重跑所需目录。
