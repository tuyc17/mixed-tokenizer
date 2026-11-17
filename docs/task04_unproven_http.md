# 方案3 JSON 空白配置修复：真实 HTTP 复现说明

本说明复现同一组 WS01—WS05 schema 在两种空白配置下的真实 vLLM HTTP 推理。每种配置分别启动原生、P4 混淆、P6 混淆服务，共 6 个服务、30 个请求。脚本不强制模型生成见证输出，不替换模型或采样器。验收重点是**同一空白配置下原生与混淆结果一致**；不同空白配置允许生成不同文本。

执行入口为 `report/work/scheme3_unproven_compile/run_whitespace_http.py`。本说明已实际执行该脚本的 `--help` 核对参数；编写说明期间没有重新启动服务，也没有修改冻结脚本。

## 1. 环境与已有输入

以下命令针对本项目已准备好的本机 CPU 环境，不是从空目录安装依赖的步骤。需要保留本轮实验补丁、已编译的 XGrammar 动态库、目标 tokenizer 资产、随机小模型及 P4/P6 部署目录。

| 项目 | 本次固定内容 |
|---|---|
| 项目目录 | `/Users/chuwenjie/Documents/ChatGPT/StructuredOutput` |
| Python 环境 | `prototype/.venv-t03/bin/python` |
| 原型基线 HEAD | `431f482608a354d5ef8f3c494738ec44d4a03f6c`，叠加本轮冻结工作区补丁；仅检出这个提交不足以复现新增实验接口 |
| vLLM 原生起点 | `5df63a7203cdb9328d824a27b682e77c7b9928be`，本机使用包含方案3适配的源码 |
| XGrammar 动态库 | `prototype/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar/libxgrammar_bindings.dylib` |
| 本次动态库 SHA256 | `10c533e85e171f25f83fa12f71ea23e4d68e341ca2a74723b979dc36e902dcb2` |
| 冻结脚本 SHA256 | `9bf111393c6577363cc38f6a78d346374b54eaa2a8cbea3bbaa074b9fa46face` |
| 模型 | 固定随机参数、单层 full-attention 小模型，完整词表宽度 248320；不是 27B 正式权重 |
| 模型权重 SHA256 | `160210b9333bd9c516c3d3828fcdb20f95889cf5b583260d53b722072f12a50c` |
| 部署 manifest | `prototype/artifacts/t04c/inputs-v2/manifest.json` |
| 用例来源 | `report/work/scheme3_coverage/cases.json`，脚本只选择 WS01—WS05 |
| 已准备制品清单 | `report/work/scheme3_unproven_compile/whitespace-http-prepared/inputs.json` |
| 已完成 HTTP 结果 | `report/work/scheme3_unproven_compile/whitespace-http-results-localhost/summary.json` |

manifest 中 `source_dir` 指向 `prototype/artifacts/handoff-source`；`native_model` 指向 `prototype/artifacts/t04a/e2e-run2/tiny-8192`。P4/P6 各自的 `deployment` 指向 `prototype/artifacts/t04a/e2e-run2/{P4,P6}/service`，`trusted_map` 指向 `prototype/artifacts/t03/e2e-inputs/{P4,P6}/trusted-bundle/trusted/byte_permutation.json`。这些字段在实际文件中是绝对路径，换机器时必须准备对应资产并调整路径。

已准备的 `inputs.json` 内嵌用例、模型路径、profile 路径、两种前端配置及制品 handle/文件 SHA256。其 `status=READY_NOT_RUN` 表示制品准备完成，不会随着后续 HTTP 执行更新为 PASS；HTTP 执行结果另存于 `--output` 目录。

```sh
cd /Users/chuwenjie/Documents/ChatGPT/StructuredOutput
export PYTHONPATH="$PWD/prototype/src:$PWD/prototype/tests:$PWD/prototype/scripts:$PWD/prototype/artifacts/t03/vendor/vllm:$PWD/prototype/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$PWD/prototype/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
export OMP_NUM_THREADS=2

prototype/.venv-t03/bin/python report/work/scheme3_unproven_compile/run_whitespace_http.py --help
```

实际 CLI 为：`run_whitespace_http.py {prepare,run} [--cases PATH] [--manifest PATH] [--prepared PATH] [--output PATH]`。必须保留 Python 断言，不能加 `-O`。脚本会检查基线 HEAD，不会自动修改 checkout；若 HEAD 已前移，需要由实验维护者明确迁移复现基线，不能把回退生产工作区作为自动复现步骤。

## 2. 两种运行方式

**方式 A：复用已准备制品，直接重跑 HTTP。** 不需要再执行 prepare。下面结果目录必须尚不存在；重复执行时更换目录后缀，保留历史证据。

```sh
prototype/.venv-t03/bin/python report/work/scheme3_unproven_compile/run_whitespace_http.py run \
  --prepared "$PWD/report/work/scheme3_unproven_compile/whitespace-http-prepared/inputs.json" \
  --output "$PWD/report/work/scheme3_unproven_compile/whitespace-http-replay-01"
```

**方式 B：从已有部署 manifest 重新构建 Grammar 制品，再重跑 HTTP。** 这会调用真实 `build_grammar`；prepare 不加载推理模型、不启动服务。`--prepared` 指向的新清单文件必须不存在。

```sh
prototype/.venv-t03/bin/python report/work/scheme3_unproven_compile/run_whitespace_http.py prepare \
  --cases "$PWD/report/work/scheme3_coverage/cases.json" \
  --manifest "$PWD/prototype/artifacts/t04c/inputs-v2/manifest.json" \
  --prepared "$PWD/report/work/scheme3_unproven_compile/whitespace-http-prepared-replay-01/inputs.json"

prototype/.venv-t03/bin/python report/work/scheme3_unproven_compile/run_whitespace_http.py run \
  --prepared "$PWD/report/work/scheme3_unproven_compile/whitespace-http-prepared-replay-01/inputs.json" \
  --output "$PWD/report/work/scheme3_unproven_compile/whitespace-http-rebuilt-replay-01"
```

prepare 应输出 20 条 `PREPARED`，最后输出 `READY_NOT_RUN`。20 个制品来自 5 个 schema × 2 种空白配置 × 2 个 profile，存放于清单同目录下的 `grammars/{any_whitespace,compact}/{P4,P6}`。同一 schema/profile 在两种配置下的 handle 必须不同。

`--cases`、`--manifest` 由 prepare 读取；run 使用 `--prepared` 已内嵌的信息，不能通过向 run 传另一个 `--cases` 或 `--manifest` 替换用例或模型。`--output` 只控制 run 的结果目录。若要迁移机器，建议先修正部署 manifest 并重新 prepare；直接复制旧清单不会自动重定位其中的绝对路径。

run 会在 `127.0.0.1` 选择临时端口，依次启动、测试并关闭 6 个实际服务；不要求手工预先启动 vLLM。环境需要允许本地端口绑定。首次受沙箱限制的尝试在绑定端口时失败，没有发出测试请求；原始失败记录保存在 `whitespace-http-results/summary.json`，获准本地端口访问后的完整结果在 `whitespace-http-results-localhost/summary.json`。

## 3. 六个服务的配置与本次结果

全部服务使用 `--dtype float32 --max-model-len 8192 --max-num-seqs 4 --max-num-batched-tokens 512 --enforce-eager`，`served-model-name=mixed-tiny`，CPU 同步调度，不启用 MTP。混淆服务另指定部署中的 tokenizer 目录、`--tokenizer-mode mixed_bytes` 和 `mixed_tokenizer.service_guard.MixedRequestGuard`。

| 服务 | 空白配置 | vLLM `disable_any_whitespace` | 前端 `any_whitespace` / `separators` | 实际编译线程 / 规则缓存 | 请求数 | 完整 EOS | 合法前缀截断 |
|---|---|---:|---|---|---:|---:|---:|
| 原生 | 任意合法 JSON 空白 | false | true / null | 1 / 关闭 | 5 | 1 | 4 |
| 混淆 P4 | 任意合法 JSON 空白 | false | true / null | 8 / 关闭 | 5 | 1 | 4 |
| 混淆 P6 | 任意合法 JSON 空白 | false | true / null | 8 / 关闭 | 5 | 1 | 4 |
| 原生 | 紧凑格式 | true | false / [",", ":"] | 1 / 关闭 | 5 | 5 | 0 |
| 混淆 P4 | 紧凑格式 | true | false / [",", ":"] | 8 / 关闭 | 5 | 5 | 0 |
| 混淆 P6 | 紧凑格式 | true | false / [",", ":"] | 8 / 关闭 | 5 | 5 | 0 |
| 合计 | 两种配置 | — | — | — | 30 | 18 | 12 |

两种前端配置均固定 `indent=null, strict_mode=true, max_whitespace_cnt=null, any_order=false`。任意空白包括 JSON 结构位置允许的空格、tab、LF、CR；紧凑配置不额外插入这些结构空白，并不意味着删除字符串值内部的合法空白。

脚本为混淆编译设置 `MIXED_GRAMMAR_MAX_THREADS=8`、`MIXED_GRAMMAR_RULE_CACHE=0`、`MIXED_GRAMMAR_EXPERIMENTAL_UNPROVEN=1`，并关闭 `MIXED_GRAMMAR_DEBUG_VALIDATION` 和 `MIXED_GRAMMAR_CACHE_DIAGNOSTICS`。原生服务额外设置 `MIXED_GRAMMAR_REFERENCE=1`，该对照分支实际使用 1 线程、关闭缓存；因此不能仅凭 summary 中共用环境字典的 `MAX_THREADS=8` 将原生也写成 8 线程。`services[].compiler_policy` 已记录这个区别。本轮验证功能一致性，不提供线程配置的性能对比。

## 4. 请求、schema 与验证过程

每个服务都发送相同 5 个 `/v1/completions` 请求。prompt 格式是 `Return a result conforming to the supplied constraint. Case WS01.`，按用例替换编号；生成参数固定 `temperature=0, top_p=1.0, seed=20261116, max_tokens=64, ignore_eos=false, return_token_ids=true, skip_special_tokens=false`。

| 用例 | Agent 场景 | schema 的唯一必需属性及枚举值 | 本次紧凑输出 |
|---|---|---|---|
| WS01 | 工具执行结果 | `status: {"enum":["ok"]}` | `{"status":"ok"}` |
| WS02 | 执行计划 | `action: {"enum":["run_tests"]}` | `{"action":"run_tests"}` |
| WS03 | 文件清单 | `path: {"enum":["src/main.py"]}` | `{"path":"src/main.py"}` |
| WS04 | 诊断结果 | `level: {"enum":["warning"]}` | `{"level":"warning"}` |
| WS05 | 审阅结论 | `decision: {"enum":["approve"]}` | `{"decision":"approve"}` |

五个 schema 均为 `type=object`，上述属性列在 `required` 中，`additionalProperties=false`。例如 WS01 原始约束是：

```json
{"type":"object","properties":{"status":{"enum":["ok"]}},"required":["status"],"additionalProperties":false}
```

原生请求携带 `structured_outputs={"json":"<上述 schema 的 JSON 字符串>"}`。混淆请求的 prompt 由 `TrustedFrontend.prepare_text` 加 `serialize_envelope` 生成，约束字段为 `structured_outputs={"serialized_grammar_handle":"<prepare 生成的对应 handle>"}`。这里是方案3扩展的 handle 输入，不是未修改的原生 vLLM API 字段。

脚本核对实际输入 Token ID 与原 tokenizer 编码一致，检查混淆输出解映射及流式帧还原，再用**相同空白选项**独立构建原生 oracle。它不会使用旧版硬编码紧凑配置的 `ReplayOracle`。每个真实输出 token 都检查全部 248320 位 mask、目标 ID 是否允许、`accept_token` 结果及 completed/terminated 状态；未终止轨迹还检查下一步 mask。同配置下，原生输出分别对比 P4/P6；每条混淆输出也进行实际轨迹回放。

`SCHEMA_SUCCESS` 必须同时满足 HTTP `finish_reason=stop`、实际 EOS 路径使两个 Matcher 完成并终止，以及还原结果通过 JSON Schema 校验。`VALID_PREFIX_TRUNCATED` 表示 HTTP 因 64 token 预算结束，实际输出轨迹均合法，但不宣称已生成完整 JSON；不能把这 12 条写成完整 schema 成功。

## 5. 结果读取与验收边界

下列命令只读取已完成结果，不会启动服务。读取自己的重跑结果时替换 JSON 路径。

```sh
prototype/.venv-t03/bin/python - <<'PY'
import json
from pathlib import Path
path = Path('report/work/scheme3_unproven_compile/whitespace-http-results-localhost/summary.json')
result = json.loads(path.read_text())
print('status:', result['status'])
print('services / requests / comparisons:', len(result['services']), len(result['records']), len(result['comparisons']))
print('phase counts:', result['counts'])
print('full mask comparisons:', result['full_mask_comparisons'])
print('all same-option outputs equal:', all(item['greedy_outputs_equal'] for item in result['comparisons']))
PY
```

本次固定环境结果是 `PASS`、6 个服务、30 条请求、20 组同配置结果一致、1444 次完整 mask 比较；任意空白 3 条完整 EOS 加 12 条合法截断，紧凑格式 15 条完整 EOS。任意空白下只有 WS02 在 64 token 内完成，其余用例因随机小模型连续生成大量合法空白而截断。五个 schema 在两种配置之间的原生输出均不同，但每种配置内部原生/P4/P6 的实际 ID、还原字节及结束原因一致。

**18/12 的完成分布及 1444 次 mask 比较是这一次固定模型、权重、tokenizer、配置和输出轨迹的实测值，不保证更换模型、资产、软件环境或采样条件后仍得到相同计数。** 1444 包含同一实际轨迹针对不同 profile 的回放，不等于 1444 个独立请求或互不相同的语法状态。通用验收条件是相同配置下原生/混淆的编译与实际解码行为一致、合法终止或如实报告合法预算截断；不是要求任意模型都生成上述固定文本。

完整原始响应、输入 ID、输出 ID、还原字节、逐 token mask 摘要与状态、六个服务的实际命令和日志路径都在 `summary.json` 中。服务日志与清单分开保存于结果目录。脚本最终比较生产源码哈希，源码运行中变化会导致失败；本次断言通过。实际加载动态库路径和 SHA256 也已记录。此次只覆盖本机同步 CPU 小模型的这 5 个 schema 与两种空白配置，不构成异步调度、MTP、27B 正式权重或全部未证明约束的一致性结论，也不构成性能评估。
