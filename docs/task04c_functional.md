# T04-C 集中式真实服务功能验收

状态：实现及验证完成，待用户整体审阅。五项专用单元测试通过；四个真实服务完成180个请求，包含16条实际1000步输出；21216次完整248320位mask比较一致。代码基线为 T04-A 检查点 `fa6a09498fd4bf6294622d7bd39d95556bd9744d`，开发分支为 `demo/scheme3`。本项未修改运行库、vLLM 或 XGrammar，不提交 commit，不推送远端，不启用 CPU 异步推理或 MTP。

本项把验证从“配置允许较长输入”推进到实际服务执行：完整目标词表、一层固定随机模型、真实 prefill、真实逐 token 采样、标准 HTTP 与 SSE，以及每条实际输出 ID 历史的原生/混淆完整位图回放。随机模型不具备正式模型的业务能力；输出满足约束不表示工具调用意图正确。

## 实现位置与测试输入

| 文件 | 本项职责 |
| --- | --- |
| `scripts/prepare_task04c_inputs.py` | 复用冻结 T04-A 模型和 tokenizer，独立准备 P4/P6 新约束；验证长输出的词表下界；保序保存测试 schema，避免改变原生固定字段顺序。 |
| `scripts/run_task04c_e2e.py` | 顺序启动四个真实服务，执行基础矩阵、有限分支完整结束、流式输出、3500-ID 输入及实际1000步生成；核对输入 ID、还原字节、语义、完整 mask、引擎并发及实际动态库。 |
| `tests/test_task04_functional.py` | 五项独立见证：全词表下界、1000/1001步边界、有限/无限文法完整值、错误文法检测、原生 HTTP schema 保序。 |

新输入位于 `artifacts/t04c/inputs-v2/`，复制既有 Grammar 文件后增加新句柄。P4/P6 的 `deployment` 仍指向 T04-A 原目录；没有重建权重或改写原 tokenizer/profile。可信端 dumps 与线上 Grammar 目录分开。模型参数为 15,903,904，完整模型词表宽度 248320，位置配置8192，服务每批token预算512、最大运行请求数4。

| 用例 | 典型 Agent 场景 | 约束 |
| --- | --- | --- |
| W01 | 工具选择与授权结果 | JSON对象，`tool` 只能为 `read_file`/`run_tests`，`approved` 为布尔值，两字段必需，无额外字段。 |
| W02 | 工具执行摘要 | regex `(read_file\|run_tests):(ok\|error)`。 |
| W03 | 中文测试结果与重试标记 | JSON对象，`result` 为“通过”/“失败”，`retry` 为0/1，两字段必需，无额外字段。 |
| W04 | 测试文件及结果 | regex `tests/(unit\|integration)\.py:(PASS\|FAIL)`。 |
| LONG | 固定长度逐token计算见证 | regex `0{1001}`。1000次实际生成后仍不完整，必须以length结束。 |
| SHORT | 与LONG同构的完整结束对照 | regex `0{3}`。实际输出三个字符0后由合法EOS终止。 |

W01 的 JSON Schema 完整对象如下，声明顺序保留为 `tool`、`approved`：

```json
{"type":"object","properties":{"tool":{"enum":["read_file","run_tests"]},"approved":{"type":"boolean"}},"required":["tool","approved"],"additionalProperties":false}
```

有限分支见证补充真实模型自然结束，不替换一般 FSM。基础矩阵继续使用 F05 `(ab|ac)*d`、F07、F11、F12，其中 F05/F12 保留无限循环；单元见证还接受 `abac` 重复250次后追加 `d`，验证一般循环文法不是有限枚举表。

## 实际1000步生成的依据

扫描原生 TokenizerInfo 的全部248320个词表槽位，对每个非空 token 检查是否只包含ASCII字符 `0`。实际只有 ID15 符合，长度为1字节，因此该语言下任何一个可生成的普通 token 最多贡献1个字符0。空字节不能缩短输出；其他字节被文法拒绝；EOS必须等文法完成才合法。

由此，`0{1001}` 至少需要1001个非空输出token。测试请求 `max_tokens=1000` 后，必须同时满足：实际 `token_ids` 长度等于1000，完整内容为1000个字符0，`finish_reason=length`，Matcher 未完成且未终止，下一token位图仍与原生一致。不能仅依据请求配置中的1000声称执行了1000步。

该测试没有 `logit_bias`，没有替换模型 forward、sampler 或 Matcher；Grammar本身限制可采样集合。独立单元测试继续推进到第1001个字符，确认此时才完成，再接受原模型合法EOS并终止。SHORT则用相同机制在真实服务中自然完成，避免把“只能截断”误认成正常结束逻辑也通过。

四个长请求在同一服务同时运行。每个请求都发送3500个实际输入ID对应的文本或混淆envelope，不直接提交ID；`" a" * 3500` 在发送前必须由原 tokenizer 验证确实是3500个ID。并发断言读取真实服务 `/metrics` 中 `vllm:num_requests_running`，必须观察到4，不能用客户端线程数或HTTP连接数替代。

## 请求矩阵和判定口径

| 组别 | 配额与条件 | 通过依据 |
| --- | --- | --- |
| 基础RT20 | 每个profile24条约束＋8条无约束；P4/P6及对应原生共128请求。 | greedy/随机采样均执行；真实输入ID与原tokenizer逐ID一致，输出字节还原正确。 |
| 有限分支完整结果 | W01–W04 × P4/P6 × 原生/混淆，共16请求。 | 必须完整结束；JSON用独立JSON Schema validator，regex用独立匹配器检查完整成员关系。 |
| 短同构结束 | SHORT × 两profile × 原生/混淆，共4请求。 | 原生和混淆都完成并接受EOS。 |
| SSE补充 | F01及无约束 × 两profile × 原生/混淆，共8请求。 | 分帧输出还原，覆盖中文、组合字符和emoji输入。 |
| 长输入首token | P4三次、P6一次，原生/混淆成对，共8请求。 | 实际输入3500个ID，实际输出1个token，保留原生length结束。 |
| 长decode与并发 | 每profile四条并发请求，原生/混淆成对，共16请求。 | 每条实际1000步；四个服务均实测运行请求峰值4；混淆侧共8条约束请求达到该并发。 |

合计计划180个请求。约束结果分为 `SCHEMA_SUCCESS` 和 `VALID_PREFIX_TRUNCATED`；无约束另列。有限见证必须属于前者；无限语言未自然结束时合法前缀截断不计作完整schema成功。

位图回放调用真实原生/混淆 CompiledGrammar 和 Matcher，每个已输出token前比较全部248320位、合法ID位及accept结果；再比较完成/终止状态。未终止时额外比较输出后的下一位图。保存的哈希是审计记录，不替代内存中的逐word比较。本项没有截获服务在线bitmap，也没有把回放结果注入采样器。

原生和混淆采用相同输入、权重及采样配置。greedy输出必须逐ID、原始bytes及结束原因一致；随机采样的独立运行可以生成不同的合法结果，因此报告记录是否相同，但一致性判定仍以各自真实ID历史的完整mask对照和独立语义检查为准。

## 实测结果与证据

最终轮次为 `artifacts/t04c/e2e-run2`，原始每token检查点完整保留。审阅入口为 [review-manifest.json](results/task04c/review-manifest.json)，便于阅读的请求索引为 [e2e-summary.json](results/task04c/e2e-summary.json)，完整逐token证据为 [无损压缩JSON](results/task04c/e2e-full-summary.json.gz)。解压后的SHA与manifest绑定；索引仅省略中间检查点行，不减少实际比较次数。

| 证据 | 预期 | 实际 |
| --- | --- | --- |
| 专用单元测试 | 五项全部通过，无跳过。 | 5/5，通过；8.006秒。见 [unit-console.log](results/task04c/unit-console.log)。 |
| 四个服务 | native/P4、native/P6、mixed/P4、mixed/P6依次启动并完成。 | 四个全部通过；真实动态库路径与SHA均核对，未改冻结输入。 |
| 180个请求 | 完整、合法前缀截断、无约束分别计数。 | 88个完整schema结果，56个合法前缀截断，36个无约束成功；无未解释失败。 |
| 原生/混淆配对 | greedy逐ID等价；随机结果逐历史验证mask及语义。 | 90个配对实际全部逐ID、还原bytes和结束原因相同；随机独立样本相同不是未来运行的强制前提。 |
| 完整位图 | 所有真实约束输出历史逐word比较。 | 21216次比较一致，宽度248320位；accept与完成/终止状态一致。 |
| 长decode | 16条请求各有3500个输入ID，实际1000步输出。 | 全部1000个ID、1000个字符0、length结束，未提前完成；没有把请求上限当成实际生成数。 |
| 真实并发 | 4服务的引擎运行请求峰值均为4。 | 全部观察到4；混淆侧8条约束请求参与该并发。 |
| 冻结版本 | 权重、源代码、tokenizer及Grammar制品不变。 | 全部摘要验证通过；权重沿用T04-A的 `160210b9…f12a50c`。 |

关键完整结果实测示例：W01输出 `{"tool":"read_file","approved":true}`；W02输出 `run_tests:error`；W03输出 `{"result":"通过","retry":0}`；W04输出 `tests/integration.py:FAIL`。这些值经独立JSON/regex校验通过，表示结构正确，不表示某个工具真实执行或实际测试失败。

基础128条、有限分支16条、SHORT四条、额外SSE八条、长输入首token八条、长decode十六条，均达到计划配额。合法前缀截断56条中包括长decode十六条、首token八条，以及一般约束基础矩阵中32条未自然完成的输出；这些没有计入88个完整schema成功。

首轮真实服务 `e2e-run1` 的功能检查也全部完成，但其记录字段 `mode` 被采样方式覆盖，不能清楚标记native/mixed。仅修正为独立 `service_mode` 后，在新目录完整执行 `e2e-run2`，作为最终证据；原轮次压缩记录和日志另行保存。该修订不改变编译、推理、采样或判定逻辑，也没有合并两轮部分结果充当一次完整验证。

## Schema声明顺序的夹具回归

准备阶段发现并修复了一个测试驱动问题：`canonical_json` 会排序对象key。W01原先声明 `tool` 后 `approved`，若将整个manifest按key排序保存，重新读出的原生参考变成 `approved` 后 `tool`；固定后端的 `any_order=False` 会把这视为不同的输出顺序。初版单元测试因此在第一个token后发现完整mask差异。

这是参考输入被测试序列化过程改变，不是混淆编译器对同一输入不一致。修复只发生在测试工具：manifest保序保存；原生HTTP使用原生支持的JSON Schema字符串形式，避免通用HTTP helper排序嵌套schema；新增真实 `CompletionRequest.model_validate_json()` 回归确认顺序。保留W01原用例，并在全新 `inputs-v2` 目录重新构建及验证。初始失败日志单独保存，不并入最终通过轮次。

该发现同时明确工程前提：当参考后端的编译行为依赖声明顺序时，schema前处理、缓存键和测试oracle必须保留或统一约定该顺序；不能只凭 JSON对象键值相同就假定固定编译产物必然相同。本项没有改变生产端的 schema 处理合同。

## 复现

从仓库根目录设置已验证的T03本地CPU环境：

```sh
export T04C_ROOT="$PWD"
export T04C_PY="$T04C_ROOT/.venv-t03/bin/python"
export PYTHONPATH="$T04C_ROOT/src:$T04C_ROOT/tests:$T04C_ROOT/scripts:$T04C_ROOT/artifacts/t03/vendor/vllm:$T04C_ROOT/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$T04C_ROOT/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
unset PYTHONOPTIMIZE
```

已有冻结输入时直接运行五项见证及真实E2E；E2E输出目录必须不存在：

```sh
"$T04C_PY" -m unittest test_task04_functional -v
"$T04C_PY" scripts/run_task04c_e2e.py \
  --manifest artifacts/t04c/inputs-v2/manifest.json \
  --output artifacts/t04c/reproduction-01
```

需要重新准备制品时用新目录，不覆盖历史结果：

```sh
"$T04C_PY" scripts/prepare_task04c_inputs.py \
  --source-manifest artifacts/t04a/e2e-run2/inputs.json \
  --output artifacts/t04c/reproduction-inputs
```

然后将E2E的 `--manifest` 指向新目录下 `manifest.json`。单元测试固定使用本轮 `inputs-v2`，用于冻结回归；全新环境先按上式在该目录构建对应资产。模型与动态库继续使用固定源码及T03补丁，不为本项重新编译第三方包。

## 验证范围

本项只验证本机同步CPU服务，保留完整词表和ID空间，但使用一层full-attention随机模型。8192配置及3500输入/1000输出通过不能外推为正式27B长上下文质量、混合注意力、910B3、多卡、异步设备事件或MTP通过。实际请求耗时只用于定位验证过程，不构成本机性能对比；独立性能测量归T04-E。

四处编译适配和已知F13/F14/F15门禁继续沿用T03合同，相关直接回归及T04-D门禁结果在T04汇总中逐项映射。服务端chat/tool文本解析、thinking区间、多模态、非FSM、其他约束后端仍未因本项自动开放。下一阶段优先支持项的全量清单由T04-F统一整理。
