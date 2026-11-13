# T04-A：tokenizer 制品与服务上下文长度解耦

状态：实现与本机验证完成，待用户检查代码逻辑与阶段结果。完整单元回归 162/162 通过；随后补充旧 v1 对象重建验证，相关 13/13 通过，去重后共覆盖 163 个测试方法。真实 E2E 11 次服务启动、142 个请求均符合预期：92 个成功请求、50 个预期 HTTP 400；104 个混淆/原生配对结果一致，208 次完整 248320 位位图比较一致。未提交阶段 commit，未推送远端。

Word审阅版：[T04-A长度解耦实现与验证报告](design/混淆字节约束解码_方案3_T04A长度解耦实现与验证报告.docx)。

本项消除的是部署元数据和启动契约对 512 的固定绑定。原有混淆 `encode()` 本来就没有 512 Token 的硬截断：未请求截断时，它会返回完整 ID 序列。本次不改变字节双射、BPE 合并规则、Token ID 或 Grammar 转译算法；同一混淆 tokenizer 目录可以由上下文长度为 512、2048、8192 的服务加载，长度准入和生成预算继续由固定版本 vLLM 处理。

本项沿用 `demo/scheme3` 的 T03 检查点 `4b9b8076148c94ece0597e9fd2d6f3607739e932`，不使用方案 3.1 产物。T04-A 新增运行逻辑全部位于独立 `mixed_tokenizer` 模块，不新增 vLLM 或 XGrammar vendor 修改；运行时继续使用此前审阅的 T03 vendor 补丁。

## S1：各层长度职责与最小修改

| 层次 | 配置及责任 | 本项处理 |
| --- | --- | --- |
| 混淆分词资产 | `mixed_tokenizer.json` 保存混淆词表、merge、控制 ID 和 profile 绑定。 | 不接收服务长度参数；原始文件字节保持不变。 |
| tokenizer 部署包装 | `tokenizer.json` 提供输出载体解码，`tokenizer_config.json` 提供加载配置，`deployment.json` 校验文件绑定。 | 新格式 v2 省略 `model_max_length`；旧 v1 只读兼容。 |
| tokenizer 加载对象 | 解析完整 envelope、得到 ID；按调用方显式参数截断 ID。 | 不把某个服务的长度写入共享对象。v2 使用 Transformers 标准的未指定长度元数据。 |
| 模型能力 | 模型 `config.json.max_position_embeddings`。 | 随机小模型可单独构建为 8192；默认仍为 512，不能超出固定原始模型配置的声明范围。 |
| 服务资源 | `max_model_len`、`max_num_batched_tokens`、`max_num_seqs`。 | 分别配置；启动覆盖仅改变本次进程参数，不重写 tokenizer、模型或 launch 文件。 |
| 输入资源边界 | envelope 最大 4 MiB，含 JSON/base64 传输开销。 | 保持独立；它不是模型上下文长度，也不是可接受的 Token 数。 |

Transformers 的“未指定长度”属性是接口元数据，不能解读为模型有无限上下文。服务仍受模型能力、`max_model_len`、原生逐请求校验及资源预算约束。另一方面，制品不绑定服务长度，也不表示无限大小输入：4 MiB 解析上限继续生效。

| 模块与接口 | 修改目的和范围 | 不修改时的具体问题；修改后的一致性依据 |
| --- | --- | --- |
| `deployment.py`：`build_tokenizer_deployment(artifact, output)`、`load_deployment()` | 生成 `mixed-vllm-deployment-v2`；配置中不写入 512；加载显式支持 v1/v2。接口不增加长度参数。 | 原包装固定声明 512，容易被部署流程误当成 tokenizer 能力或要求随服务长度重建。v2 去掉该声明，仍校验精确字段、文件摘要和 profile；底层分词资产没有变化。 |
| `vllm_tokenizer.py`：`MixedVllmTokenizer.__init__()`、`encode()` | v1 按原配置保留 512 元数据；v2 省略该字段。`encode()` 严格校验显式参数；要求 `truncation=True` 同时提供非负整数 `max_length`。 | 旧加载校验只接受带 512 的配置，会拒绝新包装。新旧格式分别校验，避免兼容逻辑变成“接受任意长度字段”。若显式截断不带长度时回退到对象元数据，v1 的 512 或 v2 的未指定值可能参与决策；现在明确拒绝该模糊调用。原生 vLLM 请求截断时会给出长度，因此其合法路径不受影响。 |
| `tiny_model.py`：`make_config()`、`build_tiny_model()`、`verify_tiny_model()` | 新增 `max_position_embeddings` 构建参数及 v2 manifest 绑定；默认 512，测试使用 8192；旧 v1 模型按原 512 配置验证。 | 原模型本身只声明 512，单改服务参数无法验证 2048/8192 服务。本模型采用 RoPE，无随上下文长度扩张的可训练位置表；只改位置配置，不改张量形状或随机数调用顺序。仍以实际权重 SHA 相同为验收依据。 |
| `service.py`：`build_service_bundle()`、`service_command()`、CLI `build/serve` | 服务包装升级 v2，增加独立 batch Token 预算；构建和启动可指定上述三个资源参数；v1 原启动配置仍可加载。 | 原契约把上下文、batch 预算都锁为 512，只改 tokenizer 仍无法起长上下文服务。新逻辑先校验存储配置，再校验覆盖值；context 不得超过模型上限。覆盖仅产生 argv，保持资产及原生请求处理一致。 |

服务参数必须是正整数，`bool` 不作为整数接受；`max_model_len` 不能超过模型位置上限，`max_num_batched_tokens` 至少覆盖 `max_num_seqs`。batch Token 预算可以小于单请求上下文，例如模型上限 8192、服务上下文 8192、每批 512 Token、并发上限 4；原生 chunked prefill 可以分批处理长 prompt。这里不新增“输入长度＋请求输出长度超过 L 就拒绝”的自定义规则。

旧制品兼容是按版本读取，不是原地迁移。v1 tokenizer 必须仍包含原值 `model_max_length=512`；v2 必须不包含该字段。改 v1 的值、删除 v1 字段、向 v2 添加字段或伪造未知版本均应拒绝，即使调用方同步改了包装摘要。历史 v1 模型、launch、tokenizer 及 Grammar 文件均不得手工改写。

## S1：原生调用过程与两个容易混淆的边界

固定源码中的路径如下。以下名称对应实际函数，不额外建立平行的长度检查器。

```text
服务启动：ModelConfig.max_model_len = L
  └─ tokenizers/registry.py: cached_tokenizer_from_config()
       加载 tokenizer；此处不把 L 写入 tokenizer 对象

/v1/completions 请求
  └─ CompletionRequest.build_tok_params()
       max_total_tokens = L
  └─ BaseRenderer 的原生分词流程
       TokenizeParams.get_encode_kwargs()
       MixedVllmTokenizer.encode(envelope, 显式截断参数)
         解析完整 envelope → 混淆 BPE → 必要时截断 ID
       TokenizeParams.apply_post_tokenization()
         原生截断/填充/ID 长度检查
  └─ serving / get_max_tokens()
       原生剩余输出预算 → 调度/采样/终止
```

第一处边界是原生 `L+1` 检查。即使 HTTP 请求没有显式要求裁短 prompt，vLLM 仍可能调用 `encode(truncation=True, max_length=L+1)`，然后由 `_token_len_check()` 判断是否超过 L。例如服务 L=512、实际输入 1000 个 ID，适配器按原生参数返回 513 个 ID，原生检查据此拒绝；不能静默裁为 512 后接受。输入 JSON/base64 envelope 必须先完整解析，不能按字符长度裁断 envelope。现有 `max_chars_per_token` 与独立 4 MiB 上限配合，保留这一过程。

第二处边界是输出预算。L=512、输入 500、请求 `max_tokens=32` 时，原生 `get_max_tokens()` 得到剩余预算 12，不能由混淆模块提前以 `500+32>512` 拒绝。输入恰为 512 时，分词后输入长度检查可通过，但可生成预算为 0；最终 HTTP 是否拒绝，由后续原生流程决定。E2E 同时运行原生服务作对照，并核对 HTTP 状态及错误内容。请求本身的 `max_tokens>L` 还可能触发原生参数检查，不能把它与“输入占满剩余预算”混成同一种规则。

## S2：长度独立与兼容性论证

设 `T(x)` 为原始文本经过固定原 tokenizer 的 ID 序列；`Fπ(x)` 为现有可信前端生成的混淆输入 envelope，其中保留批准的分段和控制 ID 协议；`Eπ` 为混淆适配器的完整编码。沿用已确认的 T01/T03 前提，有：

```text
Eπ(Fπ(x)) = T(x)
```

两侧的分词计算均不读取服务长度 L。本项不修改字节双射、分段协议、词表 ID、merge 排序、特殊 ID 或输出字节映射，因此该等式不因 L=512、2048、8192 或其他合法服务长度改变。直接编码 8193 个 ID 的输入可以成功，而 L=8192 的服务仍须拒绝该请求；两个结果并不冲突。

设 `S(side,m)` 是明确的 ID 前缀或后缀截断函数，`m=0` 时结果为空。显式截断有：

```text
S(side,m)(Eπ(Fπ(x))) = S(side,m)(T(x))
```

该等式要求两侧使用相同 ID 侧和长度，且先通过完整 envelope 校验。4 MiB 之外的输入即使请求截断为 0 仍拒绝；截断不能绕过传输解析边界。没有显式截断时保持完整 ID 序列，不从 v1 的 512 元数据或 v2 的未指定长度值推导默认裁切。

共享对象成立还要求：服务 L 只保存在各自 `ModelConfig` / `TokenizeParams` 中；加载及请求处理不修改共享 tokenizer 的 `model_max_length`、profile 或默认截断侧。测试用同一 tokenizer 对象交替处理两个 Renderer 的请求：约 1000 个 ID 在 L=512 拒绝，在 L=8192 接受，再次调用结果不变。deepcopy、pickle 和真实 spawn 只从同一已校验目录恢复对象身份及截断侧，不引入服务 L。

对 Grammar 的影响限于部署包装版本。底层 `mixed_tokenizer.json`、profile、TokenizerInfo 布局及 Token ID 不变；旧 Grammar/Plan 的绑定不依赖新包装中移除的 512。因此无需因服务长度重新转译 Grammar 或重建离线句柄。对同一合法已接受 ID 历史 `h`，沿用 T03 条件下有：

```text
Mπ(h; L1) = Mπ(h; L2) = Mnative(h)
```

其中 M 是 GrammarMatcher 的下一 Token 位图；L 不参与文法状态转移。服务可能因不同剩余长度提前结束请求，这是服务层终止差异，不是文法位图差异。本项用旧句柄实际导入和真实采样历史的完整位图回放验证这一条件；不同长度请求自然走出的不同历史，不能直接当作相同历史比较。

本论证不扩大原有 Grammar 支持域，不撤销 F13/F14/F15 等既有门禁，也不证明随机模型的语言质量或长上下文精度。

## S3：LT01–11 与实际测试入口

| 编号 | 测试内容、预期结果 | 代码与证据入口 |
| --- | --- | --- |
| LT01 | 构建 API 无长度参数；v2 配置无 `model_max_length`；底层分词文件与历史资产逐字节一致；相同输入重复构建一致。 | `tests/test_task04_tokenizer_length.py` 中两个 `test_LT01_*`。 |
| LT02 | 同一目录和对象分别用于 L=512/2048/8192；输入 ID 相同，文件及公开未指定长度属性不变。 | `test_LT02_*`；`tests/test_service.py` 的命令覆盖测试；E2E 六个 v2 混淆服务。 |
| LT03 | 未请求截断时，v1/v2 都完整返回 513、2049、8193 个 ID；逐 ID 等于原 tokenizer。 | `test_LT03_*`，P4/P6 完整词表。 |
| LT04 | L−1、L、L+1 输入经过真实 `CompletionRequest`、`TokenizeParams`、Renderer；保留 `L+1` 拒绝分支。 | `test_LT04_*`；E2E `clamp_one`、`no_output_space`、`over_context_one/many`。 |
| LT05 | 输出预算由原生计算；L=512、输入500、请求32 得12。无生成余量和非法输出预算分别核对原生 HTTP 行为。 | `test_LT05_*`；E2E `clamp_one/two`、`no_output_space`、`over_output_budget`。 |
| LT06 | 同一对象交替服务两个 Renderer；1000-ID 输入短上下文拒绝、长上下文接受，无状态串扰。 | `test_LT06_*`；E2E `cross_512`、`cross_1000`。 |
| LT07 | 显式左右 ID 截断、0、超实际长度、关闭截断；负数、布尔、非整数、要求截断但未给长度等按契约拒绝。 | `test_LT07_*`；不据此开放新的 HTTP 截断接口。 |
| LT08 | 真实 4 MiB−1、4 MiB envelope 可解析，4 MiB+1 拒绝；截断到0也不能绕过上限。 | `test_LT08_*`；用 JSON 尾部空白构造字节边界，避免把该测试误写为百万 Token 性能测试。 |
| LT09 | v1 只读兼容；v2 精确字段校验，坏版本/配置拒绝；旧 Grammar/profile 在新包装下可用。 | 两个 `test_LT09_*`；服务及小模型 v1 验证；E2E `legacy_v1` 与 `old_F01/F05/F07`。 |
| LT10 | v1/v2 的 deepcopy、pickle、spawn 保留 ID、profile、截断侧和各自长度元数据；历史文件不改写；真实服务重新启动可复现。 | 两个 `test_LT10_*`；E2E `restart`。 |
| LT11 | 复用旧 Grammar，在不同服务 L 下对真实采样的同一 ID 历史同时推进原生与混淆 Matcher；完整位图、accept、完成/终止及输出后的下一位图一致。 | E2E `ReplayOracle.replay()`；每个检查点实际比较 248320 位，日志只保存摘要及检查点信息。 |

`tests/test_task04_tokenizer_length.py` 调用的是固定源码里的真实 Renderer/请求参数方法，但使用轻量配置对象，不加载模型或 HTTP 服务。真实 E2E 则启动实际模型、sampler 和 HTTP 服务；两层证据分开记录，不能互相代替。

E2E 已完成 11 次顺序启动：原生参考 3 次；P4/P6 × 三种上下文的 v2 混淆服务 6 次；旧 v1 tokenizer 配合新的 8192 模型服务 1 次；同一 v2 服务冷重启 1 次。旧 v1 launch 的 512 兼容另由单元测试验证，不能把“v1 tokenizer＋v2 launch”误称为旧 512 模型自然具备 8192 能力。

服务矩阵保持相同权重文件与模型配置，P4/P6 各自复用固定 tokenizer 目录。输入提交原文或完整混淆 envelope，不预先提交 prompt ID。检查真实引擎输入 ID、输出 ID、还原字节、完成原因及原生拒绝结果；无约束案例使用 `ignore_eos` 固定短生成预算，约束案例不以该开关绕过 Grammar 结束语义。8192 服务额外包含 3500-ID 输入与短输出，不能据此宣称完成 1000 步 decode。

## 复现环境与命令

本指南复用当前已安装的 T03 CPU 环境及冻结测试资产，不重新构建第三方依赖。vLLM 基线为 `5df63a7203cdb9328d824a27b682e77c7b9928be`，包版本为 `0.32.0+cpu`；XGrammar 使用固定源码 `97787376faee5ed8466cfad57c99855e4ce2f6aa` 及已有 T03 补丁，包 metadata 为 `0.2.9.dev0+g97787376f.d20261111`。不可只看历史文档中的 `0.2.8` 标签判断实际加载版本。其余本轮版本为 PyTorch `2.13.0`、Transformers `5.19.0`、tokenizers `0.23.2`；完整环境和实际加载库摘要以 E2E `summary.json` 为准。

```sh
cd /Users/chuwenjie/Documents/ChatGPT/StructuredOutput/prototype
export T04A_ROOT="$PWD"
export T04A_PY="$T04A_ROOT/.venv-t03/bin/python"
export MIXED_TOKENIZER_SOURCE_DIR="$T04A_ROOT/artifacts/handoff-source"
export MIXED_GRAMMAR_TEST_INPUTS="$T04A_ROOT/artifacts/t03/e2e-inputs"
export PYTHONPATH="$T04A_ROOT/src:$T04A_ROOT/tests:$T04A_ROOT/artifacts/t03/vendor/vllm:$T04A_ROOT/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$T04A_ROOT/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
unset PYTHONOPTIMIZE
```

源模型配置和完整 tokenizer 位于 `artifacts/handoff-source`，来自项目固定的 Qwen/Qwen3.8-27B snapshot；此处不读取正式 27B 权重。旧资产由 `artifacts/t03/e2e-inputs/e2e-manifest.json` 定位，manifest 中路径必须指向本机现有冻结资产。禁止运行 Python `-O`。macOS 动态库路径须指向已有 T03 构建产物；runner 会通过实际服务进程的 dyld 加载日志核对，不能只凭 Python 包版本判断。

先执行针对本次改动的分层验证：

```sh
"$T04A_PY" -m unittest -v \
  test_task04_tokenizer_length test_tiny_model test_service
```

完整单元回归命令如下。若缺少冻结资产或本机依赖，必须记录缺失，不把跳过项记成通过。

```sh
"$T04A_PY" -m unittest discover -s tests -p 'test_*.py' -v
```

真实 E2E 必须指定一个**尚不存在的新输出目录**。脚本以 `exist_ok=False` 创建目录，禁止复用失败或完成过的目录来覆盖证据。启动前停止占用本机资源的其他演示服务。

```sh
"$T04A_PY" scripts/run_task04a_e2e.py \
  --manifest "$MIXED_GRAMMAR_TEST_INPUTS/e2e-manifest.json" \
  --output "$T04A_ROOT/artifacts/t04a/reproduction-01"
```

脚本在新目录构建一次 `tiny-8192`，采用历史 manifest 的 seed，并强制核对其权重 SHA 与 T03 一致；再生成 P4/P6 v2 包装，复制使用原有 Grammar profile，复用原 Grammar 文件。输出包括 `inputs.json`、`summary.json`、各服务 `logs/*/server.log`、新模型及服务包装。失败时仍保存已有记录及错误；`status=RUNNING` 或 `FAIL` 不能作为通过证据。

查看关键输出的命令：

```sh
"$T04A_PY" -m json.tool artifacts/t04a/reproduction-01/summary.json
```

重点核对 `same_weights_as_T03`、各服务实际 `max_model_len`、`tokenizer_files_sha256`、`library_load_verified`、`tokenizer_unchanged`、`all_frozen_inputs_unchanged` 及请求记录。`full_mask_comparisons` 统计的是执行过的完整位图比较次数，不是比较摘要字符串的次数。最终必须结合 `status`、预期拒绝记录和完整日志判断。

若仅手工展示服务长度覆盖，可以在上述 E2E 产物上起一个无约束服务。以下三项覆盖只改本次启动参数；把 `--max-model-len` 分别改为 512、2048、8192 时无需重建该 tokenizer 目录。

```sh
"$T04A_PY" -m mixed_tokenizer.service serve \
  --deployment "$T04A_ROOT/artifacts/t04a/reproduction-01/P4/service" \
  --port 8137 \
  --max-model-len 2048 \
  --max-num-batched-tokens 512 \
  --max-num-seqs 4
```

该手工启动只展示配置复用；约束路径与原生对照请使用完整 runner，由其设置 Grammar 目录和原生 structured-output 配置。服务仍通过 `--tokenizer-mode mixed_bytes` 加载混淆目录，HTTP 输入仍须是可信前端生成的 envelope，不能把原始 prompt 文本直接发给混淆 tokenizer。

## 关键案例与实测结果

本轮实际运行证据为 `artifacts/t04a/unit-console.log`、`artifacts/t04a/legacy-roundtrip-console.log` 和 `artifacts/t04a/e2e-run2/summary.json`。归档副本为 [unit-console.log](results/task04a/unit-console.log)、[legacy-roundtrip-console.log](results/task04a/legacy-roundtrip-console.log) 和 [e2e-summary.json](results/task04a/e2e-summary.json)；审阅入口及证据绑定见 [review-manifest.json](results/task04a/review-manifest.json)。以下结果来自日志及 JSON，不以代码审阅替代运行验证。

| 关键案例 | 如何测 | 预期 | 实际与证据 |
| --- | --- | --- | --- |
| 无 512 隐式裁切 | `test_LT03_*` 对 P4/P6、v1/v2 直接编码 513/2049/8193-ID 文本。 | 返回完整 ID，逐 ID 等于原 tokenizer。 | PASS，三个长度均完整返回；见单元日志。 |
| 同一目录复用三种 L | `test_LT02_*`、命令覆盖测试及 E2E 服务元数据。 | tokenizer 路径/资产摘要不变；服务实际 L 分别为512/2048/8192。 | PASS，六个 v2 混淆服务实际 L 正确，各 profile 目录未变化。 |
| 超长不被静默接受 | `test_LT04_*`，以及 E2E `over_context_one/many`。 | 原生 L+1 路径保留；原生与混淆均按同一 HTTP 结果拒绝。 | PASS，全部对应请求为预期400，错误内容与原生配对一致。 |
| 输出预算夹紧 | `test_LT05_*`；E2E 输入 L−1/L−2、请求8 Token。 | 单元剩余预算符合原生；真实输出分别为1/2 Token。 | PASS，分别输出1/2 Token、`finish_reason=length`；输入恰为L的请求最终400。 |
| 同权重 8192 模型 | `test_tiny_model` 与 runner `prepare()`。 | 仅位置配置和绑定 manifest 改变；权重 SHA、形状、词表 ID 不变。 | PASS，完整 SHA 及尺寸见下表。 |
| 旧句柄与新包装 | E2E `old_F01/F05/F07`，含3500-ID输入。 | 不重建旧 Grammar；完整位图及状态一致，还原结果等于原生。 | PASS，38个约束请求全部完成并终止；共208次完整位图比较，包含实际输出和适用时输出后的下一状态。 |
| 独立资源边界 | `test_LT08_*`。 | 4 MiB 边界可解析、超界拒绝；截断到0仍不能绕过。 | PASS，实际边界值验证见单元日志。 |
| 重建与冷重启 | `test_LT10_*`、E2E `legacy_v1` / `restart`。 | 身份、ID 和适用版本元数据保持；冻结文件不变。 | PASS，v1/v2对象重建通过；旧v1和冷重启各10成功＋4预期拒绝。 |
| 全量回归及真实服务汇总 | 完整 unittest discovery；11次服务启动矩阵。 | 无未解释失败；预期拒绝单列，所有必需服务完成。 | PASS，163个去重单元测试方法；142请求、104混淆/原生配对，详见下表。 |

| 证据层次 | 本轮测量结果 | 口径 |
| --- | --- | --- |
| 完整单元回归 | 162/162，通过；256.452秒。 | `unit-console.log`；无跳过或失败。 |
| 旧 v1 重建补充 | 13/13，通过；58.480秒。 | `legacy-roundtrip-console.log`；其中12个方法与完整回归重复，新增1个，不能相加声称175个不同方法。生产代码未在两轮间再次修改。 |
| 原生服务 | 3次启动，24成功＋14预期400。 | 三个上下文长度的对照，共38请求。 |
| v2 混淆服务 | 6次启动，48成功＋28预期400。 | P4/P6各三种上下文，共76请求。 |
| v1 tokenizer 兼容服务 | 1次启动，10成功＋4预期400。 | 新8192模型和v2 launch，加载旧v1 tokenizer，共14请求。 |
| v2 冷重启 | 1次启动，10成功＋4预期400。 | 同一P4 tokenizer目录重新起服，共14请求。 |
| 全位图与资产 | 208次完整248320位比较一致；历史资产及本轮冻结源码摘要均未改变。 | 比较对象是位图每个word；摘要仅用于记录。11个服务均核对实际XGrammar动态库加载。 |
| 小模型 | 15,903,904个参数；张量63,615,616字节；权重文件63,617,096字节。 | 模型位置上限8192，权重与旧512模型逐文件SHA一致。 |

50 个 HTTP 400 均属于预先定义的拒绝案例；混淆侧的状态与错误内容均与对应原生请求一致，不属于运行失败。38 个约束请求在本轮短输出预算内全部达到 Grammar 完成及终止状态；该结果不替代后续一般 FSM 长循环与 1000 步 decode 验证。

权重 SHA-256：`160210b9333bd9c516c3d3828fcdb20f95889cf5b583260d53b722072f12a50c`。实际服务加载的既有 XGrammar 动态库 SHA-256：`853d473de84263522d4105d5e8d5427b40a41f87c58c0cd86de6342c65ddfd28`。

首次 `e2e-run1` 因执行沙箱限制本地端口绑定未完成，不计为产品功能失败或通过；在获准绑定本地端口后，使用全新 `e2e-run2` 目录完整运行并通过。两次目录分开保存，不能合并部分记录充当一次完整验证。

本项测试上限是本机 CPU、FP32、eager、固定随机一层 full-attention 模型与真实同步 vLLM 服务。没有异步推理实测、MTP 实测、27B 正式权重实测、910B/910B3 设备实测，也没有真实 1000 步 decode 实测；这些不因 8192 配置加载成功而自动成立。3500-ID 长输入只配短输出，用于检查长度准入、分批 prefill 和还原路径。性能记录仅作本机诊断，不用于判断最终平均 TTFT<3秒或边云吞吐劣化<5%。

T04-A 结果经用户检查通过后，才提交阶段 commit 并记录 hash、推进下一项；本项不授权进入 T04-B、MTP 或边云开发。
