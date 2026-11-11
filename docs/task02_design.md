# 方案3 子任务2集中式集成设计与验收

状态：2026-11-11实现及验证完成，等待用户检查。66项分段与回归测试通过，12组真实vLLM端到端验收通过；T02未commit，T03未开始。T01 检查点为 `fc1e3b4e463709d2fc26c3a7e3ae93d46d891c41`，tag `demo-t01-tokenizer`。

## 验证目标与分层

T02 保留目标 Qwen3.8-27B 的完整 tokenizer、词表、merge、added token 和控制配置，验证完整文本输入的 ID 一致性。端到端推理使用固定随机权重的小模型，由真实 vLLM 0.32.0 服务执行。它不承担模型质量、性能或 27B 全架构验证。27B 正式权重及四卡 910B3 验证移到 T04，MTP 仍按 T05/T06 推进。

A 层使用真实前处理、加载器、分词和输出模块，构造可控边界与异常。B 层从未启动状态启动 vLLM，以完整文本输入经可信前端生成混淆分段，走原生 HTTP completion、renderer、tokenizer、scheduler、model runner、采样和输出路径。模型执行和采样不能被 mock，不能由客户端预计算普通文本 IDs 再走 TokensPrompt 替代。

## 最小模型

使用原生 `Qwen3_5ForCausalLM` 的一个 full-attention block，单独生成 `qwen3_5_text` 测试配置。hidden_size=32、head_dim=32、Q/KV heads=1、MLP=64、最大上下文512、FP32；保留原词表宽度248320、完整真实词项及243个padding槽，embedding/head不共享。保留Q/K norm、attention output gate、RMSNorm及SiLU MLP；RoPE保持quarter-head比例，mrope_section相应缩到[2,1,1]。

该配置只保留27B中的full-attention子路径，没有Gated DeltaNet、视觉塔或MTP层。权重一次性固定随机生成，原生和混淆测试复用同一文件，并核验SHA；仅记录seed不足以证明两次权重相同。参数量15,903,904，safetensors文件63,617,096字节。权重SHA为`160210b9333bd9c516c3d3828fcdb20f95889cf5b583260d53b722072f12a50c`。HF严格加载和CPU前向通过不替代vLLM服务证据。

## 逻辑模块与数据边界

| 模块 | 入口与职责 | 数据范围 |
|---|---|---|
| `frontend.py` | `TrustedFrontend.prepare_text/prepare_chat` | 原文本、原前处理配置、置换表，只在可信入口使用；不运行原BPE |
| `transport.py` | `encode_envelope`、`bytes_to_carrier/carrier_to_bytes` | 规范混淆字节段、显式added ID及无损输出载体 |
| `runtime.py` | 段内BPE、原ID查混淆bytes | T01算法继续使用；新增只读词表和special/added身份供适配 |
| `deployment.py` | `build_tokenizer_deployment/load_deployment` | 离线生成服务实际加载的混淆制品和解码tokenizer，校验后解析同一缓冲区 |
| `vllm_tokenizer.py` | `MixedVllmTokenizer.from_pretrained/encode/__call__` | vLLM加载混淆tokenizer；输入执行BPE，输出使用原生Rust解码流 |
| `vllm_renderer.py` | `MixedRenderer` | 沿用BaseRenderer处理流程，拒绝普通prompt ID绕过及多模态输入 |
| `vllm_plugin.py` | `register` | 通过general_plugins注册tokenizer/renderer，模式名mixed_bytes |
| `service_guard.py` | `MixedRequestGuard` | 通过原生middleware入口拒绝尚未适配的API参数，不改采样算法 |
| `tiny_model.py` | 最小模型构造和校验 | 一次生成固定权重及独立测试配置 |
| `service.py` | 部署目录生成及启动 | 仅运行资产进入服务目录；原tokenizer及置换表保留在可信目录 |
| `client.py` | `TrustedInferenceClient.generate`及命令行入口 | 同机可信入口与出口，发混淆封装、接载体、增量还原 |

业务集成不修改vLLM调度器、模型forward或XGrammar。本项不执行Grammar编译；后端编译适配属于T03。实际环境的平台修复须单列源码差异、原因和覆盖范围，并同时用于原生与混淆两路。

## 离线与在线流程

离线：固定27B源资产 → T01混淆BPE制品；固定测试模型 → 一份权重文件；两者 → 服务部署目录。目录包含 `model/config.json`、`generation_config.json`、权重、`tokenizer/mixed_tokenizer.json`、混淆解码用 `tokenizer.json`、`tokenizer_config.json`、`deployment.json`及`launch.json`。服务目录不复制原词表、原模板或置换表。

在线输入：完整文本或text-only chat → 可信原模板/added识别/NFC/native预切分 → 逐段字节置换 → `mixed-input-v1:` JSON字符串 → 标准completion prompt字段 → 服务加载的混淆tokenizer → 原ID → 原生推理。

在线输出：采样原ID → 原生DecodeStream查混淆token bytes的Unicode载体 → 标准HTTP/SSE → 可信载体还原成混淆bytes → 逆置换 → 增量UTF-8。集中式全部部署于同一主机；可信入口/出口保留独立接口，为后续迁移边侧提供边界，本项不开发边云协议。

## 输入封装和输出载体

输入封装含 `format`、`profile_id`、`artifact_sha256`、`segments`。ordinary段只携带base64混淆bytes；added段只携带已识别added ID。普通文本不能携带预先计算的ID。段序和边界保留，服务逐段BPE后拼接ID序列。

输出采用字符U+E000+b表示一个混淆字节b。它是公开、固定的无损字符串载体，不是置换表，不承担保密性。字节不直接当UTF-8解释，防止不可逆replacement。离线解码tokenizer使用WordLevel词表加Fuse decoder；该WordLevel只供输出查表，输入的encode及__call__均重载为混淆BPE。

Rust解码词表的padding槽使用载体范围之外的错误标记，可信出口拒绝，防止原生解码器把未知ID静默吞为空串。T01 raw lookup仍直接拒绝padding。该错误标记不是合法token bytes；T03必须从T01真实词表和原生分类契约构建TokenizerInfo，不能把解码辅助词表冒充文法词表。

## 一致性所需修改及具体反例

1. 可信预切分必须保持原边界。若原输入切成[a]、[b]而服务拼接为[ab]，BPE可能由两个ID变成一个ID。输入封装逐段编码，避免跨段merge。
2. added识别在原文本上完成。`<|im_end|>`必须保持added ID，而其混淆字节不再能被原字符串匹配器识别。可信端显式发送added事件，服务校验身份，不猜词面。
3. 输出字节不能直接UTF-8解码。置换后原中文字节可能变为FF，replacement后不能逆映射。256字符载体使每个混淆字节均可无损经过str和SSE。
4. 解码不能用默认WordLevel空格拼接。连续两个token若插入ASCII空格，该空格不在混淆载体内，逆映射后会多字节。Fuse仅拼接已有载体字符；added内容也全部使用载体。
5. 不改变special和停止角色。12个special=false的added不能被默认skip_special过滤；tokenizer EOS、model EOS与generation EOS按原角色分别保存。两路用同一skip_special参数比较。
6. 服务的字符长度预裁剪不能裁剪JSON封装。封装长度包含base64和边界，不能当原文本长度。适配器提供保守长度上界，输入另有限额，模型长度仍按BPE后的真实IDs检查。
7. 必须关闭未适配入口。裸prompt IDs会绕过混淆tokenizer；文本stop涉及UTF-8 replacement及跨token语义，尚无完整一致性验证。T02拒绝上述推理输入及文本stop，仅开放数字停止ID；Grammar和多模态也明确拒绝。
8. 原生/混淆必须复用权重。两次各自随机初始化即使输入IDs相同，也会输出不同结果；共享权重文件和SHA排除此混淆因素。
9. 部署摘要校验不能替代语义核验。例如误改EOS配置后重新计算文件摘要，摘要可以自洽，但停止角色已经错误。加载器同时核验全部ID到载体的映射、Fuse decoder、预处理为空、added/special集合以及profile和控制角色；错误制品不退回普通HF加载器。

## 服务启动配置字段

| 输入资产或字段 | 本项处理 | 实际消费者 |
|---|---|---|
| `model/config.json` | 单独测试模型配置；两路逐字节相同，vocab_size=248320，architecture=Qwen3_5ForCausalLM | 原生模型配置与model runner |
| `model/generation_config.json` | 从目标资产保留BOS、EOS、pad数字ID及角色；两路逐字节相同 | 原生采样参数和停止集合 |
| `tokenizer/tokenizer_config.json` | class=MixedVllmTokenizer；profile、输入/输出协议；EOS=248046，BOS/pad=248044 | mixed_bytes专用加载器 |
| `tokenizer/tokenizer.json` | 离线输出查表用WordLevel加Fuse，ID不变，21个special和12个非special added标志保留 | 原生Rust DecodeStream |
| `tokenizer/mixed_tokenizer.json` | T01混淆BPE权威制品，加载后提供普通段分词和真实ID字节查表 | MixedVllmTokenizer输入路径 |
| `deployment.json` | profile、制品摘要、各文件摘要；读取后校验同一缓冲区 | load_deployment |
| `launch.json` | 固定本地模型/词表路径、mixed_bytes模式、FP32、512上下文、4并发；模型文件摘要 | service_command |
| 可信原配置及私有置换表 | 独立于服务部署目录，仅入口模板/前处理与出口还原读取 | TrustedFrontend和TrustedOutputDecoder |

generation EOS=[248046,248044]，tokenizer EOS=248046，model EOS=248044。三个来源保持分开，不将special集合当作停止集合。正式27B部署的模型配置保留原结构；上述缩小结构仅属于T02测试模型。

## UTF8结束边界的验收口径

Token ID保持不变；混淆字节经逆置换后必须与原始raw bytes完全一致。完整最终文本与原tokenizer的全量decode一致。原生DecodeStream在最后一个token仅含不完整UTF8前缀时，可能不显示该前缀；例如单字节C3的全量decode为替换字符，但原生流式帧为空。Demo保留C3对应的混淆字节，可信出口finish时显示替换字符，不删除字节以伪造原生显示结果。

只允许经增量UTF8状态证明的上述差异：结束时必须存在未完成字节，原生文本必须等于已完整提交的文本，flush必须等于全量decode。其他差异仍判失败。该边界由预设ID分段测试稳定触发；随机模型是否自然生成该边界另据真实报告记录。

## 验收条件

- A1：完整27B资产绑定；完整文本/chat prompt ID与原native tokenizer逐项相同，包含NFC、中文、emoji、33个added及段边界；证明可信前处理没有调用原BPE预先计算普通IDs。
- A2：服务加载器读取实际离线目录，缺失文件、摘要/profile错配失败；所有原ID与输出载体对应，padding显式拒绝。
- A3：真实native DecodeStream及vLLM输出处理覆盖prompt priming、skip_special开关、added邻接、跨token字节和停止ID；被替代的模块需逐项标注。
- B1：两个新进程分别冷启动原生/混淆vLLM，加载同一权重SHA；保留完整启动命令、版本、日志和健康检查。
- B2：完整请求通过原生completion处理路径，记录prompt IDs和采样输出IDs，逐项比较；模型执行/采样不是mock。低并发、短输入和短输出即可，不计算性能达标。
- B3：混淆响应全为载体字节且可还原；流式/非流式、批请求与停止行为对齐；拒绝裸ID、原文输入、错profile及未适配能力。
- B4：交付代码逻辑、配置逐字段差异、测试机器可读报告、复现命令与限制清单；用户检查通过后才创建T02 commit。

## 仍需后续验证的范围

T02不验证27B训练权重、Gated DeltaNet混合层、视觉/音频、多模态控制、thinking正文切换、工具解析、Grammar、MTP、异步NPU执行或边云。固定版本CPU平台在`vllm/platforms/cpu.py`中将async_scheduling设为False；本次没有启用异步调度，不能将CPU证据外推到910B3。

## 原生CPU平台问题与独立修复

真实服务验收先在未启用混淆插件的原生基线上失败。固定vLLM 0.32.0的slot mapping kernel已使用13个参数，而CPU fallback仍保留旧的15参数签名；KernelOverride按位置转发后，把slot_mapping Tensor传给block_size，首次Prefill触发“Boolean value of Tensor with more than one value is ambiguous”。这不是混淆tokenizer造成的差异。

最小修复仅修改上游`vllm/utils/cpu_triton_utils.py`中的`_compute_slot_mapping_kernel_impl`：对齐当前13个参数的名称与顺序，按KV_CACHE_BLOCK_SIZE调用已有C++算子，并按原kernel规则将未使用尾槽填为PAD_ID。补丁保存在`patches/vllm-0.32.0-cpu-slot-mapping.patch`；两路服务使用同一补丁。不改C++、scheduler、sampler、模型forward或XGrammar。

例：block_size=16，逻辑块0映射到物理块7，位置15应得到槽位7×16+15=127；下一个逻辑块映射到物理块9，位置16应得到144。修复前参数错位，算子无法正确执行；修复后名称绑定消除错位，保留原C++计算。批次只用5个槽而缓冲有8个时，剩余3槽必须为-1，不能保留上次的99999等旧值。

独立回归使用真实ComputeSlotMappingKernel、KernelOverride及已编译CPU算子，覆盖两个请求跨块、KV块16和32、尾部padding、单token Decode、空批，以及CPU不支持的context parallel仍拒绝。修复前4项测试失败，修复后4项全部通过。此平台补丁不代表910B3需要相同改动，T04仍须核对目标设备自己的适配路径。

等价结论限定原生调用的CP world=1、rank=0、合法非负位置和query边界、连续token/slot轴；block table的实际行stride由C++读取。此时原kernel的位置公式化简为block_table[p//B]×B+p%B，正是既有C++算子的计算；尾部fill补齐其padding行为。不扩展到任意非法张量或其他CP配置。

## 最终验收结果

| 验收层 | 结果 | 主要证据 |
|---|---|---|
| A层加T01回归 | 66项全部通过，0失败、0错误、0跳过 | docs/task02_segmented_results.json |
| B层真实服务 | 12组全部通过，包含HTTP批、SSE、并发、EOS及special分支 | docs/task02_e2e_results.json |
| 完整ID对照 | 2431次完整文本对照及3组chat；普通文本由服务混淆BPE分词 | 前端差分与服务返回的prompt_token_ids |
| 真实模型对照 | 4个主样例各生成12个ID，两路逐ID一致；混淆字节可还原 | 主样例与采样控制分支的逐ID记录 |
| 直接加载制品 | API进程和EngineCore记录相同profile、artifact摘要和本地路径 | 最终mixed.log |
| 后续门禁 | T02未commit，T03未开始 | docs/CHECKPOINTS.md及阶段提交记录 |

当前验证是功能一致性验证，不代表生成质量、目标设备TTFT或吞吐达标。原生和混淆运行使用相同CPU平台补丁、相同权重及配置；未加载27B正式权重。
