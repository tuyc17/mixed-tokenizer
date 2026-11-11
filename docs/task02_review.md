# T02 审阅摘要

**实现及验证完成，等待用户检查。最终66项分段与回归测试通过，12组真实vLLM端到端验收通过。T02尚未commit，T03未开始。**

基线为 T01 commit `fc1e3b4e463709d2fc26c3a7e3ae93d46d891c41`，tag `demo-t01-tokenizer`。T01 已验证离线字节双射、混淆词表及段内 BPE；T02 将完整文本前处理、服务加载、分词入口和输出还原接入集中式部署。固定引擎为 vLLM v0.32.0，源码 commit `5df63a7203cdb9328d824a27b682e77c7b9928be`。

## 本轮交付及真实执行边界

T02 使用 `vllm.general_plugins` 注册 `mixed_bytes` tokenizer 和 renderer，通过原生 `--middleware` 接口限制请求能力。当前适配代码不修改 vLLM scheduler、模型 forward、采样算法或 XGrammar。本机CPU另需一处独立的原生参数适配修复，见`patches/vllm-0.32.0-cpu-slot-mapping.patch`及设计中的反例；两路使用同一补丁。

输入链路：完整文本或受限 text-only chat → 可信前端执行原模板、added 识别、NFC 和原生预切分 → 每段字节置换 → 标准 completion 的字符串 `prompt` → `MixedRenderer` → 原生 `BaseRenderer._tokenize_prompt` → `MixedVllmTokenizer.__call__` → 混淆 BPE → 原始 ID → 原生模型与采样路径。

输出链路：原始 ID → 原生 `FastIncrementalDetokenizer` / `DecodeStream` → 混淆字节载体 → HTTP 或 SSE → 可信出口还原混淆 bytes → 逆置换 → 增量 UTF-8。

可信前端不执行原 BPE，不预计算普通文本 ID。输入封装中的数字 ID 仅用于已经识别的 added token；服务再次检查其 added 身份。裸 ID prompt 和 embedding 入口被拒绝。

服务目录只放模型配置、固定权重和混淆 tokenizer 制品；原 tokenizer、原模板和置换表留在可信目录。当前为同机集中式演示，目录拆分不等于进程权限隔离，也不构成对恶意服务方的保密保证。隐私目标仍为“常规服务链路不呈现明文”。

## 一致性修改及对应反例

| 修改 | 若省略，会发生什么 |
|---|---|
| 保留预切分边界，逐段执行 BPE | 原先 `[a]、[b]` 两段若被拼成 `[ab]`，可能发生新增 merge，改变 ID。 |
| 先在原文上识别 added，再处理普通文本 | `<\|im_end\|>` 混淆后无法再由原词面匹配器识别，可能变成普通 BPE ID。 |
| 使用固定字符 `U+E000+b` 携带混淆字节 `b` | 任意混淆 bytes 直接按 UTF-8 解码会产生 replacement，无法逆置换。该字符载体是公开协议，不是密钥。 |
| 解码词表使用 Fuse；输入重载为混淆 BPE | 默认字符串拼接可能插入空格；误用输出 WordLevel 做输入分词会丢失 BPE 语义。 |
| 保留全部 added 的 special 标志及不同 EOS 角色 | 33 个 added 中有 12 个 `special=false`；全部当 special 会误删输出。tokenizer EOS、模型 EOS、生成 EOS 不能合并为一个配置。 |
| padding ID 使用非法载体哨兵，可信出口显式拒绝 | 243 个无词项槽若被解码器吞成空串，会掩盖非法输出；不能通过删除模型行解决。 |
| 输入封装有独立限额，实际模型长度按分词后的 ID 检查 | 按原文字符比例裁剪 base64/JSON 封装会破坏语法和段边界。 |
| 加载时核验文件摘要、profile、全部 ID→载体、Fuse、处理器及角色 | 仅校验词表大小或 special 集合，不能发现普通 ID 对应混淆 bytes 被交换。 |
| 两路复用同一权重，配置与 generation 配置逐字节一致 | 分别随机初始化或改变精度、EOS 配置，会把模型差异误判为混淆差异。 |

输出判据分开记录：ID 与混淆 bytes 必须一致；还原文本对照原 tokenizer 的完整 decode。原生流式输出可能暂存末尾未完成的 UTF-8 字符，而完整 decode 会按其 replacement 策略结束。此类展示差异需单独记录，不能丢弃尾部字节，也不能宣称所有 HTTP 展示文本天然完全相同。

## 固定随机测试模型

| 项目 | 实际配置或测量值 |
|---|---|
| 原生模型类 | `Qwen3_5ForCausalLM`，配置类型 `qwen3_5_text` |
| 层及维度 | 1 个 full-attention block；hidden=32，head_dim=32，Q/KV heads=1，MLP=64 |
| 保留机制 | Q/K norm、attention output gate、Gemma 式 RMSNorm、SiLU；embedding/head 不共享 |
| 位置配置 | 最大长度 512；partial rotary factor=0.25；mrope_section=[2,1,1] |
| ID 空间 | 248044 个普通词项 + 33 个 added + 243 个 padding 槽，共 248320 行 |
| 权重 | FP32；seed=20261111；15,903,904 参数；张量 63,615,616 字节 |
| 文件 | `model.safetensors` 为 63,617,096 字节 |
| 权重 SHA-256 | `160210b9333bd9c516c3d3828fcdb20f95889cf5b583260d53b722072f12a50c` |

模型制品位于 `artifacts/task02-tiny-model`。模型构造的 5 项测试及 Transformers CPU 严格加载、forward 已通过；持久目录测试输出为 `[1,3,248320]`，logits 全部有限。这只证明 checkpoint 与该 HF 执行路径可用，不能替代 vLLM 服务实测。该模型用于功能一致性，不评估生成质量或目标模型性能。

## 建议代码审阅顺序

| 顺序 | 文件 | 审阅重点 |
|---|---|---|
| 1 | `docs/task02_design.md`；T01 的 `build.py`、`runtime.py`、`bpe.py` | 确认基线、字节双射、ID 不变及段内 BPE 契约。 |
| 2 | `frontend.py`、`transport.py` | 原模板与 added/NFC/预切分顺序；普通文本没有预计算 ID；封装与字节载体无损。 |
| 3 | `deployment.py`、`vllm_tokenizer.py` | 实际离线制品加载；普通 ID 与 added 身份绑定；输入 BPE 和输出查表的职责。 |
| 4 | `vllm_plugin.py`、`vllm_renderer.py`、`service_guard.py`、`service.py` | 原生扩展入口；裸 ID、未适配 API 的拒绝；启动配置及资产核验。 |
| 5 | `tiny_model.py`、`tests/test_tiny_model.py` | 完整词表、标准张量形状、固定权重、FP32 和原生/混淆两路资产一致。 |
| 6 | `tests/test_frontend.py`、`test_vllm_adapter.py`、`test_service.py`、`test_vllm_output.py` | 边界与失败分支；真实模块与预置 token/事件的区别。 |
| 7 | `scripts/run_task02_tests.py`、`run_task02_e2e.py` | A 层与 B 层报告分开；冷启动、完整 HTTP 请求、全部比较及失败报告。 |

静态审查发现的以下问题已修正：优化模式导致 `assert` 消失、特殊 token 过滤未实际命中、模型配置未绑定、旧 PASS 报告残留、SSE 未完整结束、用并发单请求替代批请求覆盖、decoder 仅检查部分词项。当前 E2E 脚本拒绝 `-O`，增加原生 `allowed_token_ids` 强制覆盖 special/non-special added 和 EOS，并单独发送多 prompt HTTP 请求。上述验收逻辑已在最终B层真实服务中执行通过；模型与采样均未mock。

## 最终证据

| 证据 | 结果与覆盖 | 适用边界 |
|---|---|---|
| `docs/task02_segmented_results.json` | 66项全部通过，0失败、0错误、0跳过；保留T01完整回归 | A层真实组件及预设边界，不替代B层模型推理 |
| 完整前处理与部署 | 2431次完整文本ID对照、3组chat模板对照、全部248077个真实ID输出查表、8种部署负例 | 固定27B资产与当前模板/added标志集合 |
| 原生输出模块 | 108组增量解码、192组输出处理、96组停止处理、12组EOF半字符与请求隔离 | 预设ID及完成事件；不宣称执行MTP |
| `docs/task02_e2e_results.json` | 12组验收全部通过；两路冷启动真实服务、完整文本输入、原ID和输出还原一致 | 同一固定随机单层模型，CPU；没有27B训练权重或NPU证据 |
| B层控制分支 | 真HTTP批2、并发2、12帧SSE、special ID248045两种过滤、非special added ID248058保留、EOS248046和248044、数字stop5542 | 使用原生allowed_token_ids强制控制分支命中，模型forward和采样仍真实 |
| 原生CPU补丁回归 | 4项测试通过；批2跨块、块大小16/32、尾padding、单Decode、空批及不支持CP仍拒绝 | 仅本机CPU调用适配；不推断NPU需要同补丁 |
| 启动与环境证据 | `../../report/work/s4_task02/e2e_logs/`；最终报告绑定引擎commit、CPU改动SHA、业务源码及日志SHA | API进程与EngineCore加载同一离线制品；CPU原生明确关闭async_scheduling |

本轮4个自然生成样例均输出12个token，未触发末尾UTF8半字符展示差异；该边界由A层固定ID测试覆盖。日志中的进程退出由测试脚本主动清理触发；本项未做长时间驻留或性能稳定性验收。

## 原生能力与 Demo 边界

“未覆盖”表示尚无对应验收结论；“拒绝”表示当前接口主动禁止。下列限制不等于原理上不可扩展。

| 能力 | T02 状态 | 后续工作与优先级 |
|---|---|---|
| 完整文本、受限 text-only chat | 可信前端提供；服务接收 completion 封装。chat 模板固定关闭 thinking。 | B层已通过；服务 `/v1/chat/completions` 暂拒绝。 |
| JSON Schema、regex、grammar 等约束解码 | 请求拒绝；未执行 Grammar/CompiledGrammar 构建。 | 按计划进入 T03。必须从真实词项和原生分类契约构造 TokenizerInfo，不能使用带 padding 哨兵的输出辅助词表。 |
| 文本 stop、echo、logprobs 文本 | 文本 stop、echo、logprobs 请求拒绝；数字 stop/EOS 已在B层通过。 | 后续先明确跨 token、UTF-8 replacement 与最终展示语义，再开放 API。 |
| 原始 prompt IDs、embedding、paired text、offsets、任意 tokenizer 覆盖 | 当前入口拒绝。 | 仅在新增独立输入契约及验收后开放；不能用于绕过本轮分词验收。 |
| 多模态、工具对象/解析、thinking 与正文切换 | 当前入口拒绝相应请求或模板选项；只作为普通文本出现的标签不代表功能已支持。 | 分别适配控制 ID、处理器、模板和约束生效区间，再增加专项测试。 |
| 其他模型或不同 added/normalizer/pre-tokenizer 配置 | 固定资产之外拒绝；当前 added 匹配仅覆盖已绑定的标志组合。 | 先做能力识别与按配置适配，不能仅换模型名称宣称通用。 |
| 27B 正式权重、Gated DeltaNet 混合层、四卡 910B3 | 当前测试模型未覆盖。 | 按计划在 T04 验证目标部署路径。 |
| MTP、投机解码及原生异步调度 | T02未开MTP；固定CPU平台明确关闭async_scheduling。输出模块多ID事件测试不等于MTP。 | 按计划推进后续阶段；据实记录 CPU 运行时是否启用异步调度。 |
| 非贪心采样、高并发、长上下文、性能达标 | 部分采样参数透传；B层仅验证短输入/输出、低并发及指定分支。 | 功能验收后另做统计与性能评估，当前不设性能达标结论。 |
| 边云传输、请求级 profile 切换、多租户、映射表安全增强 | 未实现；当前一个服务绑定一个离线 profile。 | 保留可信入口/出口和制品接口，后续独立设计传输、缓存、版本绑定与隔离。 |

请检查实现逻辑、CPU独立补丁、66项分段报告与12组真实服务报告。用户确认通过后才创建T02阶段commit并记录hash/tag，再进入T03。
