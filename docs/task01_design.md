# 方案3 S1代码实现增补 离线字节双射与混淆tokenizer

第1项实现完成，29项测试通过，等待用户检查代码逻辑与结果。尚未创建阶段 commit，尚未进入第2项。本增补与已确认方案3 S1/S2配套使用，不替换其文法一致性契约。

本项实现字节双射、混淆普通词表及 added-token bytes、原 ID merge 规则、段内 bytes BPE、原 ID 到混淆 bytes 的查表与可持久化制品。完整文本前处理、模型推理、XGrammar TokenizerInfo 布局和 Grammar 编译不属于本项已验证范围。

### 六子任务与检查点

| 子任务 | 交付范围 | 状态与提交点 |
| --- | --- | --- |
| 1 | 离线双射与混淆tokenizer | 本次提交审查；计划tag demo-t01-tokenizer |
| 2 | 离线部署制品 冷启动vLLM 无约束推理与还原 | 未开始；demo-t02-unconstrained |
| 3 | Grammar转译及必要编译适配 产物一致性 | 未开始；demo-t03-grammar |
| 4 | 集中式核心功能验证 MTP关闭 | 未开始；demo-t04-core-verified |
| 5 | MTP增补设计 证明 测试规格确认 | 未开始；demo-t05-mtp-design |
| 6 | MTP增量实现与功能验证 | 未开始；demo-t06-mtp-verified |

每项完成后先交付代码与证据，用户检查通过后才 commit 并记录完整 hash/tag，然后进入下一项。第5项提交设计与规格。本仓库不自动 push，真实随机置换表和生成制品不纳入 Git。

### 本项实际基线

模型 Qwen/Qwen3.8-27B，revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0。原生分词 oracle 为 tokenizers 0.23.2；执行 Python 3.12.14，macOS arm64。248044 个普通词项、33 个 added token、247587 条 merge，模型宽度 248320，padding 槽 243。未加载模型权重或使用 NPU。

## 模块职责与实际接口

实现位于独立 prototype 仓库，未改动 sources/vllm 或 sources/xgrammar。运行时模块只依赖标准库、BPE 和字节编解码模块；已验证导入运行时不会加载原 tokenizer 资产或置换表模块。

| 模块 | 主要接口 | 职责与目的 |
| --- | --- | --- |
| permutation.py | BytePermutation.random / apply / restore | 在可信域生成256字节双射；逐字节替换及逆替换；允许固定点；原长度和顺序不变。 |
| bytelevel.py | decode_vocab_spelling | 把HF词表载体字符还原成原始bytes，避免把载体字符误作UTF-8输出。 |
| reference.py | load_reference | 核验五份固定文件的SHA，并对同一缓冲区解析；提取原ID、merge rank与控制配置角色。 |
| build.py | construct_payload / build_bundle | 变换词表bytes，保留merge的left/right/result ID及rank；导出运行制品和私有表。 |
| bpe.py | MergeRule / ByteBPE.encode_segment | 单段BPE：按rank与最左位置合并；链表加版本化堆拒绝过期邻接项。 |
| runtime.py | MixedTokenizer.from_file | 严格验证制品、词表、merge及版本绑定，建立只读快照；不接收原文或π。 |
| runtime.py | encode_segments / accept_added_id / token_bytes | 保留段边界；验证显式added ID；输出混淆raw bytes，不做文本解码或控制判断。 |
| codec.py / cli.py | load_json / build / inspect | 严格JSON和base64、摘要与字段校验；提供离线命令和无私有表的制品加载检查。 |

## 输入输出格式与云侧直接加载

目标是云侧启动直接加载离线混淆制品。当前已实现制品和自定义加载器；vLLM加载路径接入归第2项，尚未实现。当前输出不兼容未改HF/vLLM的原生加载。

### 离线输入是什么

输入是模型配套的分词与配置文件，不是.safetensors等权重文件中的区块。本项不读取或修改模型权重；ID保持不变。

| 当前读取文件 | 用途 |
| --- | --- |
| tokenizer.json | 词表、merge、added token和前处理配置。 |
| tokenizer_config.json | 分词器配置、EOS及模板绑定；完整前处理归第2项。 |
| config.json / generation_config.json | 词表宽度及模型/生成侧的BOS、EOS、padding配置。 |
| model_info.json | S1保存的身份/revision来源快照；非HF标准运行文件。 |

### 离线输出是否保持原格式

当前输出runtime/mixed_tokenizer.json，使用本项目mixed-byte-bpe-v1格式，包含混淆bytes、原ID与merge rank。它与原tokenizer.json都是JSON文件，但字段协议和输入契约不同，不能仅改名替换原文件。完整π另存trusted/byte_permutation.json，云侧分词加载不需要该私有表。

当前实际加载入口：MixedTokenizer.from_file(artifact_path, expected_digest=trusted_digest)。加载对象是混淆tokenizer，不是从原tokenizer在线重新构造。

### 云侧加载接入的明确目标

第2项在vLLM实际创建tokenizer的位置接入加载器与接口适配，启动配置指定混淆制品路径/版本；核对需要tokenizer的前端、引擎和worker，确保统一加载同一profile。

混淆分词模块直接导入制品，不先载入原词表再混淆，也不执行逆置换。原模板、NFC、预切分和added识别仍归可信前处理；集中式时该前处理可同机，未来迁至边侧。完整vLLM路径尚待第2项验证。

## 子任务2的启动输入与集成验收

子任务2必须从未启动的vLLM服务开始，以离线生成的制品和配置启动服务，并在实际推理流程中跑通完整输入与输出还原。独立tokenizer测试仅作辅助证据。本页是下一项的验收要求，不表示接入已经实现。

### 离线准备服务实际读取的配置

离线工具应生成可部署目录和启动配置，替换服务启动时的相关输入引用；不要求覆盖原模型目录。交付逐字段清单，注明来源、变换、读取模块及一致性测试。当前制品格式可保留，但必须配套vLLM加载适配。

| 对象 | 处理要求 |
| --- | --- |
| tokenizer及启动配置 | 启动指向混淆制品和加载器；绑定profile、版本和摘要，前端/引擎/worker按实际读取路径使用同一版本。 |
| config及generation配置 | BOS/EOS/pad等数字ID、词表宽度和模型结构保持原值及角色；只按接入需要调整路径或新增配置。 |
| 特殊token字符串及规则 | 逐个核对消费者；混淆输出匹配须同步使用混淆bytes或原ID。不得只换词面而留下旧字符串判断，也不得置换JSON字段名和规则语法。 |
| 模板及可信前后处理 | 原模板、正规化、预切分及added识别配置供可信入口使用；置换表只供可信输入/输出处理。集中式同机部署，混淆分词/输出查表不依赖原词表或逆表。 |

### 必须提交的集成证据

1. 从停止状态使用交付目录和启动命令启动目标vLLM；记录实际加载文件、进程角色、版本和摘要。重启可复现，缺失或错配制品明确失败，不静默退回原tokenizer。

2. 完整文本请求经服务可信入口前处理与混淆，经服务加载的混淆tokenizer进入调度、模型执行、采样和输出流程。不得预计算整个prompt IDs绕过分词入口；可信前处理的显式added/control ID允许保留。

3. 对照原生服务的完整prompt IDs；验证真实输出逐ID混淆bytes、增量还原、中文跨token字节、added身份及EOS/停止行为。覆盖流式与非流式；文本stop及输出过滤逐项适配或明确拒绝。

4. 提交固定解码条件下的输出对照、调用链证据、配置差异、复现命令和限制清单。数值非确定性须单列定位，不能自动豁免差异。未执行真实vLLM推理不得标为通过。

本项验收关闭MTP；Grammar、核心约束功能和MTP分别按子任务3至6推进。本次仅补充约定，仍须先完成子任务1审查和阶段提交。

## 混淆制品字段与数据边界

可信原资产与π → 离线构造 → runtime/mixed_tokenizer.json → 混淆bytes段 → BPE原ID。原ID → token_bytes → 混淆bytes → 可信端逆置换。普通段中的控制标记词面不会触发added识别；完整识别流程在第2项接入。

trusted/byte_permutation.json 单独保存π；目录0700、文件0600。运行制品仅包含映射摘要和混淆字节，不包含完整π、原词表、模板、normalizer或原预切分表达式。profile_id为独立UUID4；外部可信摘要用于绑定预期制品，文件自带摘要不具有签名认证能力。

| 字段或对象 | 实际内容及使用规则 |
| --- | --- |
| ordinary_vocab | [原ID, base64混淆bytes]；base64只负责无损JSON承载。BPE读取解包后的bytes，不把base64字符当token。 |
| merges | [left_id, right_id, result_id, rank]；ID引用已变换字节。构造器逐项校验输入、输出和拼接关系。 |
| added_tokens | ID、混淆字节和5个原added标志独立保存；不能按词面合并掉不同ID身份。 |
| control_ids | 按tokenizer/model/generation角色保存数字ID；尚未定义引擎控制事件和XGrammar分类。 |
| source与profile | 模型revision、5文件SHA、独立UUID4、固定输入契约；不是自动多模型适配器。 |
| 摘要绑定 | 载荷整体sha256与permutation_commitment；前者覆盖全部词表/merge，后者检测私有表错配。 |

### 运行时调用约束

encode_segment只接受不可变bytes；encode_segments只接收bytes段列表或元组。没有直接encode(str)接口，也没有直接decode为Unicode的接口。accept_added_id只验证显式added身份，不推断EOS；token_bytes只查表，不推进采样或Matcher。

构造器完整校验256个单字节初值、ID唯一性、非空词面、merge引用/rank/拼接、added字段和控制ID。加载结果保存只读快照，每次编码创建独立的堆和链表；并发调用不共享编码状态。

文件读取设64 MiB上限，重复JSON字段、非标准数字、非规范base64及未知载荷字段均拒绝。这个上限是本项制品导入保护，不代表后续请求大小、文法资源或性能参数已经冻结。

## 保证一致性的修改及反例 一

### 1 正确解释ByteLevel词表载体

原词面“Ġ”代表一个空格字节0x20，原ID为220。若直接对“Ġ”做UTF-8编码，会变成0xC4 0xA0两个字节，词表与实际输入不再对应。bytelevel.py先按固定256字符载体表得到0x20，再应用π；全部256值已由独立字母表对照。

### 2 同时变换merge的输入与输出字节

例：词表a→ID0、b→ID1、ab→ID2，π(a)=01、π(b)=C8。混淆词表必须是01→0、C8→1、01 C8→2；merge仍记(0,1,2,rank)。若只改词表而让规则引用原a/b字节，规则将找不到操作数，或编码得到[0,1]而不是[2]。本实现使用原ID边引用变换后的词表，并校验结果bytes等于左右拼接。

### 3 不能用输出ID代替merge优先级

toy词表a0、b1、c2、ab3、bc4；规则(b,c) rank0，(a,b) rank1。输入abc正确结果[0,4]；错按newID先合并ab会得[3,2]。本实现显式保存rank。目标词表虽有143515条newID不等于rank+256，其newID顺序恰好仍单调，故必须用该toy补上真实词表看不出的错误。

### 4 保持最左优先并丢弃失效候选

toy词表a0、aa1、aaa2；(a,a) rank0、(aa,a) rank1。aaa、aaaa、aaaaa应分别输出[2]、[1,1]、[1,2]。合并会删除邻节点并改变相邻pair，继续消费旧堆项可能重复合并或错用规则。bpe.py按(rank,原始左位置)选择，核验两端版本、存活和邻接关系后才合并。

### 5 规范分段不可在运行时拼接后再分词

沿用第2例的a0、b1、ab2词表，两个段[a]、[b]输出[0,1]，一个段[ab]输出[2]；盲目拼接会改变ID。encode_segments逐段调用同一个BPE核，不跨段合并。它只执行可信前端提供的边界，不证明任意人为分段都等价原tokenizer；完整规范分段由第2项负责。

以上错误发生在词表/merge构造与分词阶段，不冒称为XGrammar编译错误。四处文法编译适配各自的错误示例、实际反例和修正理由将在第3项增补。

## 保证一致性的修改及反例 二

### 6 added身份与普通BPE身份分开

原完整tokenizer把<|im_end|>识别为ID248046；原BPE直接处理同样词面得到普通ID序列。目标33个added中有12个special=false，不能因该标志把它们并入普通BPE表。构造时独立保存added ID/flags/混淆字节；运行时只接受可信前端显式提供的added ID，不扫描普通段词面。

### 7 全部原ID保留且只输出raw bytes

目标词表有201项既非单字节初值，也非当前merge结果；若据BPE可达性删除，模型输出这些ID时将缺失查表结果。全部248077个真实ID均保留。一个token可能只含E4等不完整UTF-8片段；先转Unicode会报错或引入替换字符。token_bytes不解码，逆置换后再由后续增量输出端处理UTF-8。

### 8 padding与不同控制配置角色明确区分

ID248077是padding槽，没有真实字节；返回空bytes会静默吞输出。本实现对243个padding槽全部报错。tokenizer EOS=248046、模型EOS=248044、generation EOS=[248046,248044]分别保留，不能统一成一个猜测集合。这里没有声称已建立XGrammar原生分类或vLLM最终停止策略。

### 9 源文件校验与解析使用同一缓冲区

若先读取文件计算SHA，再重新打开解析，文件在中间被替换时，会解释未被校验的内容。reference.py对一次读取的同一bytes先验证固定SHA再解析。源文件被修改的负例被拒绝；此修改不改变合法词表结果，只避免错误输入冒充固定版本。

### 10 私有置换表必须与运行制品绑定

若只比较profile_id标签，误把表中a/b对调后仍可能加载成功，输入ID与输出还原随即错配。运行制品保存带profile域分隔的置换摘要，可信loader从完整私有表重新计算并核验；测试中对调两个值、保留旧标签仍被拒绝。runtime自身摘要也验证全部载荷；摘要不能认证同时被恶意替换的制品和期望值。

### 一致性链条与范围

π为双射，因此保持字节串相等和拼接。单字节初始化保原ID；每一步当前邻接ID、可用pair及rank与参考对应，最左决策一致，归纳得到整段ID序列一致；段间不合并保持分段契约。输出查表逐ID满足dπ(i)=π(d(i))。该论证不推导完整前端或Grammar已正确，仍需后续子任务验证。

## 功能验证结果与证据边界

正式验证结果为29项通过，失败0、错误0、跳过0。原生oracle调用tokenizers 0.23.2的model.tokenize，候选使用独立Python BPE；参考不调用候选算法。测试执行时间不是推理性能评估。

| 实际覆盖 | 执行量 | 结论 |
| --- | --- | --- |
| 全词表段内原生BPE差分 | 248044 × 11 = 2728484 | 全部ID序列相同 |
| 真实ID bytes及逆置换 | 248077 × 11 = 2728847 | 逐ID字节及还原相同 |
| 全部merge记录与字节拼接 | 247587 × 11 = 2723457 | ID/rank保持 原操作数拼接成立 |
| padding拒绝 | 243 × 11 = 2673 | 全部拒绝 不静默输出空值 |
| 额外真实词表段内差分 | 409 × 11 = 4499 | NUL/FF 中文 emoji 重复串等相同 |
| 独立小词表扫描oracle | 1500例 | 与堆算法相同 |
| 双射与字节对 | 11组 × 256值及65536有序对 | 长度/顺序/拼接/逆映射保真 |
| 制品及接口负例 | 13类制品变异及其他接口负例 | 错误配置/摘要/表误配等被拒绝 |

### 与S3规格的对应

本项覆盖TK02、TK04、TK08，以及TK01的文件绑定、TK03的ID与bytes、TK09的段边界、TK12的raw lookup子项。它们的完整规格仍包括尚未实现的前处理、原生TokenizerInfo分类与σ/trie、模型提交状态等，不能将整个S3目录提前标为通过。

P0–P10严格按既有S3构造，P0为身份诊断映射；另外真实导出使用OS随机源。测试runner要求非空且完整的测试记录、无skip/expectedFailure和必需覆盖计数；缺失全词表测试或空suite不能生成PASS。

### 尚未覆盖的能力

未验证完整prompt模板、NFC/预切分/added提取的端到端ID关系；未运行模型或vLLM；未实现XGrammar布局、文法转译与缓存比较；未验证thinking、多模态、工具解析、MTP或边云。段内测试通过不能替代这些能力。T04/T06验收后按原生支持情况、Demo实际支持状态和Agent应用优先级重新整理限制清单。

## 审阅入口与后续提交

建议按reference → build → runtime → bpe顺序检查：先看输入版本和导出契约，再看载荷校验和ID接口，最后看复杂merge队列。代码包含接口docstring、修改目的与复杂逻辑注释；测试为独立差分、边界和故障用例。

| 审阅对象 | 仓库内路径 |
| --- | --- |
| 主要实现 | src/mixed_tokenizer/reference.py  build.py  runtime.py  bpe.py |
| 双射与编码 | src/mixed_tokenizer/permutation.py  bytelevel.py  codec.py |
| 测试与执行证据 | tests/test_primitives.py  tests/test_reference.py  docs/task01_test_results.json |
| 设计与复现 | docs/task01_design.md  docs/task01_review.md  README.md |
| 提交检查点 | docs/CHECKPOINTS.md  后续按已批准项记录完整commit hash/tag |

### 可复现命令

从prototype目录执行；SOURCE_DIR指向五份固定模型资产。运行库无第三方依赖；仅差分测试需要固定tokenizers版本。

```text
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-test.txt
PYTHONPATH=src .venv/bin/python scripts/run_tests.py \
  --source-dir "$SOURCE_DIR" --report docs/task01_test_results.json
```

已生成的实际随机制品位于artifacts/task01-review：runtime目录为可加载制品，trusted目录为私有置换表；两者均被Git忽略。仅目录是否存在、制品可加载及表绑定验证属于本项证据，不在此计算边云传输性能。

### 用户检查通过后的动作

创建第1项commit与demo-t01-tokenizer标记，记录完整hash、源码摘要、测试报告摘要和批准范围，然后进入第2项。检查未通过则只修订本项并重新提交检查。当前没有可报告的commit hash，不用拟定值冒充实际提交。

第3项比较的是按既定映射还原后的编译/缓存/位图/状态一致性，不要求原始和混淆序列化文件逐字节相同；第4项和第6项通过后分别提交限制清单与优先扩展建议。S6–S8仍为测量、拆分设计和理论选型，边云版本开发在其后。

配套基线：已确认的《方案3 S1序列化Grammar与一般FSM修订》《方案3 S2一般FSM一致性论证修订》及S3一般FSM测试规格。本增补记录第1项实际实现与验证，不修改既有原生缺陷兼容口径。
