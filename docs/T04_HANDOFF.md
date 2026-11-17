# T04 当前版本交付说明

本页固定历史T04性能优化交付版本。后续空白配置、实验编译及字符预算修复的配套提交和升级要求见[最新交付](CHAR_BUDGET_HANDOFF.md)，不能沿用本页旧XGrammar提交复现新字符预算测试。

2026年11月16日，用户确认性能优化结果，并授权本地提交和发布三个仓库。T04 功能与优化已提交为 `695014e937988d3ab8d2e9a345a1b5c03fdb506c`（`demo-t04-optimized`）；完整交付使用 `demo-t04-handoff`，其后续提交只补充版本绑定、交付说明和用户更正的分支名。优化前基线为 `ee648c7ced3be2679b978ab4312fda2c31d4b505`（`demo-t04-performance-baseline`）。旧报告和结果 JSON 中的“待审、未提交、未推送”属于测量时状态，保留原字节和校验和。

## 三个仓库的职责

| 仓库与发布分支 | 内容 | 原生开发起点 |
| --- | --- | --- |
| [vllm-mixed-tokenizer-demo](https://github.com/Catherine-Chu/vllm-mixed-tokenizer-demo)，`demo/scheme3` | 独立混淆模块、插件、离线程序、测试、累计补丁、设计与验证证据 | 项目自己的 T01–T04 提交历史 |
| [vllm](https://github.com/Catherine-Chu/vllm)，`demo/scheme3-structured-output` | 4 个文法接入文件；另以独立 commit 保存历史 CPU 修复 | `5df63a7203cdb9328d824a27b682e77c7b9928be`，v0.32.0 |
| [xgrammar](https://github.com/Catherine-Chu/xgrammar)，`demo/scheme3-grammar` | 9 个字节编译、Plan、多线程与原生跨规则缓存源码文件 | `97787376faee5ed8466cfad57c99855e4ce2f6aa` |

prototype 直接发布到现有默认分支 `demo/scheme3`，不新建 prototype 分支，不更改默认分支，不合并方案3.1。vLLM/XGrammar 的分支说明链接本仓库中的测试，避免复制一个缺少完整词表和跨仓库 fixtures 的测试集合。

## 精确版本与安装选择

| 检查点 | 完整 commit 或固定引用 |
| --- | --- |
| prototype 已批准实现 | `695014e937988d3ab8d2e9a345a1b5c03fdb506c` |
| prototype 完整交付 | `demo-t04-handoff`，解析该 tag 获得包含本说明的提交 |
| vLLM 配套分支最终提交 | `5ebdc2eb1555c42bac75a60dc99422bf74895608` |
| vLLM 文法业务独立提交 | `0f784cdf9677056fda3bc131678e1b25a486f15e` |
| vLLM 历史 CPU 修复独立提交 | `36517e4d5ed5cff09c7f924fefee20bc03794571` |
| XGrammar 配套分支最终提交 | `155231ea3d2a62f7847c02b0f2fc62552b44eb98` |
| XGrammar 累计功能提交 | `57eea8be21889bb0c2a3d7d8a408b7e5b7ea6af3` |

配套分支最后的文档提交修正链接与分支名，不改变功能源码。机器清单见 [t04-source-manifest.json](releases/t04-source-manifest.json)，包含原生基点、补丁摘要及 14 份依赖源码的 SHA256。已逐文件核验发布内容与原运行副本一致，原运行副本 HEAD 保持原生基点。vLLM fork 来自 `vllm-project/vllm`，本次新建的 XGrammar fork 来自 `mlc-ai/xgrammar`；两个 fork 均为公开仓库，prototype 继续为私有仓库。

```bash
git clone --branch demo/scheme3 git@github.com:Catherine-Chu/vllm-mixed-tokenizer-demo.git
cd vllm-mixed-tokenizer-demo
git checkout demo-t04-handoff
```

依赖 fork 用于源码审阅、部署集成与选取提交；下面的来源检查说明区分了直接使用 fork 和精确复现历史验收两种入口。

## 当前可检查的内容

- [设计文档索引](DOCUMENTS.md)：当前方案三 S1/S2/S3、T03 四处编译适配、多线程与跨规则缓存的设计、证明、测试规格，以及对应 Word 报告。
- [系统模块清单](SYSTEM_MODULE_MAP.md)：独立模块、vLLM 与 XGrammar 的职责和修改位置。
- [T04 汇总](task04_summary.md)：长度解耦、集中式功能、异步时序模拟、生命周期和本机测量。
- [本轮优化报告](design/混淆字节约束解码_方案3_T04性能归因与优化回归报告.docx)：输入路径、冷导入、跨请求等待、时序图及无探针性能。
- [输入优化设计与一致性](task04opt_input_design.md)、[冷导入与锁隔离设计及一致性](task04opt_grammar_design.md)、[时序归因](task04opt_trace_analysis.md)、[探针与无探针对照](task04opt_trace_vs_untraced.md)。
- [验证清单](results/task04opt/review-manifest.json)：219 项单元、180 条真实功能请求、82 次生命周期调用，源码和动态库摘要；[计时审计](results/task04opt/raw/timing-audit.json.gz)保留被排除的首轮 prepared 异常数据。

优化生产改动只有 `src/mixed_tokenizer/bpe.py` 和 `src/mixed_tokenizer/grammar_runtime.py`。本次发布 vLLM/XGrammar 是将此前已验证的工作树增量固化为 fork 提交，不增加新的编译器功能，不更换当前本机动态库。

## 选取源码和构建方式

fork 分支已经包含对应补丁，直接从这些提交构建时不要再 `git apply`。首次取得 XGrammar 源码仍需 `git submodule update --init --recursive`，并在实际部署平台编译安装一次；服务启动时导入构建好的包，不是每次启动都重编译。vLLM 文法接入需要同一 Python 环境安装本项目插件及修改后的 XGrammar。

当前 T03/T04 本机验收驱动有严格来源检查：要求 vendor 的 HEAD 为上表的原生 SHA，工作树差异为固定补丁文件集合。**fork 提交的源码与已验证版本相同，但新 HEAD 本身不会通过旧驱动的来源门禁。** 此次保持门禁，不把未执行过的 fork 安装路径称为新的 E2E 实测。若复现原验收，请使用新的空目录，从上表原生 SHA 加本仓库累计补丁准备 vendor；不要修改现有运行目录的 HEAD，也不要删除来源断言。

对应准备步骤见 [XGrammar 固定源码构建](task03_xgrammar_patch.md#干净环境构建)及 [CPU 环境复现](CPU_REPRODUCTION.md)。后者保留 T02 的环境构建说明；T04 应使用独立 `.venv-t03`、`artifacts/t03/vendor/vllm`，同时应用 `vllm-0.32.0-cpu-slot-mapping.patch` 和 `vllm-0.32.0-scheme3-grammar-handle.patch`。XGrammar 全新部署只应用累计 `xgrammar-0.2.8-scheme3-byte-grammar.patch`，不再叠加 threads/rule-cache 增量补丁。

在已准备好的 T04 固定环境中，从仓库根目录执行完整回归：

```bash
.venv-t03/bin/python scripts/run_task04opt_regression.py \
  --output artifacts/t04opt/reproduce-release
```

脚本设置固定源码导入路径并顺序执行完整单元、真实功能 HTTP 与生命周期测试。输出目录必须不存在；所需完整词表、小模型与制品准备方式见 [T04 功能规格](task04c_functional.md)，不从本机绝对路径复制模型或密钥。性能测试须另行串行运行，不能与功能回归竞争 CPU；本轮命令与样本见优化报告及各设计增补。

## 部署边界

本次验证仍是本机 CPU、完整目标 tokenizer、一层固定随机权重模型。910B3/27B 正式模型、MTP、真实设备异步调度和边云实现未通过本轮实测。CPU 修复单独提交，Ascend 集成应先取文法接入 commit，并按现场平台流程验证，不直接套用本机 CPU 启动器或依赖集。

发布包含源代码、补丁、说明与脱敏验证记录；不包含权重、完整随机置换表、混淆运行制品、凭据或本机动态库。GitHub fork 的上游来源不表示该修改已被上游接受。本次只发布到用户指定仓库的独立分支，不创建上游 PR。
