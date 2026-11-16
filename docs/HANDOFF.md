# T01/T02 协作交付审阅摘要

本文保留 2026-11-11 的 T01/T02 历史交付记录。当前 T04 已于 2026-11-16 获用户确认并授权提交、发布；三个仓库的配套版本与实际发布状态见 [T04 交付说明](T04_HANDOFF.md)。下文“未开始”“512”等范围描述仅对应当时的 T02，不代表当前 T04 能力。

交付日期：2026-11-11。用户已确认 T02，授权创建私有 GitHub 仓库并推送代码和资料。

- 仓库：<https://github.com/Catherine-Chu/vllm-mixed-tokenizer-demo>，私有。
- T01：`fc1e3b4e463709d2fc26c3a7e3ae93d46d891c41`，`demo-t01-tokenizer`。
- T02：`9b1aa25b6954b49e2985ed7b7963af797a7c25b1`，`demo-t02-unconstrained`。
- 完整交付标签：`demo-t02-handoff`；该标签额外包含本轮 README、交付辅助脚本和设计文档归档。
- T03 未开始；交付操作没有扩大 T02 的功能验收范围。

## 本轮修改与已批准代码的关系

T02 commit 前核验了审阅快照内的 41 项文件摘要。其运行源码、测试、原端到端脚本、依赖配置及 vLLM CPU 补丁均保持不变。后续交付提交增加：

| 内容 | 目的 |
|---|---|
| README、CPU_REPRODUCTION | 从固定资产、离线混淆、服务加载到标准 API 的完整操作步骤；区分 CPU 实测和 910B 待验证 |
| `scripts/prepare_source_assets.py` | 准备五份严格校验的来源资产；本地复制或固定 revision 下载；网络短读/截断/SHA 错误明确失败，最多重试三次 |
| `scripts/api_example.py` | 在可信端生成可供 curl 提交的混淆请求；还原标准响应并保留输入/输出 ID |
| `docs/design/`、DOCUMENTS | 原样归档最新方案三 S1/S2/S3、用例目录、T01/T02 实现增补与阶段计划，保留历史状态文字 |
| `docs/assets/model_info.json` | 补齐非标准、固定来源元数据，防止同事缺少第五份校验文件 |
| Release 固定源资产包 | 为已验证的原 tokenizer/config 提供稳定复现来源，不将原词表写入 Git 历史 |

## 验证证据

原 T02 的 66 项分段回归、12 组真实 E2E 证据保留不变。本轮另外使用新的随机双射、重新生成的相同 SHA 小模型和新服务目录执行真实 E2E；证据见 [handoff_e2e_results.json](handoff_e2e_results.json)。

新增 API 示例通过真实冷启动服务、curl `/v1/completions` 和还原 CLI 验证完整 prompt ID 与原 tokenizer 相同，12 个实际生成 token 的还原文本与原 tokenizer 解码一致；见 [handoff_api_results.json](handoff_api_results.json)。脚本边界检查覆盖输出拒绝覆盖、私有文件权限、保留 special 词面和输入/输出 ID。新辅助脚本通过 Ruff。

来源快照归档已在本地解压并经过准备脚本的全部五文件 SHA 校验；归档与逐文件摘要见 [source_archive_manifest.json](source_archive_manifest.json)。文档链接、七份归档设计文件 SHA、运行源码相对 T02 无差异均已复核。

报告中的绝对路径、profile、进程号属于本次真实记录。新随机映射的 profile/摘要与历史报告不同是正常现象；不包含完整随机置换表。旧报告里的“待审”不代表当前审批状态，以 CHECKPOINTS 为准。

## 在线来源下载问题及交付处理

本机从固定 HF revision 下载 `tokenizer.json` 时，响应声明 12,809,320 bytes，但三次实际仅收到 12,800,275 / 12,803,717 / 12,800,271 bytes，JSON 被截断。首次审计返回内容是原已验证文件的精确前缀，其他三份原生配置的 SHA 与原快照完全一致。下载器正确拒绝这些响应，未生成可用目标目录；没有修改原 SHA、补造词表或放宽校验。

因此 README 以私有 GitHub Release 的固定归档作为推荐入口。归档只有五份来源文件、模型发布方的 Apache 2.0 LICENSE、来源说明和 SHA 清单，不含训练权重、随机权重、完整私有双射或混淆运行制品。归档约 3.53 MB。在线 HF 方式保留为备选，但本机该网络路径未能下载完整文件。

## 910B 接入必须保留的边界

1. 不在 NPU 环境安装 CPU requirements，不照搬 `service serve`；该启动器的插件白名单会排除 Ascend 平台插件。
2. 使用 README 的原生 vLLM 启动命令，保留现场平台插件及环境；先单卡原生小模型，再切换混淆 tokenizer。
3. 小模型 FP32/head_dim32/Qwen full-attention 是否被现场 Ascend 算子接受尚未实测。改变维度/dtype 应同步改变两路并记录新证据。
4. 当前最大长度 512。27B 正式权重、混合注意力、视觉、长上下文、设备异步调度、Grammar 和 MTP 不属于 T02 已验证范围。

本交付不自动邀请协作者；仓库所有者可为同事配置私有仓库访问权限。同事通过个人授权读取仓库及 Release，不共享个人凭据。
