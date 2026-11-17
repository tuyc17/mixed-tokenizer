# 字符预算修复交付与复现

本轮修复任意字节置换下的 `max_chars` 计数反例，同时提交前轮空白配置对齐与未证明约束的实际编译实验入口。方案3使用现有 `demo/scheme3`，不引入方案3.1。原Token ID、tokenizer制品、vLLM源码保持不变；变更位置见[设计与证明](task04_char_budget_fix.md)，最终统计见[验证报告](task04_char_budget_results.md)。

## 配套版本

| 仓库 | 分支 | 本轮配套提交 |
|---|---|---|
| prototype | `demo/scheme3` | 实现及证据 `670da3b0b7056ba3b0a6e4d0b90c7001661e9c3a`；后续提交仅记录版本绑定 |
| XGrammar | `demo/scheme3-grammar` | `47bd5ed57a5dc8f646e1dd3c617cf3af7fac9793` |
| vLLM | `demo/scheme3-structured-output` | `5ebdc2eb1555c42bac75a60dc99422bf74895608`，本轮无新增修改 |

原生开发起点仍为XGrammar `97787376faee5ed8466cfad57c99855e4ce2f6aa`、vLLM `5df63a7203cdb9328d824a27b682e77c7b9928be`。累计补丁为14文件，SHA256 `54d5e4d73b2b878e2dbe2854703691f72916747f89f40f823dd1aef358ec8ea3`。`v16`序列化标签不变，但当前可选字段属于本项目扩展，部署须核对配套源码及制品，不能仅根据标签判断兼容性。

## 升级步骤

1. 全新环境从固定上游应用当前累计补丁一次；或直接构建上表fork提交，不能重复打补丁。已安装上轮unproven的环境只应用char-budget增量；只有旧V3的环境先追加unproven再追加char-budget。详见[构建记录](task03_xgrammar_patch.md)。
2. 在实际目标平台重建、安装XGrammar一次，再重启vLLM服务；每次服务启动不需要编译包。禁止把macOS动态库作为910B/Linux产物。
3. **旧字符预算混淆Grammar必须重新prepare**。新Plan含转译后的 `utf8_start_bytes`，内容摘要和handle随之更新。旧无预算Grammar、tokenizer目录与共享profile可复用。服务内旧CompiledGrammar对象不能因磁盘文件更新而自动修复。
4. 本次扩展实测使用 `MIXED_GRAMMAR_EXPERIMENTAL_UNPROVEN=1` 与 `MIXED_GRAMMAR_RULE_CACHE=0`，须在服务/编译器创建前设置。完整句柄LRU可用；新语义尚未纳入跨规则缓存合同，不能强制开启。

公开 `CompiledGrammar.deserialize_json` 缺字段时保留原生兼容语义；只有本项目的混淆Grammar+Plan导入及专用编译入口会针对缺字符谓词要求重建。通用恢复接口需调用者保证TI及产物配套。

## 最小单元回归

从仓库根执行，先按README、T04-A及[T04输入准备](task04c_functional.md)准备固定依赖与资产。下面命令适用于已配置的本机测试环境，Linux动态库路径按该平台安装方式处理。

```sh
export SCHEME3_PROTOTYPE="$PWD"
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/scripts:$PWD/artifacts/t03/vendor/vllm:$PWD/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
export OMP_NUM_THREADS=2
export MIXED_TOKENIZER_SOURCE_DIR="$PWD/artifacts/handoff-source"
export MIXED_GRAMMAR_TEST_INPUTS="$PWD/artifacts/t03/e2e-inputs"
.venv-t03/bin/python -m unittest test_task04_char_budget -v
# 全量回归：
.venv-t03/bin/python -m unittest discover -s tests -v
```

新增16项定向测试覆盖字符谓词、超预算负例、Unicode、回滚与恢复；完整套件247项通过。旧测试驱动仍要求vendor为固定原生HEAD加补丁。本轮发布fork的源码与测试checkout逐文件相同，但不把源码一致冒称为另一条fork安装流程已重新实测；不要删除来源检查绕过要求。

## 完整词表实际编译与真实服务

[编译矩阵复现包](../scripts/task04_char_budget/README.md)包含原样已执行runner、比较器和85例源约束；使用 `SCHEME3_PROTOTYPE` 明确仓库根，不依赖报告生成机的路径。最小重现：

```sh
.venv-t03/bin/python scripts/task04_char_budget/run_compile_comparison.py \
  --case CHAR01,CHAR05 \
  --manifest artifacts/t04c/inputs-v2/manifest.json \
  --output artifacts/reproduce-char-budget
```

输出目录必须不存在。预期两例在P4/P6上均为 `COMPILED_ARTIFACT_EQUAL`。CHAR01还检查 `return!`、`fixeda!`、`fixedx!` 均被原生与混淆版本拒绝；不能只检查某条合法文本走通。去掉 `--case` 重跑85例，结果应保留5例已知原生CR缺陷，不把它们算成业务正例。

[HTTP复现包](../scripts/task04_char_budget/http/README.md)提供prepare/run完整命令及10个源约束，复用同一小模型及P4/P6 tokenizer部署。它实际启动9个服务、发送45次标准API请求，不通过固定见证注入替代模型生成；完整mask根据真实返回ID离线回放比较，不是采集服务内部位图。这里的“通过”包括12次在max_tokens处停止的合法前缀；不把截断称为完整JSON结果。

## 测试及发布边界

本轮为本机同步CPU、完整目标词表、一层随机权重小模型；没有新增CPU异步适配，未验证27B正式权重、910B3、MTP或边云部署。字符计数证明以既有控制状态及其他动作对应为前提，样本通过不自动扩大所有schema的一般性证明范围。CR和单字节TagDispatch原生缺陷、XML快速编译路径代价单列保留。

实际运行记录含生成时HEAD `431f482...` 加未提交源码摘要；最终提交后不改写原始证据里的HEAD。发布清单以源码SHA绑定最终提交，确保待提交快照与发布源码一致。仓库不提交模型、完整字节映射、混淆制品或动态库。历史Word/JSON保持原字节，当前状态以本文件及新报告为准。
