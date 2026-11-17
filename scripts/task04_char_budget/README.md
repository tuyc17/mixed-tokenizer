# 字符预算修复：离线一致性复现

从本项目仓库根目录运行。这里测试方案3的真实XGrammar编译及Matcher，不启动模型服务，也不读取27B模型权重。HTTP复现见 [http/README.md](http/README.md)。

本轮结果为85个不同用例、P4/P6两种映射：170次候选编译完成，170组归一化CompiledGrammar、缓存和实际完整mask轨迹一致。原CHAR01–05的9组差异已消失。65个未证业务样本全部两profile一致；另外20个对照样本中5个CR原生缺陷仍单列，不能把它们计作业务语义正确。完整报告与逐例结果见仓库的 `docs/results/task04-char-budget/matrix/`。

## 前置环境与资产

1. 使用本项目交付版本的独立模块、vLLM 0.32.0适配代码及本轮XGrammar补丁。先按仓库主README完成XGrammar构建；运行进程必须重新启动以加载新动态库。该测试绑定仓库 `artifacts/t03/vendor/xgrammar/` 源码及 `build/install/platlib/xgrammar/` 动态库位置，不能用未打补丁的PyPI包替代。
2. Python环境需包含本项目既有测试依赖，包括PyTorch、Transformers、jsonschema、vLLM及本地XGrammar。下文使用 `.venv-t03/bin/python`，可替换为配置等价的解释器。
3. 小词表单测与比较器校准不需要模型或完整tokenizer资产。85例矩阵需要目标完整原生tokenizer，以及P4/P6的既有混淆部署目录和可信映射文件；这些资产不随结果摘要发布。模型词表宽度固定248320。
4. 可以复用T04的 `artifacts/t04c/inputs-v2/manifest.json`，或用 `--manifest` 指定下述最小清单。混淆tokenizer与grammar_profile保持原有制品；本轮在新目录重新构建Grammar+Plan，不要求重新生成tokenizer。P4/P6是仓库公开测试映射，不应当作生产隐私配置。

最小清单例子（路径均用本机绝对路径）：

```json
{
  "source_dir": "/assets/original-tokenizer",
  "profiles": {
    "P4": {
      "deployment": "/assets/P4/service",
      "trusted_map": "/trusted/P4/byte_permutation.json"
    },
    "P6": {
      "deployment": "/assets/P6/service",
      "trusted_map": "/trusted/P6/byte_permutation.json"
    }
  }
}
```

每个deployment的 `tokenizer/` 目录应有既有完整部署制品，包括 `mixed_tokenizer.json`、`grammar_profile.json` 及服务tokenizer配置。没有这些测试资产时，可按主README先构造保留目标Token ID的小模型和部署资产，再运行既有 `scripts/prepare_task03_e2e.py --source-dir <原生tokenizer> --model <小模型目录> --output <新资产目录>` 生成公开P4/P6配置；该脚本产生的 `e2e-manifest.json` 也可直接作为本矩阵的 `--manifest`。矩阵自身只使用tokenizer/编译输入，不加载该小模型的权重。

## 设置与快速验证

```sh
cd /path/to/vllm-mixed-tokenizer-demo
export SCHEME3_PROTOTYPE="$PWD"
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/scripts:$PWD/artifacts/t03/vendor/vllm:$PWD/artifacts/t03/vendor/xgrammar/python"
export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
export LD_LIBRARY_PATH="$DYLD_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2

.venv-t03/bin/python scripts/task04_char_budget/test_predicate_comparison.py
.venv-t03/bin/python -m unittest test_task04_char_budget -v
.venv-t03/bin/python scripts/task04_char_budget/run_compile_comparison.py --help
```

比较器校准4项通过；字符预算专属单测16项通过，其中一项明确记录原生TagDispatch拆分码点的缺陷。单测覆盖ASCII、中文、emoji、组合字符、max_chars=0、嵌套和重复规则、Token预算组合、原子Token语义、dense bitset、回滚/reset/fork、序列化往返和旧非预算制品兼容。

## 先复现CHAR01，再执行85例

```sh
.venv-t03/bin/python scripts/task04_char_budget/run_compile_comparison.py \
  --manifest /assets/char-inputs.json --case CHAR01 \
  --output /tmp/scheme3-char01-check

.venv-t03/bin/python scripts/task04_char_budget/run_compile_comparison.py \
  --manifest /assets/char-inputs.json --inspect-first --jobs 2 \
  --output /tmp/scheme3-character-matrix

.venv-t03/bin/python scripts/task04_char_budget/summarize.py \
  /tmp/scheme3-character-matrix/summary.json \
  --output /tmp/scheme3-character-matrix/metrics.json

.venv-t03/bin/python scripts/task04_char_budget/audit_predicate_presence.py \
  /tmp/scheme3-character-matrix \
  --output /tmp/scheme3-character-matrix/predicate-presence-audit.json
```

输出目录必须不存在。默认输入就是本目录 `cases-final.json`，85例与上一轮原始输入字节相同。默认每例独立进程、超时240秒；`--jobs 2`仅并行协调两个独立子进程，不共享编译器。运行时间是诊断信息，不作为性能对比；测试期间不要修改生产源码、原生库、runner或comparison。

CHAR01正文最多5个码点。`fixed!`应完成；`return!`（实际ID `[671,0]`）、`fixeda!`（`[21343,64,0]`）和`fixedx!`两侧都应拒绝。该例两profile最终状态应为 `COMPILED_ARTIFACT_EQUAL`。全部85例预期80个此状态、5个 `NATIVE_SEMANTIC_DEFECT`（CR01–05）；任何新增编译失败、前置拒绝或mask差异都应单独调查。

## 比较字段与统计边界

- 原生与混淆使用同一语义前端及选项，各自真实编译缓存，绝不把原生缓存交给混淆编译器。
- 所有实际缓存字段、规则预算、状态图、Token ID布局和其他metadata均参与比较。只规范化已设计的字节坐标和cache外层map顺序。
- 新 `utf8_start_bytes` 采用显式共轭比较：原生省略字段时展开192个原生start-byte值，候选逐值逆置换，核验256个字节的分类。另对所有实际含字符预算的产物做presence审计，确认CompiledGrammar和Plan都有该字段且一致。
- 原85轨迹共1920次完整248320位mask比较；额外14条负例观察全部双方拒绝，42次mask；10条空正文观察全部双方完成，48次mask。合计2010次，三类统计分开保存。
- 34条可选编译trace中XML01两profile仍存在原有候选枚举策略差异；实际最终缓存和mask相同。该差异不能当作运行耗时倍率。

公开原生 `CompiledGrammar.deserialize_json` 仍把缺字段解释为原生默认。明确拒绝“有字符预算却缺谓词”的保护属于混淆Grammar+Plan服务导入路径，不能泛称所有反序列化接口都拒绝缺字段。

## 保留的原生语义边界

原子 `Token(id)` 路径保持原生计数及best-effort预算放宽，不能声称总按0字符处理或保证硬拒绝所有超长Token。原生还会在部分dynamic dispatch规则上忽略max_chars。

另一个可独立复现的原生缺陷：`<summary>OK中</summary>` 的AnyTextFormat设置max_chars=3，若“中”被拆成E4/B8/AD三个字节Token，原生与混淆均在E4后拒绝B8。目标tokenizer整“中”Token的CHAR05轨迹正常；普通Lark预算的逐字节中文轨迹也正常。不能把该TagDispatch分词路径的A=B当作业务语义通过。

```sh
.venv-t03/bin/python scripts/task04_char_budget/record_native_tag_boundary.py \
  --output /tmp/native-tagdispatch-split-boundary.json
```

发布结果仅包含摘要、逐例观察、哈希快照和诊断，不包含完整词表、混淆Grammar制品或完整映射表。模型质量、27B正式权重、910B3、MTP及设备异步调度不属于本轮离线矩阵的验证结论。
