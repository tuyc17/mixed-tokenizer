# 子任务1审阅摘要

状态：实现与必要验证完成，等待用户审查；未commit，未进入第2项。

- 原生oracle：tokenizers 0.23.2；运行时只依赖Python标准库。
- 正式测试29项通过，0失败、0错误、0跳过。
- 11组映射下：2728484次全词表段内BPE比较、2728847次raw输出/还原、2723457次merge比较、2673次padding拒绝、4499次额外段内差分。
- 完整前处理/模板、模型推理、XGrammar布局与文法、MTP和边云均未执行。
- 设计例子和逐模块说明见task01_design.md；机器可读证据见task01_test_results.json。
- 两处实质审查问题已修复：源文件hash/parse同buffer；私有表通过摘要与runtime绑定。摘要输入规范化及空suite/不完整证据误报也已修复。
- 生成制品与私有表被Git忽略；阶段提交仅在用户检查通过后执行，按CHECKPOINTS.md留存hash/tag。
- 输入为独立tokenizer/config文件，不读取权重张量；输出为自定义制品，当前只由MixedTokenizer直接加载。vLLM启动加载接入归第2项，不声称已兼容未改HF原生加载。
- 第2项以离线部署目录和启动配置冷启动真实vLLM服务，完成完整文本输入、混淆分词、模型执行与输出还原；独立tokenizer或预计算prompt IDs绕过入口不满足验收。
