# HotpotQA 数据

数据来自 [HotpotQA](https://aclanthology.org/D18-1259/) 的 [distractor 验证集](https://huggingface.co/datasets/hotpotqa/hotpot_qa)。原项目经 hf-mirror 获取。题库有 7,405 条 hard 记录，bridge 5,918 条，comparison 1,487 条。

程序读取 hotpot_validation.parquet 的 id、question、answer、type、level 五列。分发包只保留这五列及原始行序。输入为问题，答案用于评分、建笔记和标准答案诊断，普通求解器不读取标准答案或证据段落。训练来源题和验证题按 id 排除重叠。

历史 EM 把标点替换为空格。审计脚本另外按[数据集官方评测程序](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)删除标点，并在有完整轨迹的对照上计算答案 EM 和词级 F1。没有评估支持事实定位。
