# COE303 复核与复现

以下命令从项目根目录执行。已在 Windows、Python 3.13.2、NumPy 2.4.3、pandas 2.3.3、pyarrow 24.0.0、requests 2.32.3 上检查。建议使用隔离环境。依赖已安装时可以跳过安装步骤。

```console
python -m pip install -r code/requirements.txt
```

## 一、核对报告，无模型调用

```console
python code/scripts/verify.py
```

统一入口在禁用联网请求的条件下检查分发包文件哈希、测试程序、核对历史汇总、重放新增实验并对照报告表格。若只想核查历史数据，执行 python code/scripts/audit_results.py --check。正式报告、分析和图形在 [项目入口](../README.md)。

| 报告内容 | 原始材料，相对 results/ | evidence.json 中的位置 |
|---|---|---|
| 归因 | traces/chain100_baseline、chain50_lossy_baseline 及 attributions/ 中对应的三种判官 | attribution_main、attribution_pooled |
| 提示词 | fasa1_summary、tb1_prompts、fasa1_prompts、power1_seed*_outcomes | checks、prompts |
| 记忆 | mnl1_summary、mnl1_notebooks、mnlB_power_seed*_outcomes | memory |
| 路由 | traces/maas60_uniform 和 maas60_supernet | routing |
| 审计 | controls/ctl_seed* 下的 18 份记录、traces/tb1_* | controls、checks |

早期 FASA 和 MNL 只保存汇总。根据原脚本的种子与本地题库顺序重建试验题 ID，其中种子 99 的 20 题还与 tb1 逐题记录完全一致。大样本的每个种子都与保存的 ID 顺序对照。raw 为原始题次，unique 为按题号首次出现去重，clean 再排除试验题，replay 为后者上的离线跨批次决策。题 ID 去重不保证语义相近的题彼此独立。

六组审计记录保留步骤和最终输出。代码检查每组题号配对以及实际记录的角色版本。旧记录省略了系统提示词正文，部分早期步骤标签与配置冲突。历史 300 对实验只存布尔值，不可反推出完整轨迹或更新后实际效果。旧摘要中的探索性结论以定稿的限制说明为准。

## 二、12 月 18 日的补实验

```console
python code/scripts/review.py all --check
```

默认完全离线。原始模型响应位于 results/review/ 下的四个 JSONL 文件，评估输出为同名的 _summary.json。可将 all 换为 repair、matched、stream 或 editor 逐项检查。省略 --check 将重新生成汇总文件。

| 入口 | 输入与方法 | 保留的可用响应 |
|---|---|---|
| repair | 历史 A 和 B 共 18 题的拒绝分支，前四步离线重放，后三步实测 | 54 |
| matched | 已存 A、ORACLE 中 72 道同题双故障，各送一次独立判官 | 144 |
| stream | 96 题分六批，从第二批起评分。基线、求解器、验证器、双更新、冻结笔记、累积笔记各自执行 | 911 |
| editor | 固定上述基线的求解答案，单独检验 v_lossy 编辑器，与进入验证前的 v0 答案比较 | 96 |

**数据隔离。** split.json 保存 909 个历史题号的排除清单、抽样种子及 96 道新题 ID。先排除历史题号及规范化后相同的题面，再按固定随机行序去重。首批用于初始化，后五批先决策、再答题、最后产生反馈。选角色用自身上一批的归因票，平局优先求解器。随机策略用题号与固定字符串 303 的 SHA-256 哈希前 8 位十六进制数的奇偶性选角色。笔记更新只读取该记忆方案自己失败的题及批末答案。

**响应与开销。** 每个请求由作用域、完整消息、模型名和生成参数共同确定。只有同一道题内相同的请求才共用输出。每个策略的单独开销包含初始化和本策略更新，统计入口为 stream_summary.json 的 scores、overhead 和 batches。实际响应数记录在 usage，跨策略复用了调用，不能把策略开销求和当作账单。拒绝后补跑开启思考模式，其余三个补实验关闭思考模式。服务端模型别名可能随时间变化。

**断点与权限。** 只有补实验入口的 --live 会向项目配置的 DeepSeek 接口发起缺失请求。另起实测请显式指定新的 --out 目录，先跑小批 --probe。完整 all 将顺序处理四项，单独运行 editor 时依赖同目录中的 stream.jsonl。记录只含可见响应、时间、请求哈希、模型名与用量，不含密钥或隐藏推理。以下示例会产生费用，课程复核无需执行。

```console
python code/scripts/review.py stream --live --probe --out results/new_study
python code/scripts/review.py all --live --out results/new_study
python code/scripts/review.py all --check --out results/new_study
```

## 三、可选的模拟演示

```console
python code/scripts/run_pipeline.py --mode mock --domain toy --n 20 --prefix demo_toy
```

这会在 results/ 下写入 demo_toy 前缀的文件。模型响应由本地算术模拟器产生，不能作为真实问答实验证据。

## 四、另起一轮原始 API 实验

以下命令会调用付费模型，复核交付数据时无需执行。单独配置 code/.env，变量名见 .env.example。始终为新实验选新前缀，避免覆盖或混用历史结果。目录不可直接整体上传，尤其注意 code/.env。

```console
cd code
python scripts/run_pipeline.py --mode api --domain hotpot --mas chain --n 5 --seed 41 --prefix probe_new
python scripts/run_pipeline.py --mode api --domain hotpot --mas chain --n 100 --seed 7 --prefix source_new
python scripts/run_textual_bp.py --trace ../results/traces/source_new_baseline.jsonl --prefix bp_new
python scripts/run_fasa.py --trace ../results/traces/source_new_baseline.jsonl --attributions ../results/attributions/source_new_llm_log.jsonl --tb-prompts ../results/bp_new_prompts.json --prefix fasa_new
python scripts/run_fasa_power.py --trace ../results/traces/source_new_baseline.jsonl --tb-prompts ../results/bp_new_prompts.json --fasa-prompts ../results/fasa_new_prompts.json --seeds 99 202 303 --n 100 --prefix confirm_new
python scripts/run_maas.py --n 60 --seed 5 --prefix routing_new
python scripts/run_mnl.py --trace ../results/traces/source_new_baseline.jsonl --attributions ../results/attributions/source_new_llm_log.jsonl --val-seeds 77 404 --val-n 60 --prefix memory_new
python scripts/run_mnl_power.py --notebook ../results/memory_new_notebooks.json --trace ../results/traces/source_new_baseline.jsonl --seeds 501 502 503 --val-n 100 --prefix memory_confirm_new
python scripts/run_controls.py --trace ../results/traces/source_new_baseline.jsonl --tb-prompts ../results/bp_new_prompts.json --old-a confirm_new --prefix audit_new
```

新版按顺序排除来源题、先导题和前序种子。更改先导试验设置时，后续脚本同步传 --pilot-seeds 与 --pilot-n。默认排除提示词试验种子 99 的 20 题，记忆试验种子 77、404 各 60 题。新版本接受 WRONG、NOT OK 等拒绝表达，未解析的判决标记为 UNKNOWN 并保留已有答案。路由简化子图的验证只作记录，只有完整链带修复环。

## 五、报告与提交包

PDF 由 REPORT.md 与 analysis/evidence.json 排版。可选重建需要 Windows 的微软雅黑常规和粗体，以及 reportlab（验证版本 5.0.1）。在项目根目录执行 python code/scripts/render_report.py，更新四张 SVG 和 output/pdf/COE303_FASA.pdf。排版器针对当前十节设计，重写章节后应检查换页与表格宽度。

执行 python code/scripts/package_project.py 可按白名单生成本地压缩包。打包前后各离线复核一次。分发时只保留题库的五个必要字段，保留相同行序。分发包不包含个人配置、旧版快照、无关探针数据或论文 PDF。
