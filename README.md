# COE303 · 失败感知选择性适配

**Failure-Aware Selective Adaptation for Persistent LLM Multi-Agent Systems**

本科科研课程项目。多智能体问答失败后，能否根据错误来源只更新相关角色，并把经验带到之后的任务？本项目在闭卷 HotpotQA 上实现四种机制，检验归因是否改变决策、决策是否改善结果，以及额外开销是否值得。

## 阅读顺序

- [成果展示页（录屏/演示 HTML）](docs/index.html) · [答辩讲稿与追问](DEFENSE.md)
- [十页报告 PDF](output/pdf/COE303_FASA.pdf) · [可编辑 Markdown](REPORT.md)
- [运行说明与复核方法](code/README.md) · [原始统计](analysis/evidence.json)
- [同题双故障诊断](results/review/matched_summary.json) · [补跑重试](results/review/repair_summary.json)
- [跨批次实测](results/review/stream_summary.json) · [编辑器对照](results/review/editor_summary.json)

## 主要发现

- 在 72 对同题的求解与编辑错误中，日志判官命中 81/144 条。两个角色的召回率相差很大，分别为 94.4% 和 18.1%。
- 在独立抽取的 96 道题中，首批 16 题初始化，后 80 题评分。归因选择与固定改求解器都答对 30 题，前者新增 50 次归因调用。未更新基线答对 28 题。
- 从 8 条笔记逐批增加到 37 条，答对 29 题，冻结初始笔记答对 30 题。只有一条短任务流，尚无稳定提升的证据。

## 离线验证

推荐使用 Python 3.13 和 code/requirements.txt 所列依赖。在项目根目录执行以下命令。

```console
python -m pip install -r code/requirements.txt
python code/scripts/verify.py
```

依赖已安装时只需第二条命令。它会禁止模型联网请求，在分发包中检查文件哈希，然后执行单元测试，复算历史统计，逐条重放四组新增实验，并核对报告中的主要表格。无需密钥、GPU 或付费调用。代码使用项目内相对路径，不依赖作者电脑上的目录。

项目只使用 API 与 CPU，不更新模型参数。历史汇总、事后排重和新题验证采用不同协议，不合并计算总成功率。报告与复核说明列明了比较范围和已知限制。
