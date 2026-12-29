# COE303 多智能体算法研究课程 · 论文索引

主题：**面向持久化 LLM 多智能体系统的失败感知选择性适配**（Failure-Aware Selective Adaptation for Persistent LLM MAS）。
FASA 是课程**总述主题**而非单篇论文——下表各论文为这条主线各环节的复现对象，主方法由课程自行组装设计（见 ../ROADMAP.md）。

统一约束：**API 调用 + CPU，小规模 mechanism-level reproduction，不训练 backbone。**

| # | 目录 | 论文 | 出处 | 在课程中的角色 | 代码/数据 |
|---|---|---|---|---|---|
| 01 | `01_whowhen_failure_attribution/` | Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM MAS | ICML 2025 Spotlight, [arXiv:2505.00212](https://arxiv.org/abs/2505.00212) | **失败归因模块**（复现对象）：哪个 agent、哪一步导致失败；Who&When 基准 | 数据集见论文页 |
| 02 | `02_textual_backprop/` | Self-Evolving Multi-Agent Systems via Textual Backpropagation | ACL 2026 Findings, [arXiv:2506.09046](https://arxiv.org/abs/2506.09046) | **self-evolution 基线**（复现对象）：把反馈当梯度沿 agent 图反向传播，文本更新 prompt | — |
| 03 | `03_maas_supernet/` | MaAS: Multi-agent Architecture Search via Agentic Supernet | ICML 2025 Oral, [arXiv:2502.04180](https://arxiv.org/abs/2502.04180) | **动态结构基线**（复现对象）：按查询从 supernet 采样不同复杂度的子结构 | [github.com/bingreeky/MaAS](https://github.com/bingreeky/MaAS) |
| 04 | `04_errorprobe/` | Towards Self-Improving Error Diagnosis in MAS (ErrorProbe) | [arXiv:2604.17658](https://arxiv.org/abs/2604.17658) | 可选：**self-improving 语义归因**，可与 01 合并评估 | — |
| 05 | `05_mistake_notebook/` | Mistake Notebook Learning: Batch-Clustered Failures for Training-Free Agent Adaptation | [arXiv:2512.11485](https://arxiv.org/abs/2512.11485) | 可选：**training-free 持久适配基线**：失败聚类成册 + 检索注入 | [github.com/Bairong-Xdynamics/MistakeNotebookLearning](https://github.com/Bairong-Xdynamics/MistakeNotebookLearning) |

补充阅读（未下载，按需自取）：
- Why Do Multi-Agent LLM Systems Fail?（MAST 失败 taxonomy）— arXiv:2503.13657
- AgenTracer: Which Agent Induces Failure — arXiv:2509.03312
