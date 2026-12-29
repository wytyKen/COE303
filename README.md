# COE303 · 失败感知选择性适配（FASA）

**Failure-Aware Selective Adaptation for Persistent LLM Multi-Agent Systems**

> 本科科研课程项目 · 全程 **API + CPU、零参数训练** · 闭卷 HotpotQA 四角色多智能体链 · 全部 **2,081 条**模型响应支持一键离线复核。

多智能体问答系统跨任务持续运行时，能否用**失败归因**（谁错、哪步错）驱动**低成本的选择性适配**，让后续任务受益？本项目在统一闭卷 HotpotQA 基准上完成了 **5 项机制级复现**与原创选择性策略（FASA / FASA-M），并通过同题双故障、反事实单步修复与跨批次顺序实验，系统检验了 **“定位错误 → 改变决策 → 挽回最终结果 → 成本划算”** 整条因果链。

---

## 快速入口

- **录屏与演示页**：[交互式 HTML 展示页](docs/index.html)（支持 `F` 全屏、`N` 演讲提词、`H` 录屏纯净模式、`O` 总览）· [答辩讲稿与追问](DEFENSE.md)
- **正式课程报告**：[十二页排版报告 PDF](output/pdf/COE303_FASA.pdf) · [可编辑源码 REPORT.md](REPORT.md)
- **复盘与复现说明**：[结项评估 STATUS.md](STATUS.md) · [复现与脚本指南 code/README.md](code/README.md) · [论文精读索引 papers/README.md](papers/README.md)

---

## 复现矩阵与核心实证发现

| 机制 / 来源 | 本项目实现 | 核心实测结果 |
|---|---|---|
| **Who&When**（ICML 2025） | 整份压缩日志、逐步判错、隐去内容 + 72 对同题双故障遮蔽诊断 | 自然失败中固定猜求解器命中 **73/75**；平衡双故障中 `llm_log` 命中 **81/144（56.3%）**，求解器召回 **94.4%**，编辑器仅 **18.1%**（p = 0.035） |
| **ErrorProbe**（arXiv 2026） | MAST 异常分类（FC1/FC2/FC3）+ 症状逆向回溯 + Investigator/Arbiter 裁决 | 72 对双故障命中 **81/144（56.3%）**（求解器 **95.8%**、编辑器 **16.7%**），与 `llm_log` 10 升 10 降（p = 1.0），验证无工具闭卷提示分解无法消除事实盲区 |
| **Textual BP & FASA**（ACL 2026F + 原创） | 失败批评单轮改写、四角色组合消融 + 独立 96 题（后 80 题评分）顺序选择 | 归因 50 票中 47 票指求解器，5 批全选求解器；与固定改求解器同为 **30/80**（基线 **28/80**），但多花 **+67.0% token**（86,452 vs 51,753） |
| **MNL**（arXiv 2026） | 失败聚类入册、词面 top-3 检索注入 + 跨批从 8 条增至 37 条 | 后 64 题中 **48 题**检索内容变化、**14 题**答案改变，但总分 **29/80** 未超冻结首批笔记（**30/80**） |
| **MaAS**（ICML 2025） | 按题难度路由 3 种手工子图（易 8 / 中 45 / 难 7），计入路由自身开销 | 60 题 **34/60** vs 固定深链 **32/60**（p = 0.500），仅少 1 次调用（239 vs 240），总 token 反增 **+2.3%** |
| **反事实单步挽回**（扩展实测） | 144 条双故障 + 52 条自然失败盲态单步修求解器 vs 修编辑器 | 可挽回性极端不对称（编辑错 **72.2%** vs 求解错 **1.4%** / 自然流 **11.5%**）；**零诊断成本的答案变化规则**在双故障（**53/53**，560 tok/次）与自然失败（**6/6**）均达 **100% 单步上限** |

**题型拆解（80 题独立评分集）**：闭卷难点集中在多跳 `bridge`（62 题，基线 EM **22.6%**，提示词更新集中在此 +2 题，验证器更新将 bridge F1 提升 +5.6pp），而 `comparison`（18 题）基线已达 **77.8%**。

---

## 一键离线复核（无需 API 密钥与 GPU）

推荐使用 Python 3.13 和 `code/requirements.txt` 所列依赖，在项目根目录执行：

```console
python -m pip install -r code/requirements.txt
python code/scripts/verify.py
```

脚本会显式**禁用一切联网请求**，依次执行：
1. 全部单元测试（重试解析、提示词版本、遮蔽防泄漏、跨批时间隔离、ErrorProbe 与反事实修复逻辑）；
2. 复算历史配对统计、去重边界与六组对照（1,800 次运行）；
3. 离线重放核心四组补实验（1,205 条响应）与三组扩展研究（ErrorProbe 288 条 + 反事实修复 588 条 + 离线深度分析），逐项核对 `REPORT.md` 表格。

---

## 仓库结构

```text
COE303/
├── README.md                  ← 项目总览（本文件）
├── REPORT.md                  ← 十二页完整课程报告（Markdown 源码）
├── DEFENSE.md                 ← 演示讲稿与追问准备
├── STATUS.md / ROADMAP.md     ← 结项复盘与原始立项路线图
├── docs/index.html            ← 10 页交互式成果展示页（可直接用于录屏或 GitHub Pages）
├── output/pdf/COE303_FASA.pdf ← 十二页排版正式报告 PDF
├── analysis/                  ← 汇总统计 evidence.json 与 5 张矢量图 SVG
├── notes/                     ← 5 篇论文精读与 FASA 设计笔记
├── papers/README.md           ← 论文索引与 arXiv / 会议链接
├── data/                      ← 精简 5 列 HotpotQA 验证集（7,405 题，保留原始行序）
├── results/                   ← 全部可复核轨迹、归因、对照与补实验记录（2,081 条响应）
└── code/
    ├── failure_attribution/   ← Who&When 归因实现
    ├── baseline_errorprobe/   ← ErrorProbe（MAST + 逆向回溯 + Investigator/Arbiter）
    ├── baseline_textual_bp/   ← Textual Backpropagation 自进化基线
    ├── baseline_maas/         ← MaAS 动态路由简化实现
    ├── baseline_mnl/          ← Mistake Notebook Learning 持久记忆基线
    ├── mas/                   ← 四角色问答链与顺序流执行器
    ├── eval/ & common/        ← 评分、配对统计检验、内容寻址离线日志 Journal
    ├── scripts/               ← 实验入口、review.py、run_extensions.py、render_report.py、verify.py
    └── tests/                 ← 回归与防泄漏单元测试
```

项目严格遵守 **API + CPU、不更新模型参数** 约束；历史汇总、事后排重、独立新题流与反事实修复采用不同协议，均分开报告、不合并计算总成功率。
