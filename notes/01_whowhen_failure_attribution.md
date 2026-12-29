> 这是实验当时的阅读和阶段记录，文中旧结论及待办已由[定稿](../REPORT.md)和[结项核查](../STATUS.md)取代。合并后的 75 条代理标签中有 73 条属于求解器，其余两条都涉及求解器截断。激进编辑器配置未实际生效。逐步法与 ±1 已实现。

# 01 · Who&When：Which Agent Causes Task Failures and When?

出处：Zhang et al., ICML 2025 Spotlight, arXiv:2505.00212。PDF：`papers/01_whowhen_failure_attribution/`
状态：Phase 1 复现进行中（本文笔记含协议对齐分析）。

## 1. 一句话
提出"自动化失败归因"研究方向：自动识别 LLM MAS 中**哪个 agent**（failure-responsible agent）**在哪一步**（decisive error step）导致任务失败；发布 Who&When 基准（127 个 MAS 的失败日志 + 三轮人工标注，184 个标注任务）。

## 2. 解决什么问题
MAS 迭代改进依赖人工看日志找责任 agent，成本高且依赖领域专家。现有 benchmark 只评最终结果（SWE-Bench 等），失败归因无人自动化。本文把归因形式化为：找 (i*, t*) 使得"修正该步动作后任务由失败翻转为成功"，并取**时间最早的** (i*, t*) 为主因。

## 3. 方法机制（判定方法，非训练方法）
三个 LLM-as-judge 方法，可独立或组合：
1. **All-at-once**：一次给完整失败日志 → 直接输出 (agent, step)。agent 级最准。
2. **Step-by-Step**：按时间步逐个呈现日志，逐步判断"这步是否出错"，出错即止。step 级最准。
3. **Binary Search**：先判断错误在前半/后半段日志，二分迭代。介于两者之间。
4. **Hybrid**（§4.7）：先用 All-at-once 定 agent，再用 Step-by-Step 在该 agent 动作内定 step——双指标最好（57.02 / 12.28）但 token 成本最高。

## 4. 实验协议（复现对齐点）
- **数据**：127 个系统（CaptainAgent@GPT-4o 自动生成于 GAIA/AssistantBench + 手工 Magentic-One），每条含 query / 完整失败日志 / 系统信息 / 标注（agent + step + 自然语言理由）。
- **指标**：Agent-Level Accuracy；Step-Level Accuracy；Step-Level with Tolerance ±k（±5 时 All-at-once 升至 43.10）。
- **判分场景**：With/Without Ground Truth（query 有无标准答案）。
- **关键数字**（GPT-4o）：agent 级 All-at-once 51–55%（random 仅 12–29%）；step 级仅 3.5–25.5%；DeepSeek R1 判官反而 3/4 场景不如 GPT-4o；给 prompt 加推理机制显著涨点。

**我们的小规模替代与差异声明**：
| 论文 | 我们的复现 | 差异 |
|---|---|---|
| GAIA/AssistantBench 真实工具调用轨迹 | HotpotQA 多跳问答，4 智能体链（分解→求解→编辑→验证），无外部工具 | 任务域不同；轨迹更短 |
| 三轮人工标注 gold（3 专家 ×3 轮） | **程序化 gold**：沿链第一个 EM 不通过的答案承载步（solve/edit） | 客观可复核，但只覆盖"答案错误"型失败；decomposer 的误导不进 gold |
| All-at-once / Step-by-Step / Binary Search | `llm_log` ≈ All-at-once；`single_agent` = 无内容消融（弱基线） | Step-by-Step、Binary Search、Hybrid、±tolerance **未实现**，Phase 1 后续补 |
| 判官 GPT-4o | deepseek-flash（max_tokens 8192，思考型截断已处理） | 判官与执行者同模型，可能存在自偏好 |

## 5. 与本项目的接口
- 已实现：`code/failure_attribution/attribute.py`（双方法）、`code/eval/metrics.py`（agent/step/joint 准确率）、gold 推导（`run_pipeline.derive_gold`）。
- 复现数字（2026-10-21 更新，deepseek-flash，判官=执行者同模型，三种方法）：

  | 条件 | 基线 EM | single_agent | llm_log | step_by_step |
  |---|---|---|---|---|
  | 2-agent simple, n=50 (hp50c) | 54% | 95.5%（退化） | 68.2% | — |
  | 4-agent chain, n=100 (chain100) | 54% | 86.7% | 77.8% | 37.8%（±1: 57.8%） |
  | chain + 激进编辑器, n=50 (chain50_lossy) | 38% | 93.3% | 66.7% | 40.0%（±1: 63.3%） |
  | **合并均衡集** (150 轨迹, 75 可评分) | — | **89.3%** (±1: 92%) | **73.3%** (±1: 78.7%) | **38.7%** (±1: 60%) |

  - **错误模式**：single_agent 的高分靠"末位偏置"启发式；llm_log 错误约半数是"无人有错"式拒绝（归因歧义），其余归 verifier（"该拦没拦"责任观）；step_by_step 把错撒到全角色（editor 7/verifier 19/decomposer 2），16/46 一路未标记而默认末步
  - **与论文趋势的对照**：论文 All-at-once 赢 agent 级、Step-by-Step 赢 step 级，且优势来自长日志（93–130 步）下的"大海捞针"效应；我们日志 ≤7 步，All-at-once（llm_log）两项通吃、Step-by-Step 反而过标良性步——**短日志机制下论文的 trade-off 不成立**，这是协议差异的实质结论
  - **负面发现**：v_lossy 激进编辑器 31 失败中仅 1 条 editor 致错——HotpotQA EM 归一化对压缩式改写高度鲁棒，失败模式均衡目的未达成；后续若要均衡需换注入方式（如实体丢弃）
  - 朴素适配对照（verifier v0→v1）：+1pp（54→55）/ +2pp（38→40），均噪声级
- 待实现：Step-by-Step、Binary Search、Hybrid 方法；±tolerance 指标；与论文 Table 1 的同表对比。

## 6. 疑问与批判（课程可深挖）
1. **decisive error 的"可修正性"定义**依赖反事实实验（改一步看是否翻正）；我们的 EM-gold 是它的廉价近似。歧义案例（"solver 答错" vs "verifier 没拦住"）论文如何裁决？——标注轮次里的共识机制值得对照。
2. **判官-执行者同源偏差**：我们用同款模型既跑 MAS 又做归因，论文用独立 GPT-4o 判官。自偏好是否系统性抬分/压分？
3. 论文 Finding 2（增量处理利于 step 级）暗示：**归因方法与下游适配策略应当联合设计**——Step-by-Step 找到的"错误边界"可能正是选择性适配的"作用面边界"。这是通往 FASA 主线的桥。
4. R1 判官不如 GPT-4o 的反直觉结果提示：归因能力 ≠ 推理能力，可能与"承认同事出错"的社会性偏差有关。
