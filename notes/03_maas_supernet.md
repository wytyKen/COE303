> 这是实验当时的阅读和阶段记录，文中旧结论及待办已由[定稿](../REPORT.md)和[结项核查](../STATUS.md)取代。路由共调用 239 次，固定深链 240 次。总 token 增加 2.3%。同题精确检验 p = 0.500。不同路径的题目难度不同，分桶均值无法隔离某个角色的因果效果。

# 03 · MaAS: Multi-agent Architecture Search via Agentic Supernet

出处：Zhang et al., ICML 2025 Oral, arXiv:2502.04180。PDF：`papers/03_maas_supernet/`
状态：Phase 3 简化复现首轮已跑（数字见 §5）。

## 1. 一句话
把 NAS 引入 MAS：构建 agentic supernet（操作符/节点超网），按查询**采样**不同复杂度的子结构——简单查询走便宜管线，难查询走重管线——用自然语言反馈替代 NAS 奖励做搜索。

## 2. 解决什么问题
固定 MAS 结构对简单查询过度开销、对难查询能力不足。MaAS 主张"结构应随查询自适应"，在成功率持平下大幅降本。

## 3. 方法机制（论文）
supernet 参数化操作符组合；每次前向按查询采样子网执行；用 LLM 生成的自然语言性能反馈更新 supernet 分布（替代可微奖励）；收敛后按查询采样子网服务。

**论文设定（§4.1、Algorithm 1、Table 1/3/4）**：基座 gpt-4o-mini（0718）；超网 L=4 层、每查询采样 K=4 次；
在**训练集上逐查询迭代**：采样→执行→算损失→文本梯度与 prompt 梯度→**更新采样分布 π 与算子 Θ**；
MATH 上训练成本 305 万 prompt token / $3.39 / 53 分钟。主结果（Table 1，均值 77.50→83.59）对比的是**单智能体 CoT 等基线**；
与我们直接对应的消融是 Table 4 的 w/o ∇_Θ L（去掉文本梯度）：MATH 51.82→48.23（−3.6pp）。
Figure 6 的采样工作流含 Debate / Ensemble / Self-consistency / Refine / Tool Use / Web search 等重算子——深网很贵，路由才有省头。

## 4. 复现协议（简化声明）
- 操作符池：decompose / direct_solve / guided_solve / edit / weak_verify / strict_verify / repair（复用 QA 链提示词注册表）
- 路由器：LLM 按查询估计跳数难度 → easy(2 调用) / medium(3) / hard(完整 4-agent 链+修复环, 4-7)
- 不学 supernet 参数、无搜索循环（声明为规则化采样的机制级对照）
- 对照：同任务集均匀深链（同验证档 v1，只差"路由"这一个变量）；路由调用的成本计入 supernet
- 代码：`baseline_maas/supernet.py`、`scripts/run_maas.py`

## 5. 复现数字（2026-10-21，n=60, seed 5, deepseek-flash）

| | 成功率 | 平均调用/题 |
|---|---|---|
| supernet 路由 | **56.7%** | 3.98 |
| 均匀深链 | 53.3% | 4.00 |

路由分布：easy 8 / medium 45 / hard 7。分桶成功率：easy 62.5%（3 调用）、medium 60.0%（4 调用）、hard 28.6%（5 调用）。

## 6. 机制发现与批判（课程可深挖）
1. **成本没省下来（3.98 vs 4.00）**：路由收益被三件事吃掉——路由器自身 +1 调用；medium 子网(3+1=4)与深链(4)等价；hard 桶反而更贵。MaAS 省成本的前提是**深链足够贵**（辩论/工具/长管线）且**easy 查询占比高**——我们的深链只有 4 调用、HotpotQA-hard 分布 75% 是 medium，两个前提都不满足。**这是机制成立的边界条件**，比数字本身更有价值。
2. 成功率 +3.4pp（n=60 噪声带边缘但方向为正）：medium 子网砍掉 editor + 弱验证没掉点，说明编辑器/严格验证在该域的边际贡献低——与朴素适配实验 (+1pp) 互相印证。
3. hard 桶成功率仅 28.6%：困难查询无论走什么结构都难——结构自适应解决不了能力缺口，呼应 Who&When 的发现（失败主要是 solver 知识错误）。
4. 论文的搜索循环（反馈驱动 supernet 更新）未复现；若做，"用哪个反馈信号更新路由器"与 FASA 的适配决策在机制上同构。
