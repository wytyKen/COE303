"""Textual Backprop baseline（Agentic Neural Networks, arXiv:2506.09046, ACL'26 Findings）
机制级简化复现 —— Phase 2 self-evolution 基线。

机制对应：
  论文：答案节点算 loss → 沿 agent 图反向传播"文本梯度" → 更新各 agent 提示词 → 自进化
  本复现：失败轨迹（来自归因产物）→ 对目标 agent 生成批评性文本梯度 → LLM 重写其提示词
        → 新版本注册进 PROMPTS 注册表（v_bp1）→ 在独立验证集上对比新旧成功率

与论文的差异声明（小规模机制级）：
  - 固定链式图，不学图结构；只更新 system prompt，不动工具/记忆
  - 无论文的全局-局部双层更新，只做单层；轮次默认 1
  - 每个角色只取候选池前 3 个步骤。FASA 先按归因筛选候选池。
"""
from __future__ import annotations

import json

from common.llm import extract_json

GRADIENT_PROMPT = (
    "You are a meta-optimizer performing TEXTUAL BACKPROPAGATION. You see an agent's "
    "execution records for 1-3 steps where the overall system FAILED (the agent may or may not "
    "be the root cause). Write a textual gradient: concrete, actionable criticism of the prompt — "
    "what instructions are missing, ambiguous, or misleading, given these failures. "
    'Reply ONLY with JSON: {"gradient": "<2-4 sentences>"}.')

UPDATE_PROMPT = (
    "You are a prompt engineer performing a gradient step. You get an agent's current system "
    "prompt and a textual gradient (criticism). Rewrite the prompt incorporating the criticism: "
    "keep it the same role/format, make instructions more precise and robust to the failure "
    "patterns. Output ONLY the improved prompt body, same output-format contract as before. "
    'Reply ONLY with JSON: {"new_prompt": "<full rewritten prompt>"}.')


class TextualBackprop:
    def __init__(self, client):
        self.client = client

    def _ask(self, system: str, payload: dict, key: str) -> str | None:
        resp = self.client.chat([{"role": "system", "content": system},
                                 {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
        parsed = extract_json(resp.content)
        return parsed.get(key) if isinstance(parsed, dict) else None

    def compute_gradients(self, failures: list, target_agents: list[str],
                          samples_per_agent: int = 3) -> dict[str, str]:
        """对每个目标 agent：取其涉及失败的步骤样本 → 文本梯度。"""
        gradients = {}
        for agent in target_agents:
            samples = []
            for tr in failures:
                for s in tr.steps:
                    if s.agent == agent and len(samples) < samples_per_agent:
                        samples.append({"step_id": s.step_id,
                                        "input": s.messages[-1]["content"][:300],
                                        "output": s.output[:300]})
            if not samples:
                continue
            g = self._ask(GRADIENT_PROMPT, {"role": agent, "step_examples": samples}, "gradient")
            if g:
                gradients[agent] = g
        return gradients

    def apply_gradients(self, current_prompts: dict[str, str],
                        gradients: dict[str, str]) -> dict[str, str]:
        """当前提示词 + 梯度 → 重写版提示词。返回 {agent: new_prompt}。"""
        updated = {}
        for agent, grad in gradients.items():
            if agent not in current_prompts:
                continue
            new = self._ask(UPDATE_PROMPT, {"current_prompt": current_prompts[agent],
                                            "gradient": grad}, "new_prompt")
            if new:
                updated[agent] = new
        return updated
