"""MaAS（arXiv:2502.04180, ICML 2025 Oral）机制级简化复现 —— Phase 3 动态结构基线。

机制对应：
  论文：agentic supernet 由操作符/节点组成超网，按查询采样不同复杂度的子结构，
       简单查询分配便宜管线，用自然语言反馈替代 NAS 奖励做搜索。
  本复现：操作符池（decompose / direct_solve / guided_solve / edit /
       weak_verify / strict_verify / repair）+ LLM 难度路由器按查询采样子网：
         easy   → [direct_solve, weak_verify]                      （~2 次调用）
         medium → [decompose, guided_solve, weak_verify]           （~3 次）
         hard   → 完整 4-agent 链 + 严格验证 + 修复环              （~4-7 次）
  规则化采样，不做搜索训练。

与论文差异声明：不学 supernet 参数、无反馈驱动搜索循环、操作符池小、子网手工设计。

gold 结论对比对象：同任务集上"均匀深链"（每题都走 hard 管线）。
MaAS 主张：路由版在成功率不降的前提下显著省成本（尤其 easy/medium 桶）。
"""
from __future__ import annotations

import json

from common.llm import extract_json
from eval.judge import em
from mas.base import Agent, Orchestrator, normalize_verdict
from mas.qa_chain_mas import PROMPTS_QA_CHAIN

ROUTER_PROMPT = (
    "[MaAS-router] You are a difficulty router for a multi-agent QA system. Given a multi-hop "
    "question, estimate how many independent facts must be retrieved and combined. "
    "easy = single fact, phrased as a direct lookup; medium = 2 hops; "
    "hard = 3+ hops or a tricky comparison. "
    'Reply ONLY with JSON: {"difficulty": "easy" | "medium" | "hard", "reason": "<short>"}.')

# 路由器注册进同一提示词注册表（仅 supernet 使用）
PROMPTS_QA_CHAIN.setdefault("router", {"v0": ROUTER_PROMPT})


class SupernetMAS(Orchestrator):
    """按查询难度采样子网的 MaAS 简化版。轨迹记录每次路由与算子执行。"""

    name = "maas_supernet"

    def __init__(self, client, verifier_version: str = "v0", editor_version: str = "v0",
                 max_retries: int = 1, judge=None):
        super().__init__(client)
        self.verifier_version = verifier_version  # 子网共享的验证档（v0 弱 / v1 严）
        self.editor_version = editor_version
        self.max_retries = max_retries
        self.judge = judge or (lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'"))

    # ---- 操作符（复用 QA 链的提示词注册表） ----
    def _call(self, traj, sid_box, agent_name, version, payload, role, answer_key=None):
        agent = Agent(agent_name, PROMPTS_QA_CHAIN[agent_name][version], self.client,
                      prompt_version=version)
        out = agent(sid_box[0], json.dumps(payload, ensure_ascii=False), traj, role=role)
        sid_box[0] += 1
        parsed = extract_json(out)
        value = parsed.get(answer_key) if (answer_key and isinstance(parsed, dict)) else parsed
        if answer_key:
            traj.steps[-1].parsed[answer_key] = value
        return value

    def _verify(self, traj, sid_box, question, answer) -> dict:
        verdict = self._call(traj, sid_box, "verifier", self.verifier_version,
                             {"question": question, "answer": answer}, "verify")
        return normalize_verdict(verdict, traj.steps[-1])

    def run(self, task):
        traj = self.new_traj(task)
        traj.config = {"orchestrator": self.name, "verifier": self.verifier_version,
                       "editor": self.editor_version, "max_retries": self.max_retries}
        question = task.input["question"]
        sid = [0]

        # 1) 难度路由（supernet 采样决策）
        route = self._call(traj, sid, "router", "v0", {"question": question}, "route")
        if not isinstance(route, dict):
            route = {}
        difficulty = route.get("difficulty") if route.get("difficulty") in ("easy", "medium", "hard") \
            else "medium"
        traj.config["difficulty_routed"] = difficulty
        traj.task_meta["routed_difficulty"] = difficulty

        # 2) 按难度采样子网执行
        if difficulty == "easy":
            answer = self._call(traj, sid, "solver", "v0", {"question": question}, "solve", "answer")
            self._verify(traj, sid, question, answer)
        elif difficulty == "medium":
            subqs = self._call(traj, sid, "decomposer", "v0", {"question": question},
                               "decompose", "subquestions")
            answer = self._call(traj, sid, "solver", "v0",
                                {"question": question, "subquestions": subqs or []},
                                "solve", "answer")
            self._verify(traj, sid, question, answer)
        else:  # hard：完整链 + 修复环
            subqs = self._call(traj, sid, "decomposer", "v0", {"question": question},
                               "decompose", "subquestions")
            answer = self._call(traj, sid, "solver", "v0",
                                {"question": question, "subquestions": subqs or []},
                                "solve", "answer")
            answer = self._call(traj, sid, "editor", self.editor_version,
                                {"question": question, "solver_answer": answer}, "edit", "answer")
            verdict = self._verify(traj, sid, question, answer)
            retries = 0
            while verdict.get("verdict") == "WRONG" and retries < self.max_retries:
                retries += 1
                feedback = {"reason": verdict.get("reason", "")}
                if verdict.get("suggestion"):
                    feedback["suggestion"] = verdict["suggestion"]
                answer = self._call(traj, sid, "solver", "v1_repair",
                                    {"question": question, "subquestions": subqs or [],
                                     "feedback": feedback}, "solve", "answer")
                answer = self._call(traj, sid, "editor", self.editor_version,
                                    {"question": question, "solver_answer": answer},
                                    "edit", "answer")
                verdict = self._verify(traj, sid, question, answer)

        traj.final_answer = str(answer)
        traj.success, traj.judge_reason = self.judge(answer, task.expected)
        return traj
