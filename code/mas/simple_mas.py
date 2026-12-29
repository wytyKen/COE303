"""最小可用 MAS：Solver-Verifier + 失败重试。

PROMPTS 注册表即"适配作用面"：
- Phase 2 (Textual Backprop) 的文本梯度更新写到这里
- Phase 4 (FASA) 的选择性适配 = 依据归因结果只升级被归因 agent 的 prompt_version
换任务域时只需换 PROMPTS 与编排逻辑，schema/评估不变。
"""
from __future__ import annotations

import json

from common.llm import extract_json
from mas.base import Agent, Orchestrator

PROMPTS = {
    "solver": {
        "v0": "[MOCK:solver] You are SOLVER. Evaluate the arithmetic expression. "
              'Reply ONLY with JSON: {"answer": <int>}.',
        "v1_repair": "[MOCK:solver] You are SOLVER (repair mode). You previously failed. "
                     "Re-evaluate the full expression carefully, respecting operator precedence. "
                     'Reply ONLY with JSON: {"answer": <int>}.',
    },
    "verifier": {
        "v0": "[MOCK:verifier] You are VERIFIER. Sanity-check the solver answer. "
              'Reply ONLY with JSON: {"verdict": "OK"}.',  # 弱验证：橡皮图章
        "v1": "[MOCK:verifier v1] You are VERIFIER (strict). Independently recompute the expression, "
              'compare with the solver answer. Reply ONLY with JSON: '
              '{"verdict": "OK" | "WRONG", "expected": <int if wrong>}.',
    },
}


class SolverVerifierMAS(Orchestrator):
    name = "solver_verifier"

    def __init__(self, client, solver_version: str = "v0",
                 solver_repair_version: str = "v1_repair",
                 verifier_version: str = "v0", max_retries: int = 1, judge=None):
        super().__init__(client)
        self.solver_version = solver_version
        self.solver_repair_version = solver_repair_version
        self.verifier_version = verifier_version
        self.max_retries = max_retries
        self.judge = judge or (lambda ans, exp: (
            ans is not None and ans == exp, f"expected {exp}, got {ans}"))

    def run(self, task) -> "Trajectory":
        traj = self.new_traj(task)
        traj.config = {"orchestrator": self.name,
                       "solver": self.solver_version,
                       "verifier": self.verifier_version,
                       "max_retries": self.max_retries}
        expr = task.input["expression"]
        sid = 0

        def solve(feedback: dict | None) -> tuple[str, int | None]:
            nonlocal sid
            payload = {"expression": expr}
            if feedback:
                payload["feedback"] = feedback
            version = self.solver_repair_version if feedback else self.solver_version
            agent = Agent("solver", PROMPTS["solver"][version], self.client, prompt_version=version)
            out = agent(sid, json.dumps(payload), traj, role="solve")
            sid += 1
            parsed_out = extract_json(out)
            answer = parsed_out.get("answer") if isinstance(parsed_out, dict) else None
            traj.steps[-1].parsed["answer"] = answer
            return out, answer

        def verify(answer) -> dict:
            nonlocal sid
            agent = Agent("verifier", PROMPTS["verifier"][self.verifier_version], self.client,
                          prompt_version=self.verifier_version)
            out = agent(sid, json.dumps({"expression": expr, "answer": answer}), traj, role="verify")
            sid += 1
            parsed_out = extract_json(out)
            verdict = parsed_out if isinstance(parsed_out, dict) else {"verdict": "OK"}
            if "verdict" not in verdict:
                verdict = {"verdict": "OK"}  # 解析失败按弱验证放行，如实记录
            traj.steps[-1].parsed["verdict"] = verdict.get("verdict")
            if "expected" in verdict:
                traj.steps[-1].parsed["expected"] = verdict["expected"]
            return verdict

        _, answer = solve(None)
        verdict = verify(answer)
        retries = 0
        while verdict.get("verdict") == "WRONG" and retries < self.max_retries:
            retries += 1
            _, answer = solve({"expected": verdict.get("expected"),
                               "reason": verdict.get("reason", "")})
            verdict = verify(answer)

        traj.final_answer = str(answer)
        traj.success, traj.judge_reason = self.judge(answer, task.expected)
        return traj
