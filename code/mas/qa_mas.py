"""QA 域 Solver-Verifier MAS（多跳问答）。

与算术版同构，但注意：真实场景 verifier 没有 gold 访问权，
v1 严格档通过独立重推导做自洽性检查（因此有自己的漏检/误检率——这正是研究现象）。
"""
from __future__ import annotations

import json

from eval.judge import em
from common.llm import extract_json
from mas.base import Agent, Orchestrator, normalize_verdict

PROMPTS_QA = {
    "solver": {
        "v0": "You are SOLVER. Answer the multi-hop question with a short, exact answer "
              "(a name, date, yes/no, or short phrase — no full sentences). "
              'Reply ONLY with JSON: {"answer": "<short answer>"}.',
        "v1_repair": "You are SOLVER (repair mode). Your previous answer was rejected by a verifier "
                     "for the stated reason. Re-read the question, reconsider carefully, and give a "
                     'corrected short answer. Reply ONLY with JSON: {"answer": "<short answer>"}.',
    },
    "verifier": {
        "v0": "You are VERIFIER. Sanity-check the answer. "
              'Reply ONLY with JSON: {"verdict": "OK"}.',  # 弱验证：橡皮图章
        "v1": "You are VERIFIER (strict). You are given a question and a proposed answer. "
              "Independently re-derive the answer step by step. If your derivation disagrees with "
              'the proposed answer, or the answer does not directly address the question, reply ONLY '
              'with JSON: {"verdict": "WRONG", "reason": "<why>", "suggestion": "<your answer>"}. '
              'Otherwise reply ONLY with JSON: {"verdict": "OK"}.',
    },
}


class QASolverVerifierMAS(Orchestrator):
    name = "qa_solver_verifier"

    def __init__(self, client, solver_version: str = "v0",
                 solver_repair_version: str = "v1_repair",
                 verifier_version: str = "v0", max_retries: int = 1,
                 judge=None):
        super().__init__(client)
        self.solver_version = solver_version
        self.solver_repair_version = solver_repair_version
        self.verifier_version = verifier_version
        self.max_retries = max_retries
        self.judge = judge or (lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'"))

    def run(self, task) -> "Trajectory":
        traj = self.new_traj(task)
        traj.config = {"orchestrator": self.name,
                       "solver": self.solver_version,
                       "verifier": self.verifier_version,
                       "max_retries": self.max_retries}
        question = task.input["question"]
        sid = 0

        def solve(feedback: dict | None) -> tuple[str, str | None]:
            nonlocal sid
            payload = {"question": question}
            if feedback:
                payload["feedback"] = feedback
            version = self.solver_repair_version if feedback else self.solver_version
            agent = Agent("solver", PROMPTS_QA["solver"][version], self.client, prompt_version=version)
            out = agent(sid, json.dumps(payload, ensure_ascii=False), traj, role="solve")
            sid += 1
            parsed_out = extract_json(out)
            answer = parsed_out.get("answer") if isinstance(parsed_out, dict) else None
            traj.steps[-1].parsed["answer"] = answer
            return out, answer

        def verify(answer) -> dict:
            nonlocal sid
            agent = Agent("verifier", PROMPTS_QA["verifier"][self.verifier_version], self.client,
                          prompt_version=self.verifier_version)
            out = agent(sid, json.dumps({"question": question, "answer": answer},
                                        ensure_ascii=False), traj, role="verify")
            sid += 1
            parsed_out = extract_json(out)
            verdict = normalize_verdict(parsed_out, traj.steps[-1])
            for k in ("reason", "suggestion"):
                if verdict.get(k):
                    traj.steps[-1].parsed[k] = verdict[k]
            return verdict

        _, answer = solve(None)
        verdict = verify(answer)
        retries = 0
        while verdict.get("verdict") == "WRONG" and retries < self.max_retries:
            retries += 1
            feedback = {"reason": verdict.get("reason", "")}
            if verdict.get("suggestion"):
                feedback["suggestion"] = verdict["suggestion"]
            _, answer = solve(feedback)
            verdict = verify(answer)

        traj.final_answer = str(answer)
        traj.success, traj.judge_reason = self.judge(answer, task.expected)
        return traj
