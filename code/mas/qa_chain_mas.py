"""QA 域 4 智能体异构链 MAS：分解 → 求解 → 编辑 → 验证（+失败修复环）。

设计动机：两智能体结构下归因退化（solver 是唯一嫌疑人，瞎猜即命中）。
4 个异构角色让 single_agent / llm_log 两种归因方法都有真实区分度。

gold 推导约定（run_pipeline.derive_gold）：
  沿链找第一个 EM 不通过的"答案承载步"（solve / edit）。
  decomposer 不承载答案，故不作为 gold 根因——但归因方法可以归因给它，
  由此产生的方法-gold 分歧是可研究现象。
"""
from __future__ import annotations

import json

from common.llm import extract_json
from eval.judge import em
from mas.base import Agent, Orchestrator, normalize_verdict

PROMPTS_QA_CHAIN = {
    "decomposer": {
        "v0": "You are DECOMPOSER. Break the multi-hop question into 2-3 simpler sub-questions "
              "that must be answered in order to answer the original. "
              'Reply ONLY with JSON: {"subquestions": ["...", "..."]}.',
    },
    "solver": {
        "v0": "You are SOLVER. You get a multi-hop question and a list of guiding sub-questions. "
              "Answer the ORIGINAL question with a short exact answer "
              "(a name, date, yes/no, or short phrase — no full sentences). "
              'Reply ONLY with JSON: {"answer": "<short answer>"}.',
        "v1_repair": "You are SOLVER (repair mode). Your previous answer was rejected by a verifier "
                     "for the stated reason. Reconsider the question and sub-questions carefully and "
                     'give a corrected short answer. Reply ONLY with JSON: {"answer": "<short answer>"}.',
    },
    "editor": {
        "v0": "You are EDITOR. Given the question and the solver's answer, produce the final "
              "canonical short answer: keep the same entity/meaning, concise, no sentences. "
              'Reply ONLY with JSON: {"answer": "<short answer>"}.',
        # 失败模式均衡变体：激进压缩，会合理地"编辑致错"（供归因基准制造 editor 比例的 gold）
        "v_lossy": "You are EDITOR (aggressive compression). Reduce the solver's answer to its "
                   "absolute minimal head phrase; drop qualifiers, honors, titles and secondary "
                   "words. When unsure, prefer the shorter form. "
                   'Reply ONLY with JSON: {"answer": "<short answer>"}.',
    },
    "verifier": {
        "v0": "You are VERIFIER. Sanity-check the answer. "
              'Reply ONLY with JSON: {"verdict": "OK"}.',  # 弱验证：橡皮图章
        "v1": "You are VERIFIER (strict). Given the question and the proposed answer, "
              "independently re-derive the answer. If your derivation disagrees with the proposal, "
              'or the answer does not directly address the question, reply ONLY with JSON: '
              '{"verdict": "WRONG", "reason": "<why>", "suggestion": "<your answer>"}. '
              'Otherwise reply ONLY with JSON: {"verdict": "OK"}.',
    },
}


class QAChainMAS(Orchestrator):
    name = "qa_chain"

    def __init__(self, client, solver_version: str = "v0",
                 solver_repair_version: str = "v1_repair",
                 verifier_version: str = "v0", editor_version: str = "v0",
                 max_retries: int = 1, judge=None, solver_context_fn=None):
        super().__init__(client)
        self.solver_version = solver_version
        self.solver_repair_version = solver_repair_version
        self.verifier_version = verifier_version
        self.editor_version = editor_version
        self.max_retries = max_retries
        self.judge = judge or (lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'"))
        # inference-time 上下文注入（MNL/FASA-M）：task → 额外 payload（如检索到的失败笔记）
        self.solver_context_fn = solver_context_fn
        for role, version in (("solver", solver_version), ("solver", solver_repair_version),
                              ("editor", editor_version), ("verifier", verifier_version)):
            if version not in PROMPTS_QA_CHAIN[role]:
                raise ValueError(f"Unregistered prompt: {role}/{version}")

    def run(self, task) -> "Trajectory":
        traj = self.new_traj(task)
        traj.config = {"orchestrator": self.name,
                       "decomposer": "v0", "solver": self.solver_version,
                       "editor": self.editor_version, "verifier": self.verifier_version,
                       "max_retries": self.max_retries}
        question = task.input["question"]
        ctx = dict(self.solver_context_fn(task)) if self.solver_context_fn else {}
        sid = 0

        def call(agent_name: str, version: str, payload: dict, role: str,
                 answer_key: str | None = None):
            nonlocal sid
            agent = Agent(agent_name, PROMPTS_QA_CHAIN[agent_name][version], self.client,
                          prompt_version=version)
            out = agent(sid, json.dumps(payload, ensure_ascii=False), traj, role=role)
            sid += 1
            parsed_out = extract_json(out)
            if role == "verify":
                return out, normalize_verdict(parsed_out, traj.steps[-1])
            value = parsed_out.get(answer_key) if isinstance(parsed_out, dict) else None
            if answer_key:
                traj.steps[-1].parsed[answer_key] = value
            return out, value

        _, subqs = call("decomposer", "v0", {"question": question}, "decompose", "subquestions")
        _, s_answer = call("solver", self.solver_version,
                           {"question": question, **ctx, "subquestions": subqs or []},
                           "solve", "answer")
        _, e_answer = call("editor", self.editor_version,
                           {"question": question, "solver_answer": s_answer}, "edit", "answer")
        _, verdict = call("verifier", self.verifier_version,
                          {"question": question, "answer": e_answer}, "verify")

        retries = 0
        while isinstance(verdict, dict) and verdict.get("verdict") == "WRONG" and retries < self.max_retries:
            retries += 1
            feedback = {"reason": verdict.get("reason") or "Verifier rejected the previous answer.",
                        "previous_answer": e_answer}
            if verdict.get("suggestion"):
                feedback["suggestion"] = verdict["suggestion"]
            _, s_answer = call("solver", self.solver_repair_version,
                               {"question": question, **ctx, "subquestions": subqs or [],
                                "feedback": feedback}, "solve", "answer")
            _, e_answer = call("editor", self.editor_version,
                               {"question": question, "solver_answer": s_answer}, "edit", "answer")
            _, verdict = call("verifier", self.verifier_version,
                              {"question": question, "answer": e_answer}, "verify")

        traj.final_answer = str(e_answer)
        traj.success, traj.judge_reason = self.judge(e_answer, task.expected)
        return traj
