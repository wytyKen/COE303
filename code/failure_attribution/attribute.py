"""失败归因方法 —— 对应 Who&When (arXiv:2505.00212) 的判定方法：
- llm_log：给完整压缩日志，问"哪个 agent、哪一步"（≈ 论文 All-at-once）
- step_by_step：按时间步逐个呈现日志、逐步判断是否出错，出错即止（论文方法 2，step 级最优）
- single_agent：只给 agent 时序（无内容消融，弱基线；论文无此法）

方法产物统一为 {traj_id, method, agent, step_id, reason}，
与 task_meta.fault_injection 里的 gold 比对（程序化 gold，见 notes/01）。
"""
from __future__ import annotations

import json

from common.llm import extract_json
from common.schema import Trajectory

SINGLE_AGENT_PROMPT = ("[MOCK:attributor] You are FAILURE ATTRIBUTOR (single-agent view). "
                       "Given only the sequence of agents involved in a failed task, "
                       'decide which agent caused the failure. Reply ONLY with JSON: '
                       '{"agent": "<name>", "step_id": <int>, "reason": "<short>"}.')

LLM_LOG_PROMPT = ("[MOCK:attributor] You are FAILURE ATTRIBUTOR (full-log view). "
                  "You see each step's input/output. Independently recompute any verifiable step, "
                  "find the first step whose output is wrong, and attribute the failure. "
                  'Reply ONLY with JSON: {"agent": "<name>", "step_id": <int>, "reason": "<short>"}.')

STEP_BY_STEP_PROMPT = ("[MOCK:attributor] You are FAILURE ATTRIBUTOR inspecting a multi-agent execution log one step "
                       "at a time. You get the task, the log prefix up to and including the current "
                       "step. Decide whether THE CURRENT STEP contains a mistake that will lead the "
                       'system to ultimate failure. Reply ONLY with JSON: '
                       '{"mistake": true | false, "agent": "<name if mistake>", "reason": "<short>"}. '
                       "If the current step looks fine, reply mistake=false.")


def _log_steps(traj: Trajectory, with_content: bool) -> list[dict]:
    out = []
    for s in traj.steps:
        item = {"step_id": s.step_id, "agent": s.agent,
                "role": s.parsed.get("_role", ""), "prompt_version": s.prompt_version}
        if with_content:
            item["input"] = s.messages[-1]["content"][:300]
            item["output"] = s.output[:300]
            item["parsed"] = {k: v for k, v in s.parsed.items() if not k.startswith("_")}
        else:
            item["input"] = ""  # single-agent 模式不给内容
        out.append(item)
    return out


def attribute_step_by_step(traj: Trajectory, client) -> dict:
    """论文方法 2：逐步判断，出错即止。每步一次调用（多调用成本换 step 级精度）。"""
    steps = _log_steps(traj, with_content=True)
    task_ctx = {"task_input": traj.task_input[:400], "final_answer": traj.final_answer,
                "outcome": "failure"}
    for s in steps:
        prefix = [x for x in steps if x["step_id"] <= s["step_id"]]
        messages = [{"role": "system", "content": STEP_BY_STEP_PROMPT},
                    {"role": "user", "content": json.dumps(
                        {"task": task_ctx, "current_step_id": s["step_id"],
                         "current_step_agent": s["agent"], "log_prefix": prefix},
                        ensure_ascii=False)}]
        resp = client.chat(messages)
        parsed = extract_json(resp.content)
        if isinstance(parsed, dict) and parsed.get("mistake") is True:
            return {"traj_id": traj.traj_id, "task_id": traj.task_id, "method": "step_by_step",
                    "agent": parsed.get("agent") or s["agent"], "step_id": s["step_id"],
                    "reason": parsed.get("reason", "")}
    return {"traj_id": traj.traj_id, "task_id": traj.task_id, "method": "step_by_step",
            "agent": steps[-1]["agent"], "step_id": steps[-1]["step_id"],
            "reason": "no step flagged; defaulted to last step"}


def attribute(traj: Trajectory, client, method: str = "llm_log") -> dict:
    if method == "step_by_step":
        return attribute_step_by_step(traj, client)
    assert method in ("single_agent", "llm_log")
    system = SINGLE_AGENT_PROMPT if method == "single_agent" else LLM_LOG_PROMPT
    steps = _log_steps(traj, with_content=(method == "llm_log"))
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(
                    {"final_answer": traj.final_answer, "success": traj.success,
                     "steps": steps}, ensure_ascii=False)}]
    resp = client.chat(messages)
    parsed = extract_json(resp.content)
    if not isinstance(parsed, dict) or "agent" not in parsed:
        parsed = {"agent": None, "step_id": None, "reason": "unparseable LLM output"}
    return {"traj_id": traj.traj_id, "task_id": traj.task_id, "method": method, **parsed}


def run_attribution(failed: list[Trajectory], client, method: str, workers: int = 8) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda t: attribute(t, client, method), failed))
