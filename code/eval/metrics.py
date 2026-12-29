"""评估指标：成功率、归因准确率、成本汇总。所有实验统一走这里出数。"""
from __future__ import annotations

from collections import defaultdict

from common.schema import Trajectory


def success_rate(trajs: list[Trajectory]) -> dict:
    by_diff = defaultdict(lambda: [0, 0])
    for t in trajs:
        key = t.task_meta.get("difficulty", "unknown")
        by_diff[key][1] += 1
        by_diff[key][0] += 1 if t.success else 0
    n = len(trajs)
    ns = sum(1 for t in trajs if t.success)
    return {"n": n, "n_success": ns, "rate": round(ns / n, 3) if n else None,
            "by_difficulty": {k: {"n": v[1], "rate": round(v[0] / v[1], 3)}
                              for k, v in sorted(by_diff.items())}}


def score_attributions(preds: list[dict], trajs: list[Trajectory], tolerance: int = 0) -> dict:
    """agent 级 / step 级 / 联合准确率；另报 step ±tolerance 宽容命中。

    gold 来自 task_meta.fault_injection。tolerance 对齐 Who&When 的
    Step-Level Accuracy with Tolerance（我们的链 ≤7 步，±1 即有意义）。
    """
    gold = {t.traj_id: (t.task_meta.get("fault_injection") or {}) for t in trajs}
    agent_hits, step_hits, joint_hits, tol_hits, total = 0, 0, 0, 0, 0
    for p in preds:
        g = gold.get(p["traj_id"])
        if not g:
            continue  # 无 gold（如答案未解析出的失败）不计入
        total += 1
        a_ok = p.get("agent") == g.get("agent")
        step = p.get("step_id")
        if isinstance(step, str) and step.strip().isdecimal():
            step = int(step)
        valid = type(step) is int and step >= 0 and type(g.get("step_id")) is int
        s_ok = valid and step == g["step_id"]
        s_tol = valid and abs(step - g["step_id"]) <= tolerance
        agent_hits += a_ok
        step_hits += s_ok
        tol_hits += s_tol
        joint_hits += a_ok and s_ok
    out = {"n_scored": total,
           "agent_acc": round(agent_hits / total, 3) if total else None,
           "step_acc": round(step_hits / total, 3) if total else None,
           "joint_acc": round(joint_hits / total, 3) if total else None}
    if tolerance:
        out[f"step_acc_tol{tolerance}"] = round(tol_hits / total, 3) if total else None
    return out


def usage_summary(trajs: list[Trajectory]) -> dict:
    if not trajs:
        return {}
    return {"api_calls": sum(t.usage.api_calls for t in trajs),
            "prompt_tokens": sum(t.usage.prompt_tokens for t in trajs),
            "completion_tokens": sum(t.usage.completion_tokens for t in trajs),
            "avg_calls_per_task": round(sum(t.usage.api_calls for t in trajs) / len(trajs), 2)}
