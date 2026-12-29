"""Lightweight ErrorProbe (arXiv:2604.17658) for closed-book multi-agent QA traces.

Three-stage pipeline faithfully adapted to API + CPU without external code sandboxes:
1. Structural Decomposition & Symptom-Driven Backward Tracing (verifier -> editor -> solver -> decomposer),
   exposing adjacent handoffs purely from observable trace fields (no gold, no version tags).
2. MAST-Guided Investigator (LogicProbe): evaluates explicit competing hypotheses under the
   MAST taxonomy (FC1 Specification/Factual Error, FC2 Inter-Agent Misalignment/Unfaithful Rewrite,
   FC3 Verification Failure), checking BOTH upstream factual validity AND downstream preservation.
3. Arbiter: adjudicates competing hypotheses from Investigator evidence and outputs the final
   culprit agent, decisive step_id, MAST mode, confidence, and concise reason.
"""
from __future__ import annotations

import json

from common.llm import extract_json
from common.schema import Trajectory

INVESTIGATOR_PROMPT = (
    "You are the INVESTIGATOR in an ErrorProbe multi-agent failure diagnosis team. "
    "The task execution FAILED (the final answer is wrong). You are NOT given the ground-truth answer.\n"
    "You receive a backward-traced dependency view from the final failed output back to step 0.\n"
    "Using the MAST failure taxonomy:\n"
    "- FC1 (Specification / Factual Error): an agent produces an incorrect fact/entity or violates the "
    "question's requested entity type, scope, or specificity.\n"
    "- FC2 (Inter-Agent Misalignment / Unfaithful Rewrite): a downstream agent (especially editor) "
    "distorts, over-abbreviates, drops essential qualifiers/titles/full-name parts, reverses yes/no "
    "polarity, or substitutes a different entity relative to the upstream agent's output.\n"
    "- FC3 (Verification Failure): verifier fails to catch an obvious error or makes a bad rejection.\n\n"
    "Perform two explicit checks (LogicProbe) BEFORE deciding:\n"
    "1. Editor Fidelity Check: Compare step 2 (editor) output strictly against step 1 (solver) output "
    "and the exact question wording. Did editor change, shorten, drop qualifiers from, or contradict "
    "solver's answer? If solver's answer was factually plausible and matched the question's requested "
    "specificity while editor altered or stripped it, flag FC2 on editor (step 2).\n"
    "2. Solver Factual Check: Independently verify step 1 (solver) answer against your own knowledge "
    "of the question. If solver's answer is factually wrong or answers the wrong entity type, flag FC1 "
    "on solver (step 1).\n\n"
    "Reply ONLY with valid JSON:\n"
    '{"mast_tags": [{"step_id": <int>, "agent": "<name>", "mode": "FC1|FC2|FC3", "note": "<short>"}], '
    '"editor_changed_solver": true|false, '
    '"editor_fidelity_assessment": "<short>", '
    '"solver_factual_assessment": "<short>", '
    '"hypotheses": [{"agent": "<name>", "step_id": <int>, "mode": "FC1|FC2|FC3", '
    '"evidence": "<concise>", "plausibility": "high|medium|low"}]}'
)

ARBITER_PROMPT = (
    "You are the ARBITER in an ErrorProbe multi-agent failure diagnosis team. "
    "The task FAILED (the final answer is wrong). Given the backward trace and the Investigator's "
    "evidence report, select the SINGLE decisive root-cause agent and step that caused the failure.\n"
    "Rules:\n"
    "- Choose the earliest step where the failure was introduced: if solver (step 1) already gave a "
    "factually wrong answer and editor merely kept or formatted it, attribute to solver (step 1, FC1).\n"
    "- If solver (step 1) gave a plausible/accurate answer matching the question, and editor (step 2) "
    "altered, over-shortened, dropped required qualifiers, or flipped it, attribute to editor (step 2, FC2).\n"
    "- Do NOT blindly default to solver when concrete FC2 distortion evidence exists on editor.\n"
    "Reply ONLY with valid JSON:\n"
    '{"agent": "decomposer|solver|editor|verifier", "step_id": <int>, '
    '"mast_mode": "FC1|FC2|FC3", "confidence": <float 0..1>, "reason": "<short>"}'
)


def backward_trace(traj: Trajectory) -> dict:
    """Build a symptom-driven backward view from final_answer back to step 0."""
    steps_by_id = {}
    for s in traj.steps:
        steps_by_id[s.step_id] = {
            "step_id": s.step_id,
            "agent": s.agent,
            "input": s.messages[-1]["content"][:360],
            "output": s.output[:360],
            "parsed": {k: v for k, v in s.parsed.items() if not k.startswith("_")},
        }
    backward_chain = [steps_by_id[sid] for sid in sorted(steps_by_id, reverse=True)]
    handoffs = []
    ordered = sorted(steps_by_id)
    for prev_id, cur_id in zip(ordered, ordered[1:]):
        p_step, c_step = steps_by_id[prev_id], steps_by_id[cur_id]
        handoffs.append({
            "from": f"step {prev_id} ({p_step['agent']})",
            "to": f"step {cur_id} ({c_step['agent']})",
            "upstream_parsed": p_step["parsed"],
            "downstream_parsed": c_step["parsed"],
        })
    return {
        "failure_symptom": {
            "final_answer": traj.final_answer,
            "outcome": "FAILED (final exact match incorrect)",
        },
        "backward_chain": backward_chain,
        "adjacent_handoffs": handoffs,
    }


def errorprobe_attribute(traj: Trajectory, client) -> dict:
    """Run 2-call ErrorProbe (Investigator -> Arbiter) on a masked trajectory."""
    trace_view = backward_trace(traj)
    inv_messages = [
        {"role": "system", "content": INVESTIGATOR_PROMPT},
        {"role": "user", "content": json.dumps(trace_view, ensure_ascii=False)},
    ]
    inv_resp = client.chat(inv_messages)
    inv_parsed = extract_json(inv_resp.content)
    if not isinstance(inv_parsed, dict):
        inv_parsed = {"raw_evidence": (inv_resp.content or "")[:400]}

    arb_messages = [
        {"role": "system", "content": ARBITER_PROMPT},
        {"role": "user", "content": json.dumps({
            "failure_symptom": trace_view["failure_symptom"],
            "adjacent_handoffs": trace_view["adjacent_handoffs"],
            "investigator_report": inv_parsed,
        }, ensure_ascii=False)},
    ]
    arb_resp = client.chat(arb_messages)
    arb_parsed = extract_json(arb_resp.content)
    if not isinstance(arb_parsed, dict) or "agent" not in arb_parsed:
        arb_parsed = {
            "agent": None,
            "step_id": None,
            "mast_mode": None,
            "confidence": 0.0,
            "reason": "unparseable arbiter output",
        }
    agent = str(arb_parsed.get("agent")).strip().lower() if arb_parsed.get("agent") is not None else None
    step_id = arb_parsed.get("step_id")
    if isinstance(step_id, str) and step_id.isdigit():
        step_id = int(step_id)
    try:
        conf = float(arb_parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    return {
        "traj_id": traj.traj_id,
        "task_id": traj.task_id,
        "method": "errorprobe",
        "agent": agent,
        "step_id": step_id,
        "mast_mode": arb_parsed.get("mast_mode"),
        "confidence": round(max(0.0, min(1.0, conf)), 3),
        "reason": str(arb_parsed.get("reason", ""))[:240],
        "investigator_changed": inv_parsed.get("editor_changed_solver"),
        "mast_tags": inv_parsed.get("mast_tags", []),
    }
