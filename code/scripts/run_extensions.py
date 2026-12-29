"""Extension studies: ErrorProbe attribution, counterfactual recoverability, and offline deep dive.

Replay is offline by default. Only --live issues missing requests to the configured API.
All outputs live under results/review/ alongside the core review studies without modifying them.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline_errorprobe.probe import errorprobe_attribute
from common.llm import extract_json
from common.recorded import Journal, ScopedClient, save_json
from eval.judge import answer_metrics, em
from eval.paired import compare, mcnemar_two_sided
from mas.qa_chain_mas import PROMPTS_QA_CHAIN
from scripts.review import RESULTS, REVIEW, ensure, historical, masked, parallel
from scripts.run_controls import gold_of

SOLVER_CF_REPAIR_PROMPT = (
    "You are SOLVER (counterfactual self-repair mode). The multi-agent system's previous final "
    "answer was judged incorrect. Re-read the original multi-hop question and sub-questions carefully, "
    "check whether a different entity, date, or yes/no polarity is more accurate, and output a "
    'corrected short exact answer (no full sentences). Reply ONLY with JSON: {"answer": "<short answer>"}.'
)

EDITOR_CF_REPAIR_PROMPT = (
    "You are EDITOR (fidelity repair mode). The multi-agent system's previous edited final answer "
    "was rejected. Re-read the question and the solver's answer carefully. Preserve the exact "
    "canonical entity name, required qualifiers, full-name/location specificity, or yes/no polarity "
    "from the solver's answer without over-shortening or flipping its meaning. Keep it concise "
    '(no full sentences). Reply ONLY with JSON: {"answer": "<short answer>"}.'
)


def _matched_pairs():
    """Reconstruct the exact 72 matched dual-fault pairs (144 trajectories) from controls."""
    data = historical("A")
    oracle = historical("ORACLE")
    items = []
    for k, t in data.items():
        o = oracle[k]
        gold = gold_of(t)
        ensure(gold == gold_of(o) and t.task_input == o.task_input, "Mismatched controls")
        if t.success or o.success:
            continue
        if not all(r.steps[i].parsed.get("answer") for r in [t, o] for i in (1, 2)):
            continue
        ensure(not em(t.steps[1].parsed["answer"], gold) and em(o.steps[1].parsed["answer"], gold),
               "Missing the two intended error types")
        items.extend([("solver", t), ("editor", o)])
    ensure(len(items) == 144 and len({t.task_id for _, t in items}) == 72, "Unexpected matched set")
    return items


def errorprobe(args):
    """Run ErrorProbe (MAST + Backward Trace + Investigator-Arbiter) on the 72 matched pairs."""
    items = _matched_pairs()
    journal = Journal(args.out / "errorprobe.jsonl", live=args.live, limit=320, token_limit=700_000)
    matched_saved = json.loads((REVIEW / "matched_summary.json").read_text(encoding="utf8"))
    llm_log_by_traj = {r["traj_id"]: r for r in matched_saved["tasks"]}

    def predict(item):
        role, t = item
        client = ScopedClient(journal, "ep/" + t.traj_id)
        pred = errorprobe_attribute(masked(t), client)
        pred_role = pred.get("agent")
        llm_row = llm_log_by_traj[t.traj_id]
        return dict(
            task_id=t.task_id,
            traj_id=t.traj_id,
            label=role,
            errorprobe=pred_role,
            llm_log=llm_row["llm_log"],
            fixed="solver",
            step_correct=pred.get("step_id") == (1 if role == "solver" else 2),
            mast_mode=pred.get("mast_mode"),
            confidence=pred.get("confidence"),
            reason=pred.get("reason", ""),
            keys=client.keys,
        )

    rows = parallel(args, predict, items)
    hit_ep = [r["errorprobe"] == r["label"] for r in rows]
    hit_llm = [r["llm_log"] == r["label"] for r in rows]
    both_ep = sum(x and y for x, y in zip(hit_ep[::2], hit_ep[1::2]))
    n_pairs = len(rows) // 2
    wins_fixed = both_ep
    ties_fixed = sum(hit_ep) - 2 * wins_fixed
    losses_fixed = n_pairs - wins_fixed - ties_fixed

    # Cluster-level (by question pair) comparison vs llm_log: +1 if EP hits more of the 2 items
    ep_pair_wins = ep_pair_losses = ep_pair_ties = 0
    for i in range(0, len(rows), 2):
        s_ep = int(hit_ep[i]) + int(hit_ep[i + 1])
        s_llm = int(hit_llm[i]) + int(hit_llm[i + 1])
        if s_ep > s_llm:
            ep_pair_wins += 1
        elif s_ep < s_llm:
            ep_pair_losses += 1
        else:
            ep_pair_ties += 1

    # Trajectory-level McNemar vs llm_log
    ep_only = sum(e and not l for e, l in zip(hit_ep, hit_llm))
    llm_only = sum(l and not e for e, l in zip(hit_ep, hit_llm))

    by_role = {
        role: dict(Counter(r["errorprobe"] for r in rows if r["label"] == role))
        for role in ("solver", "editor")
    }
    mast_by_role = {
        role: dict(Counter(r["mast_mode"] for r in rows if r["label"] == role))
        for role in ("solver", "editor")
    }

    scores = dict(
        errorprobe=dict(
            n=len(rows),
            correct=sum(hit_ep),
            accuracy=round(sum(hit_ep) / len(rows), 4),
            both=both_ep,
            step_correct=sum(r["step_correct"] for r in rows),
            by_role=by_role,
            solver_recall=round(by_role["solver"].get("solver", 0) / max(1, n_pairs), 4),
            editor_recall=round(by_role["editor"].get("editor", 0) / max(1, n_pairs), 4),
            mast_by_role=mast_by_role,
        ),
        llm_log_ref=dict(
            n=len(rows),
            correct=sum(hit_llm),
            accuracy=round(sum(hit_llm) / len(rows), 4),
            solver_recall=round(sum(1 for r in rows if r["label"] == "solver" and r["llm_log"] == "solver") / max(1, n_pairs), 4),
            editor_recall=round(sum(1 for r in rows if r["label"] == "editor" and r["llm_log"] == "editor") / max(1, n_pairs), 4),
        ),
        vs_fixed_by_question=dict(
            wins=wins_fixed, ties=ties_fixed, losses=losses_fixed,
            sign_test=mcnemar_two_sided(wins_fixed, losses_fixed),
        ),
        vs_llm_log_by_question=dict(
            wins=ep_pair_wins, ties=ep_pair_ties, losses=ep_pair_losses,
            sign_test=mcnemar_two_sided(ep_pair_wins, ep_pair_losses),
        ),
        vs_llm_log_by_traj=dict(
            improved=ep_only, regressed=llm_only,
            p=mcnemar_two_sided(ep_only, llm_only),
        ),
    )
    return dict(scores=scores, tasks=rows, usage=journal.stats())


def _call_json_answer(client, system_prompt, payload):
    resp = client.chat([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ])
    parsed = extract_json(resp.content)
    ans = parsed.get("answer") if isinstance(parsed, dict) else None
    tokens = resp.usage.prompt_tokens + resp.usage.completion_tokens
    return ("" if ans is None else str(ans)), tokens


def _stream_natural_failures():
    """Extract the 52 failed baseline (A) trajectories from stream batches 1..5."""
    from mas.qa_chain_mas import QAChainMAS
    from mas.stream import load_stream

    stream_sum = json.loads((REVIEW / "stream_summary.json").read_text(encoding="utf8"))
    stream_j = Journal(REVIEW / "stream.jsonl")
    batches = load_stream(REVIEW / "split.json")
    tasks_by_id = {t.task_id: t for batch in batches[1:] for t in batch}
    failed_ids = [
        r["task_id"] for r in stream_sum["tasks"]
        if r["batch"] >= 1 and not r["outcomes"]["A"]["correct"]
    ]
    ensure(len(failed_ids) == 52, f"Expected 52 natural failures, got {len(failed_ids)}")
    out = []
    for tid in failed_ids:
        t = tasks_by_id[tid]
        tr = QAChainMAS(ScopedClient(stream_j, "qa/" + tid), max_retries=0).run(t)
        ensure(not tr.success, "Expected failed baseline trajectory")
        out.append(("natural", tr, t.expected))
    return out


def recoverability(args):
    """Counterfactual single-step repair (fix_solver vs fix_editor) on matched + natural failures."""
    matched_items = [(role, t, gold_of(t)) for role, t in _matched_pairs()]
    natural_items = _stream_natural_failures()
    all_items = matched_items + natural_items  # 144 + 52 = 196 trajectories

    journal = Journal(args.out / "recoverability.jsonl", live=args.live, limit=650, token_limit=700_000)

    ep_path = args.out / "errorprobe_summary.json"
    ep_map = {}
    if ep_path.exists():
        ep_map = {r["traj_id"]: r for r in json.loads(ep_path.read_text(encoding="utf8"))["tasks"]}
    llm_map = {r["traj_id"]: r for r in json.loads((REVIEW / "matched_summary.json").read_text(encoding="utf8"))["tasks"]}
    llm_usage_per_call = (
        json.loads((REVIEW / "matched_summary.json").read_text(encoding="utf8"))["usage"]
    )
    llm_avg_diag_tok = (llm_usage_per_call["prompt_tokens"] + llm_usage_per_call["completion_tokens"]) / 144
    ep_avg_diag_tok = 0.0
    if ep_path.exists():
        eu = json.loads(ep_path.read_text(encoding="utf8"))["usage"]
        ep_avg_diag_tok = (eu["prompt_tokens"] + eu["completion_tokens"]) / max(1, len(ep_map))

    def run_one(item):
        regime, t, gold = item
        q = json.loads(t.task_input)["question"]
        subqs = t.steps[0].parsed.get("subquestions") or []
        s_orig = str(t.steps[1].parsed.get("answer") or "")
        e_orig = str(t.steps[2].parsed.get("answer") or "")
        scope_id = t.traj_id if regime != "natural" else f"nat_{t.task_id}"
        client = ScopedClient(journal, "rec/" + scope_id)

        # Arm 1: Repair solver blind, then run original editor v0
        s_rep, tok_s1 = _call_json_answer(
            client, SOLVER_CF_REPAIR_PROMPT,
            {"question": q, "subquestions": subqs, "previous_answer": e_orig},
        )
        ans_fix_solver, tok_s2 = _call_json_answer(
            client, PROMPTS_QA_CHAIN["editor"]["v0"],
            {"question": q, "solver_answer": s_rep},
        )

        # Arm 2: Hold original solver frozen, repair ONLY editor blind
        ans_fix_editor, tok_e1 = _call_json_answer(
            client, EDITOR_CF_REPAIR_PROMPT,
            {"question": q, "solver_answer": s_orig, "previous_edited_answer": e_orig},
        )

        ok_s = em(ans_fix_solver, gold)
        ok_e = em(ans_fix_editor, gold)
        _, f1_s = answer_metrics(ans_fix_solver, gold)
        _, f1_e = answer_metrics(ans_fix_editor, gold)

        row = dict(
            regime=regime,
            task_id=t.task_id,
            traj_id=scope_id,
            solver_orig=s_orig,
            editor_orig=e_orig,
            ans_fix_solver=ans_fix_solver,
            ans_fix_editor=ans_fix_editor,
            fix_solver=ok_s,
            fix_editor=ok_e,
            either=ok_s or ok_e,
            f1_solver=round(f1_s, 4),
            f1_editor=round(f1_e, 4),
            tokens_fix_solver=tok_s1 + tok_s2,
            tokens_fix_editor=tok_e1,
            keys=client.keys,
        )
        if regime in ("solver", "editor"):
            row["llm_log_pred"] = llm_map[t.traj_id]["llm_log"]
            row["errorprobe_pred"] = ep_map[t.traj_id]["errorprobe"] if t.traj_id in ep_map else None
        return row

    rows = parallel(args, run_one, all_items)

    def summarize_group(sub):
        n = len(sub)
        if not n:
            return {}
        return dict(
            n=n,
            fix_solver_hits=sum(r["fix_solver"] for r in sub),
            fix_solver_rate=round(sum(r["fix_solver"] for r in sub) / n, 4),
            fix_editor_hits=sum(r["fix_editor"] for r in sub),
            fix_editor_rate=round(sum(r["fix_editor"] for r in sub) / n, 4),
            either_hits=sum(r["either"] for r in sub),
            either_rate=round(sum(r["either"] for r in sub) / n, 4),
            solver_only=sum(r["fix_solver"] and not r["fix_editor"] for r in sub),
            editor_only=sum(r["fix_editor"] and not r["fix_solver"] for r in sub),
            both=sum(r["fix_solver"] and r["fix_editor"] for r in sub),
            neither=sum(not r["either"] for r in sub),
            avg_tokens_solver=round(sum(r["tokens_fix_solver"] for r in sub) / n, 1),
            avg_tokens_editor=round(sum(r["tokens_fix_editor"] for r in sub) / n, 1),
        )

    matched_rows = [r for r in rows if r["regime"] in ("solver", "editor")]
    natural_rows = [r for r in rows if r["regime"] == "natural"]

    # Equal-budget (1 repair per failed trajectory) routing policy comparison on matched_rows
    policies = {}
    if matched_rows:
        def eval_policy(name, pick_fn, diag_tok_per_traj=0.0):
            hits = []
            toks = 0.0
            editor_picks = 0
            for r in matched_rows:
                action = pick_fn(r)
                if action == "editor":
                    editor_picks += 1
                    hits.append(r["fix_editor"])
                    toks += r["tokens_fix_editor"] + diag_tok_per_traj
                else:
                    hits.append(r["fix_solver"])
                    toks += r["tokens_fix_solver"] + diag_tok_per_traj
            h = sum(hits)
            return dict(
                n=len(matched_rows),
                recovered=h,
                rate=round(h / len(matched_rows), 4),
                editor_picks=editor_picks,
                solver_picks=len(matched_rows) - editor_picks,
                total_tokens=round(toks),
                tokens_per_rescue=round(toks / h, 1) if h else None,
            )

        policies["always_fix_solver"] = eval_policy("always_fix_solver", lambda r: "solver", 0.0)
        policies["always_fix_editor"] = eval_policy("always_fix_editor", lambda r: "editor", 0.0)
        policies["answer_changed_routed"] = eval_policy(
            "answer_changed_routed",
            lambda r: "editor" if not em(r["solver_orig"], r["editor_orig"]) else "solver",
            0.0,
        )
        policies["llm_log_routed"] = eval_policy(
            "llm_log_routed",
            lambda r: "editor" if r.get("llm_log_pred") == "editor" else "solver",
            llm_avg_diag_tok,
        )
        if all(r.get("errorprobe_pred") is not None for r in matched_rows):
            policies["errorprobe_routed"] = eval_policy(
                "errorprobe_routed",
                lambda r: "editor" if r.get("errorprobe_pred") == "editor" else "solver",
                ep_avg_diag_tok,
            )
            # Paired comparisons across equal-budget policies
            def _routed_hit(r, key):
                return r["fix_editor"] if r.get(key) == "editor" else r["fix_solver"]
            for r in matched_rows:
                r["hit_changed_routed"] = r["fix_editor"] if not em(r["solver_orig"], r["editor_orig"]) else r["fix_solver"]
                r["hit_llm_routed"] = _routed_hit(r, "llm_log_pred")
                r["hit_ep_routed"] = _routed_hit(r, "errorprobe_pred")
            policies["paired_llm_vs_solver"] = compare(matched_rows, "fix_solver", "hit_llm_routed")
            policies["paired_ep_vs_solver"] = compare(matched_rows, "fix_solver", "hit_ep_routed")
            policies["paired_ep_vs_editor"] = compare(matched_rows, "fix_editor", "hit_ep_routed")
            policies["paired_ep_vs_llm_log"] = compare(matched_rows, "hit_llm_routed", "hit_ep_routed")
            policies["paired_changed_vs_llm"] = compare(matched_rows, "hit_llm_routed", "hit_changed_routed")
            policies["paired_changed_vs_editor"] = compare(matched_rows, "fix_editor", "hit_changed_routed")
        policies["oracle_ceiling"] = dict(
            n=len(matched_rows),
            recovered=sum(r["either"] for r in matched_rows),
            rate=round(sum(r["either"] for r in matched_rows) / len(matched_rows), 4),
        )

    natural_policies = {}
    if natural_rows:
        chg_nat = [not em(r["solver_orig"], r["editor_orig"]) for r in natural_rows]
        hit_chg_nat = [r["fix_editor"] if c else r["fix_solver"] for r, c in zip(natural_rows, chg_nat)]
        natural_policies = dict(
            n=len(natural_rows),
            editor_changed_count=sum(chg_nat),
            always_fix_solver=sum(r["fix_solver"] for r in natural_rows),
            always_fix_editor=sum(r["fix_editor"] for r in natural_rows),
            answer_changed_routed=sum(hit_chg_nat),
        )

    scores = dict(
        matched_all=summarize_group(matched_rows),
        matched_solver_fault=summarize_group([r for r in matched_rows if r["regime"] == "solver"]),
        matched_editor_fault=summarize_group([r for r in matched_rows if r["regime"] == "editor"]),
        natural_stream=summarize_group(natural_rows),
        policies_on_matched=policies,
        policies_on_natural=natural_policies,
    )
    return dict(scores=scores, tasks=rows, usage=journal.stats())


def deep_dive(args):
    """Pure offline analysis: HotpotQA bridge vs comparison breakdown + curated real case studies."""
    df = pd.read_parquet(ROOT.parent / "data" / "hotpot_validation.parquet",
                         columns=["id", "question", "answer", "type", "level"])
    meta = {r["id"]: r for r in df.to_dict("records")}

    # 1. Stream (80 scored tasks) breakdown by question type
    stream_sum = json.loads((REVIEW / "stream_summary.json").read_text(encoding="utf8"))
    scored_tasks = [r for r in stream_sum["tasks"] if r["batch"] >= 1]
    arms = ("A", "S", "V", "B", "selected", "random", "frozen", "growing")
    stream_by_type = {}
    for qtype in ("bridge", "comparison"):
        sub = [r for r in scored_tasks if meta[r["task_id"]]["type"] == qtype]
        arm_stats = {}
        for arm in arms:
            hits = 0
            f1s = []
            for r in sub:
                key = r[arm] if arm in ("selected", "random") else arm
                out = r["outcomes"][key]
                hits += int(out["correct"])
                f1s.append(answer_metrics(out["answer"], meta[r["task_id"]]["answer"])[1])
            arm_stats[arm] = dict(
                hits=hits,
                n=len(sub),
                em=round(hits / len(sub), 4) if sub else 0.0,
                f1=round(sum(f1s) / len(sub), 4) if sub else 0.0,
            )
        stream_by_type[qtype] = dict(n=len(sub), arms=arm_stats)

    # 2. Attribution breakdown by question type (matched + errorprobe if present)
    matched_sum = json.loads((REVIEW / "matched_summary.json").read_text(encoding="utf8"))
    ep_path = args.out / "errorprobe_summary.json"
    ep_rows = json.loads(ep_path.read_text(encoding="utf8"))["tasks"] if ep_path.exists() else []
    ep_by_traj = {r["traj_id"]: r for r in ep_rows}
    attr_by_type = {}
    for qtype in ("bridge", "comparison"):
        sub = [r for r in matched_sum["tasks"] if meta[r["task_id"]]["type"] == qtype]
        entry = dict(
            n=len(sub),
            llm_log_hits=sum(r["llm_log"] == r["label"] for r in sub),
            llm_log_solver=sum(r["llm_log"] == "solver" for r in sub if r["label"] == "solver"),
            llm_log_editor=sum(r["llm_log"] == "editor" for r in sub if r["label"] == "editor"),
        )
        if ep_by_traj:
            entry["errorprobe_hits"] = sum(ep_by_traj[r["traj_id"]]["errorprobe"] == r["label"] for r in sub)
            entry["errorprobe_solver"] = sum(ep_by_traj[r["traj_id"]]["errorprobe"] == "solver" for r in sub if r["label"] == "solver")
            entry["errorprobe_editor"] = sum(ep_by_traj[r["traj_id"]]["errorprobe"] == "editor" for r in sub if r["label"] == "editor")
        attr_by_type[qtype] = entry

    # 3. Curated real Case Studies (deterministic selection from verified logs)
    cases = []

    # Case 1: Editor broke gold answer, llm_log missed it, ErrorProbe caught it & fix_editor recovered it
    rec_path = args.out / "recoverability_summary.json"
    rec_rows = json.loads(rec_path.read_text(encoding="utf8"))["tasks"] if rec_path.exists() else []
    rec_by_traj = {r["traj_id"]: r for r in rec_rows}
    for r in matched_sum["tasks"]:
        if r["label"] != "editor" or r["llm_log"] == "editor":
            continue
        ep_r = ep_by_traj.get(r["traj_id"])
        rc_r = rec_by_traj.get(r["traj_id"])
        if ep_r and ep_r["errorprobe"] == "editor" and rc_r and rc_r["fix_editor"] and not rc_r["fix_solver"]:
            m = meta[r["task_id"]]
            cases.append(dict(
                id="case_editor_distortion",
                title="求解器答对但编辑器改丢精确匹配：ErrorProbe 精准定位并单步挽回",
                task_id=r["task_id"],
                question=m["question"],
                gold=m["answer"],
                qtype=m["type"],
                solver_orig=rc_r["solver_orig"],
                editor_orig=rc_r["editor_orig"],
                llm_log=r["llm_log"],
                errorprobe=ep_r["errorprobe"],
                mast_mode=ep_r["mast_mode"],
                errorprobe_reason=ep_r["reason"],
                ans_fix_solver=rc_r["ans_fix_solver"],
                ans_fix_editor=rc_r["ans_fix_editor"],
            ))
            break

    # Case 2: Verifier rejected a correct answer (NOT OK) and retry turned it wrong
    repair_sum = json.loads((REVIEW / "repair_summary.json").read_text(encoding="utf8"))
    for r in repair_sum["tasks"]:
        if r["original"] and not r["repaired"]:
            m = meta[r["task_id"]]
            cases.append(dict(
                id="case_retry_regression",
                title="验证器误拒正确答案：补跑重试把答对的题改错",
                task_id=r["task_id"],
                question=m["question"],
                gold=m["answer"],
                qtype=m["type"],
                arm=r["arm"],
                before_retry=r["previous"],
                after_retry=r["answer"],
                last_verdict=r["last_verdict"],
            ))
            break

    # Case 3: MNL growing notebook changed final answer vs frozen (1 regressed or 1 improved)
    for r in scored_tasks:
        f_out, g_out = r["outcomes"]["frozen"], r["outcomes"]["growing"]
        if f_out["correct"] != g_out["correct"]:
            m = meta[r["task_id"]]
            cases.append(dict(
                id="case_mnl_shift",
                title="追加失败笔记改变检索输入并翻转答案（冻结组 vs 逐批追加组）",
                task_id=r["task_id"],
                batch=r["batch"],
                question=m["question"],
                gold=m["answer"],
                qtype=m["type"],
                frozen_answer=f_out["answer"],
                frozen_correct=f_out["correct"],
                growing_answer=g_out["answer"],
                growing_correct=g_out["correct"],
            ))
            break

    # Case 4: Natural stream failure rescued by counterfactual solver repair (not editor repair)
    for r in rec_rows:
        if r["regime"] == "natural" and r["fix_solver"] and not r["fix_editor"]:
            m = meta[r["task_id"]]
            cases.append(dict(
                id="case_natural_solver_rescue",
                title="自然失败中的真实可挽回样本：盲目改编辑无效，重做求解成功救回",
                task_id=r["task_id"],
                question=m["question"],
                gold=m["answer"],
                qtype=m["type"],
                solver_orig=r["solver_orig"],
                editor_orig=r["editor_orig"],
                ans_fix_solver=r["ans_fix_solver"],
                ans_fix_editor=r["ans_fix_editor"],
            ))
            break

    scores = dict(
        stream_by_type=stream_by_type,
        attribution_by_type=attr_by_type,
        n_cases=len(cases),
    )
    return dict(scores=scores, cases=cases, usage=dict(api_calls=0, unused=0, prompt_tokens=0, completion_tokens=0))


def main():
    studies = {"errorprobe": errorprobe, "recoverability": recoverability, "deep_dive": deep_dive}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=[*studies, "all"], default="all", nargs="?")
    p.add_argument("--live", action="store_true", help="Issue missing calls using the configured paid API")
    p.add_argument("--out", type=Path, default=REVIEW)
    p.add_argument("--probe", action="store_true", help="Run only first 2 items for smoke check")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check and (args.live or args.probe):
        p.error("--check requires offline full replay")
    for name, fn in studies.items():
        if args.study not in ("all", name):
            continue
        result = fn(args)
        print(name, json.dumps(result["usage"]), flush=True)
        print(json.dumps(result["scores"], ensure_ascii=False, indent=2), flush=True)
        if not args.probe:
            ensure(not result["usage"]["unused"], f"Unused responses in {name}")
            path = args.out / f"{name}_summary.json"
            if args.check:
                ensure(result == json.loads(path.read_text(encoding="utf8")), f"{name} changed")
                print("Verified", path)
            else:
                save_json(path, result)


if __name__ == "__main__":
    main()
