"""Offline evidence for REPORT.md. Reads frozen artifacts without invoking an LLM."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.llm import extract_json
from common.schema import load_trajectories
from eval.judge import answer_metrics, em, hotpot_normalize
from eval.metrics import score_attributions, usage_summary
from eval.paired import compare, first_seen, replay
from scripts.run_controls import ARMS, build_arms, gold_of, traj_record
from tasks.hotpotqa import load_hotpot_tasks

DATA = ROOT.parent / "results"
OUT = ROOT.parent / "analysis" / "evidence.json"
P_SEEDS = (99, 202, 303)
M_SEEDS = (501, 502, 503)


def require(test, message):
    if not test:
        raise ValueError(message)


def records(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def trace(name):
    return load_trajectories(DATA / "traces" / (name + ".jsonl"))


def as_pairs(left, right):
    a, b = ({r.task_id: bool(r.success) for r in ts} for ts in (left, right))
    require(len(a) == len(left) == len(right) == len(b) and a.keys() == b.keys(), "Unmatched tasks")
    return compare([dict(before=a[i], after=b[i]) for i in a], "before", "after")


def attribution(names):
    traces = [t for name in names for t in trace(name + "_baseline")]
    failed = [t for t in traces if not t.success]
    gold = {t.traj_id: t.task_meta["fault_injection"]["agent"] for t in failed
            if t.task_meta.get("fault_injection")}
    methods = {"always_solver": [dict(traj_id=t.traj_id, agent="solver", step_id=1) for t in failed]}
    for m in ("single_agent", "llm_log", "step_by_step"):
        preds = [p for name in names for p in records(DATA / "attributions" / f"{name}_{m}.jsonl")]
        require(len(preds) == len(failed) and {p["traj_id"] for p in preds} ==
                {t.traj_id for t in failed}, f"Missing or repeated predictions: {m}")
        methods[m] = preds
    summary = {}
    for m, preds in methods.items():
        hits = Counter(gold[p["traj_id"]] for p in preds if gold.get(p["traj_id"]) == p.get("agent")
                       and p["traj_id"] in gold)
        summary[m] = dict(**score_attributions(preds, traces, tolerance=1),
                          agent_hits=sum(hits.values()), by_role_hits=hits)
    solver_status = Counter()
    for t in failed:
        s = next(s for s in t.steps if s.agent == "solver")
        answer = s.parsed.get("answer")
        status = ("empty_" + str(s.parsed.get("_finish_reason")) if answer is None
                  else "correct" if em(answer, gold_of(t)) else "wrong")
        solver_status[status] += 1
    return dict(n=len(traces), failures=len(failed), gold=Counter(gold.values()),
                first_solver_on_failures=solver_status, scores=summary)


def pilots(source):
    ids = {t.task_id for t in source}
    bp = [trace("tb1_" + arm) for arm in ("before", "after")]
    pilot = {t.task_id for t in bp[0]}
    require(pilot == {t.task_id for t in bp[1]} == {t.task_id for t in load_hotpot_tasks(20, 99)},
            "Textual BP pilot mismatch")
    # Historical pilot IDs were not saved for FASA or MNL. Reconstruct the sampler.
    mnl_pilot = {t.task_id for s in (77, 404) for t in load_hotpot_tasks(60, s, exclude_ids=ids)}
    lossy = trace("chain50_lossy_baseline") + trace("chain50_lossy_adapted")
    pred = records(DATA / "attributions" / "chain100_llm_log.jsonl")
    chosen = [p["traj_id"] for p in pred if p.get("agent") == "solver"]
    first_three = [t.traj_id for t in source if not t.success][:3]
    fasa = json.loads((DATA / "fasa1_summary.json").read_text(encoding="utf-8"))
    return pilot, mnl_pilot, dict(
        bp_config=[Counter(t.config["solver"] + "/" + t.config["verifier"] for t in ts) for ts in bp],
        bp_step_labels=[Counter(s.prompt_version for t in ts for s in t.steps) for ts in bp],
        fasa_pilot_ids_reconstructed=len(pilot), mnl_pilot_ids_reconstructed=len(mnl_pilot),
        fasa_pilot_usage={a: v["usage"] for a, v in fasa["arms"].items()},
        lossy_config=Counter(t.config["editor"] for t in lossy),
        lossy_editor_steps=Counter(s.prompt_version for t in lossy for s in t.steps if s.agent == "editor"),
        selector_tally=Counter(str(p["agent"]) for p in pred),
        bp_solver_examples=first_three, fasa_solver_examples=chosen[:3])


def power(prefix, seeds, source, pilot, arms):
    all_rows = []
    for s in seeds:
        rows = records(DATA / f"{prefix}_seed{s}_outcomes.jsonl")
        expected = [t.task_id for t in load_hotpot_tasks(100, s, exclude_ids=source)]
        require([r["task_id"] for r in rows] == expected, f"Unexpected sample {prefix}/{s}")
        all_rows.extend(rows)
    unique = list(first_seen(all_rows))
    clean = list(first_seen(all_rows, pilot))
    require(not source.intersection(r["task_id"] for r in all_rows), "Source leakage")

    def summarize(rows):
        return {a[0] + "_vs_" + b[0]: compare(rows, a, b) for a, b in combinations(arms, 2)}

    return dict(raw=summarize(all_rows), unique=summarize(unique), clean=summarize(clean),
                pilot_overlap=len(unique)-len(clean),
                replay={a: [replay(clean, arms[0], a, k) for k in (25, 50, 100)] for a in arms[1:]})


def controls():
    pairs, summary, baselines = {}, {}, {}
    for arm in ARMS:
        rows = {}
        for seed in P_SEEDS:
            ts = load_trajectories(DATA / "controls" / f"ctl_seed{seed}_{arm}.jsonl")
            keys = {r["task_id"] for r in records(DATA / f"power1_seed{seed}_outcomes.jsonl")}
            require(len(ts) == len(keys) == 100 and {t.task_id for t in ts} == keys,
                    f"Unmatched controls {seed}/{arm}")
            for t in ts:
                rows[seed, t.task_id] = t
        versions = build_arms()[arm]
        verdicts, rejected, failed_parse = Counter(), Counter(), Counter()
        solver, final, official, token_f1, changes = [], [], [], [], []
        for k, t in rows.items():
            actual = [(s.agent, s.prompt_version) for s in t.steps]
            expected = [(r, versions.get(r + "_version", "v0"))
                        for r in ("decomposer", "solver", "editor", "verifier")]
            require(actual == expected, f"Unexpected versions {k}/{arm}")
            result = traj_record(t, arm)
            require(result and result["editor_ok"] == t.success, "Inconsistent EM")
            answer = t.steps[2].parsed.get("answer")
            if arm == "A":
                baselines[k] = hotpot_normalize(answer)
            changes.append(hotpot_normalize(answer) != baselines[k])
            solver.append(result["solver_ok"])
            final.append(t.success)
            official_em, f1 = answer_metrics(answer, gold_of(t))
            official.append(official_em)
            token_f1.append(f1)
            response = extract_json(t.steps[3].output)
            label = response.get("verdict") if isinstance(response, dict) else None
            verdicts[label or "missing"] += 1
            if not label:
                failed_parse[t.steps[3].parsed.get("_finish_reason", "?")] += 1
            elif label != "OK":
                rejected["correct" if t.success else "wrong"] += 1
            pairs.setdefault(k, {})[arm] = t.success
        summary[arm] = dict(n=len(rows), solver_hits=sum(solver), hits=sum(final),
                            official_hits=sum(official), mean_token_f1=round(sum(token_f1)/len(rows), 5),
                            changed_normalized_answer_vs_A=sum(changes),
                            verifier=verdicts, unparsed_finish=failed_parse, rejected=rejected,
                            usage=usage_summary(list(rows.values())),
                            solver_to_final=compare([dict(s=x, f=y) for x, y in zip(solver, final)], "s", "f"))
    return dict(arms=summary, paired={a: compare(list(pairs.values()), "A", a) for a in ARMS[1:]},
                baseline_failures=Counter("oracle_rescue" if p["ORACLE"] else "still_failed"
                                          for p in pairs.values() if not p["A"]))


def build():
    source = trace("chain100_baseline")
    ids = {t.task_id for t in source}
    pilot, mnl_pilot, checks = pilots(source)
    fixed, routed = trace("maas60_uniform"), trace("maas60_supernet")
    return dict(
        attribution_main=attribution(["chain100"]),
        attribution_pooled=attribution(["chain100", "chain50_lossy"]),
        checks=checks, verifier=as_pairs(source, trace("chain100_adapted")),
        routing=dict(paired=as_pairs(fixed, routed), fixed=usage_summary(fixed),
                     routed=usage_summary(routed), counts=Counter(t.config["difficulty_routed"] for t in routed)),
        prompts=power("power1", P_SEEDS, ids, pilot,
                      ["A_no_adapt", "B_full_update", "C_fasa_selective"]),
        memory=power("mnlB_power", M_SEEDS, ids, mnl_pilot, ["A_none", "B_all_notes"]),
        controls=controls())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the frozen report without writing")
    args = parser.parse_args()
    evidence = build()
    if args.check:
        require(json.loads(OUT.read_text(encoding="utf-8")) == evidence, "Report evidence changed")
        print("Verified", OUT)
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Wrote", OUT)
