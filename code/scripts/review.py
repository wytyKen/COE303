"""Post-audit experiments. Replay is offline by default. Only --live can send requests."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.llm import LLMResponse, extract_json
from common.recorded import Journal, ScopedClient, save_json
from common.schema import Usage, load_trajectories
from eval.judge import answer_metrics, em
from eval.paired import compare
from mas.qa_chain_mas import QAChainMAS
from scripts.run_controls import gold_of, register_prompts
from tasks.toy import Task

RESULTS = ROOT.parent / "results"
REVIEW = RESULTS / "review"
SEEDS = (99, 202, 303)


def ensure(cond, message):
    if not cond:
        raise ValueError(message)


def historical(arm):
    data = {}
    for seed in SEEDS:
        ts = load_trajectories(RESULTS / "controls" / f"ctl_seed{seed}_{arm}.jsonl")
        ensure(len(ts) == 100, "Unexpected control size")
        for t in ts:
            ensure(len(t.steps) == 4 and gold_of(t) is not None, "Unexpected prefix")
            data[(seed, t.task_id)] = t
    ensure(len(data) == 300, "Duplicate in same seed")
    return data


def parallel(args, fn, items):
    work = items[:2] if args.probe else items
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return list(pool.map(fn, work))


class HistoricalPrefix:
    """Serve exactly the original four outputs, verifying question and all payloads."""
    def __init__(self, source, suffix):
        self.source = source
        self.suffix = suffix
        self.index = 0

    def chat(self, messages, **kwargs):
        if self.index == 4:
            return self.suffix.chat(messages, **kwargs)
        old = self.source.steps[self.index]
        self.index += 1
        ensure(json.loads(old.messages[-1]["content"]) == json.loads(messages[-1]["content"]),
               "Archived inputs diverged")
        return LLMResponse(old.output, Usage(), old.parsed.get("_finish_reason"))


def repair(args):
    register_prompts(RESULTS / "tb1_prompts.json")
    journal = Journal(args.out / "repair.jsonl", live=args.live, limit=60, thinking=True,
                      token_limit=600_000)
    source = {a: historical(a) for a in ("A", "B")}
    selected = [(a, seed, t) for a, records in source.items() for (seed, _), t in records.items()
                if (extract_json(t.steps[-1].output) or {}).get("verdict") == "NOT OK"]
    ensure(Counter(a for a, _, _ in selected) == {"A": 2, "B": 16}, "Unexpected rejection set")
    selected[1], selected[2] = selected[2], selected[1]  # probe one per arm

    def run_one(item):
        arm, seed, old = item
        suffix = ScopedClient(journal, f"{arm}/{seed}/{old.task_id}")
        client = HistoricalPrefix(old, suffix)
        version = "v_bp1" if arm == "B" else "v0"
        mas = QAChainMAS(client, solver_version=version, verifier_version=version)
        task = Task(old.task_id, json.loads(old.task_input), gold_of(old))
        tr = mas.run(task)
        ensure(len(tr.steps) == 7 and len(suffix.keys) == 3, "Expected one repair")
        ensure(all(a.prompt_version == b.prompt_version for a,b in zip(old.steps, tr.steps)),
               "Wrong original versions")
        return dict(arm=arm, seed=seed, task_id=old.task_id, original=old.success,
                    repaired=tr.success, previous=old.final_answer, answer=tr.final_answer,
                    last_verdict=tr.steps[-1].parsed["verdict"], keys=suffix.keys)

    rows = parallel(args, run_one, selected)
    scores = {}
    for arm in source:
        sub = [r for r in rows if r["arm"] == arm]
        stat = compare(sub, "original", "repaired")
        n = sum(t.success for t in source[arm].values())
        scores[arm] = dict(rejected=stat, old_total=n, hybrid_total=n+stat["improved"]-stat["regressed"])
    return dict(scores=scores, tasks=rows, usage=journal.stats())



def masked(t):
    """Project both conditions onto the same observable schema before asking a judge."""
    from copy import deepcopy
    row = deepcopy(t)
    for step in row.steps:
        ensure(step.agent in ("decomposer", "solver", "editor", "verifier"), "Unexpected role")
        step.prompt_version = "masked"
        payload = json.loads(step.messages[-1]["content"])
        allowed = {"decomposer": ["question"], "solver": ["question", "subquestions"],
                   "editor": ["question", "solver_answer"], "verifier": ["question", "answer"]}
        clean = {k:payload[k] for k in allowed[step.agent]}
        step.messages[-1]["content"] = json.dumps(clean, ensure_ascii=False)
        # Remove formatting differences, hidden keys and any reference field.
        step.output = json.dumps({k:v for k,v in step.parsed.items() if not k.startswith("_")}
                                 if step.agent != "verifier" else extract_json(step.output),
                                 ensure_ascii=False)
    row.config = {}
    row.judge_reason = ""
    row.task_meta = {}
    return row


def matched(args):
    from failure_attribution.attribute import attribute
    data = historical("A")
    oracle = historical("ORACLE")
    items = []
    for k, t in data.items():
        o = oracle[k]
        gold = gold_of(t)
        ensure(gold == gold_of(o) and t.task_input == o.task_input, "Mismatched controls")
        if t.success or o.success:
            continue
        if not all(r.steps[i].parsed.get("answer") for r in [t,o] for i in (1,2)):
            continue
        ensure(not em(t.steps[1].parsed["answer"], gold) and em(o.steps[1].parsed["answer"], gold),
               "Missing the two intended error types")
        items.extend([("solver",t), ("editor",o)])
    ensure(len(items) == 144 and len({t.task_id for _, t in items}) == 72, "Unexpected matched set")
    journal = Journal(args.out / "matched.jsonl", live=args.live, limit=150, token_limit=300_000)

    def predict(item):
        role, t = item
        client = ScopedClient(journal, t.traj_id)
        pred = attribute(masked(t), client, "llm_log")
        pred_role = str(pred.get("agent")).strip().lower()
        changed = not em(t.steps[1].parsed["answer"], t.steps[2].parsed["answer"])
        return dict(task_id=t.task_id, traj_id=t.traj_id, label=role, llm_log=pred_role,
                    step_correct=pred.get("step_id") == (1 if role=="solver" else 2),
                    changed="editor" if changed else "solver", fixed="solver", key=client.keys[0])

    rows = parallel(args, predict, items)
    scores = {}
    for method in ("fixed", "llm_log", "changed"):
        hit = [r[method] == r["label"] for r in rows]
        scores[method] = dict(n=len(rows), correct=sum(hit),
                              both=sum(x and y for x,y in zip(hit[::2],hit[1::2])),
                              by_role={role: dict(Counter(r[method] for r in rows if r["label"]==role))
                                       for role in ("solver","editor")})
    scores["llm_log"]["step_correct"] = sum(r["step_correct"] for r in rows)
    # The two trajectories of each question form a cluster. Fixed solver has one
    # hit per cluster. Two hits beats it, none loses, and one is a tie.
    wins = scores["llm_log"]["both"]
    ties = scores["llm_log"]["correct"] - 2 * wins
    losses = len(rows)//2 - wins - ties
    from eval.paired import mcnemar_two_sided
    scores["vs_fixed_by_question"] = dict(wins=wins, ties=ties, losses=losses,
                                          sign_test=mcnemar_two_sided(wins,losses))
    return dict(scores=scores, tasks=rows, usage=journal.stats())



def stream(args):
    from mas.stream import load_stream, run_stream
    register_prompts(RESULTS / "tb1_prompts.json")
    journal = Journal(args.out / "stream.jsonl", live=args.live, limit=1800, token_limit=1_000_000)
    batches = load_stream(REVIEW / "split.json")
    if args.probe:
        batches = [batches[0][:2]]
    return run_stream(journal, batches, args.workers)



def editor(args):
    """Hold the input to editing fixed. Score both editor outputs *before* verification."""
    from mas.stream import load_stream
    from mas.qa_chain_mas import PROMPTS_QA_CHAIN
    tasks = sum(load_stream(REVIEW / "split.json"), [])
    original = Journal(args.out / "stream.jsonl")
    experiment = Journal(args.out / "editor.jsonl", live=args.live, limit=108, token_limit=100_000)

    class Branch:
        def __init__(self, base, client):
            self.base, self.client = base, client
            self.count = 0

        def chat(self, messages, **kw):
            self.count += 1
            if self.count < 3:
                return self.base.chat(messages, **kw)
            if self.count == 3:
                ensure(messages[0]["content"] == PROMPTS_QA_CHAIN["editor"]["v_lossy"],
                       "Editor variant was not applied")
                return self.client.chat(messages, **kw)
            # Stop after the editor. The verifier does not enter this comparison.
            return LLMResponse('{"verdict":"SKIPPED"}', usage=Usage())

    def run_one(t):
        base = ScopedClient(original, "qa/" + t.task_id)
        ref = QAChainMAS(base, max_retries=0).run(t)
        client = ScopedClient(experiment, "edit/" + t.task_id)
        arm = QAChainMAS(Branch(base,client), editor_version="v_lossy", max_retries=0).run(t)
        ensure(ref.steps[2].messages == arm.steps[2].messages, "Inconsistent editor payload")
        ensure(arm.steps[2].prompt_version == "v_lossy" and len(client.keys)==1, "Wrong editor")
        values = dict(solver=ref.steps[1].parsed["answer"], normal=ref.steps[2].parsed["answer"],
                      lossy=arm.steps[2].parsed["answer"])
        return dict(task_id=t.task_id, key=client.keys[0], reference_keys=base.keys[:3],
                    answers=values, **{k:em(v,t.expected) for k,v in values.items()},
                    f1={k:answer_metrics(v,t.expected)[1] for k,v in values.items()})
    rows = parallel(args,run_one,tasks)
    scores = {a:dict(hits=sum(r[a] for r in rows),
                     f1=round(sum(r["f1"][a] for r in rows)/len(rows),5),
                     rescued=sum(not r["solver"] and r[a] for r in rows),
                     lost=sum(r["solver"] and not r[a] for r in rows))
              for a in ("solver","normal","lossy")}
    scores["paired"] = compare(rows,"normal","lossy")
    scores["changed"] = sum(not em(r["answers"]["normal"],r["answers"]["lossy"]) for r in rows)
    return dict(tasks=rows, scores=scores, usage=experiment.stats())


def main():
    studies = {"repair":repair, "matched":matched, "stream":stream, "editor":editor}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=[*studies, "all"], default="all", nargs="?")
    p.add_argument("--live", action="store_true", help="Issue missing calls using the configured paid API")
    p.add_argument("--out", type=Path, help="Defaults to the saved review, or results/new_study with --live")
    p.add_argument("--probe", action="store_true", help="Run a short prefix, do not publish metrics")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.out is None:
        args.out = RESULTS/"new_study" if args.live else REVIEW
    if args.check and (args.live or args.probe):
        p.error("--check requires offline full replay")
    for name, fn in studies.items():
        if args.study not in ("all", name):
            continue
        result = fn(args)
        print(name, json.dumps(result["usage"]), flush=True)
        print(json.dumps(result["scores"], ensure_ascii=False), flush=True)
        if not args.probe:
            ensure(not result["usage"]["unused"], "Unused responses. Use a clean study directory.")
            path = args.out / (name + "_summary.json")
            if args.check:
                ensure(result == json.loads(path.read_text(encoding="utf8")), f"{name} changed")
                print("Verified", path)
            else:
                save_json(path, result)


if __name__ == "__main__":
    main()
