"""Prequential HotpotQA evaluation with past-only feedback.

Each arm uses its own previous failures. Identical model inputs within a task
share one model draw. A control arm cannot affect another arm's updates.
"""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from baseline_mnl.notebook import build_notes, make_context_fn
from common.recorded import ScopedClient, digest
from eval.paired import compare
from eval.judge import answer_metrics, hotpot_normalize
from failure_attribution.attribute import attribute
from mas.qa_chain_mas import QAChainMAS
from tasks.hotpotqa import DEFAULT_PARQUET
from tasks.toy import Task


def load_stream(path: Path):
    spec = json.loads(path.read_text(encoding="utf8"))
    df = pd.read_parquet(DEFAULT_PARQUET, columns=["id", "question", "answer"])
    exclude = set(spec["excluded_ids"])
    if len(exclude) != 909 or spec["batch_size"] != 16 or spec["seed"] != 181203:
        raise ValueError("Unexpected protocol")
    def normalize(q):
        return " ".join(q.casefold().split())
    seen = {normalize(q) for q in df[df.id.isin(exclude)].question}
    tasks = []
    for row in df.sample(frac=1, random_state=spec["seed"]).itertuples():
        if row.id in exclude or normalize(row.question) in seen:
            continue
        seen.add(normalize(row.question))
        tasks.append(Task(row.id, {"question": row.question}, str(row.answer)))
        if len(tasks) == 96:
            break
    if len(tasks) != 96 or [t.task_id for t in tasks] != spec["ids"]:
        raise ValueError("Cannot reconstruct the archived stream")
    return [tasks[i:i+16] for i in range(0,len(tasks),16)]


def choose(predictions):
    """Fixed one-role budget, using only last batch's S/V votes. Tie -> S."""
    counts = Counter(p.get("agent") for p in predictions)
    return "V" if counts["verifier"] > counts["solver"] else "S"


def run_stream(journal, batches, workers=6):
    ids = [t.task_id for batch in batches for t in batch]
    if len(ids) != len(set(ids)) or not batches or not all(batches):
        raise ValueError("Stream batches must be nonempty with disjoint IDs")
    history, rows, memory, frozen = [], [], [], []
    selected = "A"
    for idx, batch in enumerate(batches):
        included = ("A",) if idx == 0 else ("A","S","V","B","frozen","growing")
        # Lists are copied before dispatch; no writes occur until all tasks finish.
        snapshots = {"growing": list(memory), "frozen": list(frozen)}
        def run_one(t):
            record, traces = {}, {}
            for a in included:
                context = make_context_fn(snapshots[a], 3) if snapshots.get(a) else None
                client = ScopedClient(journal, "qa/" + t.task_id)
                qa = QAChainMAS(client, solver_context_fn=context,
                                solver_version="v_bp1" if a in ("S","B") else "v0",
                                verifier_version="v_bp1" if a in ("V","B") else "v0")
                tr = qa.run(t)
                traces[a] = tr
                record[a] = dict(correct=tr.success, answer=tr.final_answer, keys=client.keys,
                                 usage=vars(tr.usage),
                                 verdicts=[s.parsed["verdict"] for s in tr.steps if s.agent=="verifier"])
            random_arm = ("S","V")[int(digest(["303", t.task_id])[:8],16) % 2]
            row = dict(batch=idx, task_id=t.task_id, selected=selected,
                       random=random_arm if idx else "A", outcomes=record)
            return row, traces[selected], traces["growing" if idx else "A"]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_one, batch))
        rows.extend(row for row, _, _ in results)
        # The current batch is now closed. Each learner only sees its own feedback.
        event = dict(batch=idx, selected=selected, notes_before=len(memory),
                     scores={a:sum(row["outcomes"][a]["correct"] for row,_,_ in results)
                             for a in included}, votes=[], memory_source=[], added=[], note_keys=[])
        if idx:
            event["changed_solver_requests"] = sum(
                r["outcomes"]["frozen"]["keys"][1] != r["outcomes"]["growing"]["keys"][1]
                for r, _, _ in results)
            event["changed_final_answers"] = sum(
                hotpot_normalize(r["outcomes"]["frozen"]["answer"]) !=
                hotpot_normalize(r["outcomes"]["growing"]["answer"]) for r, _, _ in results)
        if idx < len(batches)-1:
            def vote(tr):
                client = ScopedClient(journal, "vote/" + tr.task_id)
                prediction = attribute(tr, client, "llm_log")
                return dict(task_id=tr.task_id, agent=prediction.get("agent"), key=client.keys[0])
            with ThreadPoolExecutor(max_workers=workers) as pool:
                event["votes"] = list(pool.map(vote, [tr for _,tr,_ in results if not tr.success]))
            selected = choose(event["votes"])
            failed = []
            for task, (_, _, tr) in zip(batch, results):
                if not tr.success:
                    failed.append(dict(question=task.input["question"], wrong=tr.final_answer,
                                       correct=task.expected))
                    event["memory_source"].append(task.task_id)
            notes_client = ScopedClient(journal, f"notes/{idx}")
            added = build_notes(failed, notes_client) if failed else []
            if failed and not added:
                raise ValueError("Missing batch notes")
            event["added"] = added
            event["note_keys"] = notes_client.keys
            memory.extend(added)
            if idx == 0:
                frozen = memory.copy()
        event["notes_after"] = len(memory)
        history.append(event)
        print("batch",idx,"role", event["selected"], "scores",event["scores"],
              "notes",event["notes_before"],"->",len(memory),flush=True)

    scores = {}
    eval_rows = [r for r in rows if r["batch"]]
    if eval_rows:
        gold = {t.task_id:t.expected for batch in batches[1:] for t in batch}
        for arm in ("A","S","V","B","selected","random","frozen","growing"):
            out = [r["outcomes"][r.get(arm,arm)] for r in eval_rows]
            official = [answer_metrics(v["answer"],gold[r["task_id"]]) for v,r in zip(out,eval_rows)]
            costs = {k:sum(v["usage"][k] for v in out)
                     for k in ("api_calls", "prompt_tokens","completion_tokens")}
            scores[arm] = dict(hits=sum(v["correct"] for v in out), n=len(out),
                               official_hits=sum(int(x) for x,_ in official),
                               official_f1=round(sum(y for _,y in official)/len(out),5),
                               retries=sum(len(v["verdicts"])>1 for v in out), **costs)
        def result(r, a):
            return r["outcomes"][r.get(a,a)]["correct"]
        comparisons = {}
        for x, y in (("A","S"),("A","V"),("A","B"),("S","B"),("V","B"),("S","selected"),
                     ("random","selected"),("A","selected"),("A","growing"),("frozen","growing")):
            values = [{k:result(r,k) for k in (x,y)} for r in eval_rows]
            stat = compare(values,x,y)
            if y in ("growing","selected"):
                # Adaptive assignments depend on earlier outcomes; no IID inference.
                del stat["p"], stat["ci95_pp"]
            comparisons[x+"_vs_"+y] = stat
    else:
        comparisons = {}
    overhead = {}
    for role in ("vote","notes","notes/0"):
        calls = [r for k,r in journal.rows.items() if k in journal.used and
                 (r["scope"] == role or r["scope"].startswith(role+"/"))]
        overhead[role] = {key:sum(r["usage"][key] for r in calls)
                          for key in ("api_calls","prompt_tokens","completion_tokens")}
    overhead["warmup"] = {key:sum(r["outcomes"]["A"]["usage"][key] for r in rows if r["batch"] == 0)
                          for key in ("api_calls","prompt_tokens","completion_tokens")}
    # Logical standalone cost across the whole stream. Cached identical requests
    # across arms cost only once in the physical log, not in these estimates.
    for arm, result in scores.items():
        extra = {"frozen":"notes/0", "growing":"notes", "selected":"vote"}.get(arm)
        sources = [result, overhead["warmup"]] + ([overhead[extra]] if extra else [])
        result["total_calls"] = sum(x["api_calls"] for x in sources)
        result["total_tokens"] = sum(x["prompt_tokens"]+x["completion_tokens"] for x in sources)
    return dict(scores=scores, comparisons=comparisons, batches=history, tasks=rows,
                overhead=overhead, usage=journal.stats())
