"""MNL/FASA-M 四方对比：失败记忆注入的"记什么/取什么"消融。

信号源：chain100 失败轨迹（46 条，与 val 任务不相交）。
四臂（同 val 任务配对，唯一变量是注入内容）：
  A none          不注入
  B all_notes     全部失败笔记，不做检索过滤（无差别注入）
  C retrieved     全部失败笔记，检索 top-3（相关性过滤）
  D fasa_selective 归因引导：只用 llm_log 归因到 solver 的失败建笔记，检索 top-3
                   （归因决定"记什么"，检索决定"取什么"——FASA-M）

用法：
  python scripts/run_mnl.py --val-seeds 77 404 --val-n 60 --workers 8 --prefix mnl1_new
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT))

from eval.paired import mcnemar_two_sided

from baseline_mnl.notebook import build_notes, make_context_fn      # noqa: E402
from common.llm import get_client                                   # noqa: E402
from common.schema import load_trajectories                         # noqa: E402
from eval.judge import em                                           # noqa: E402
from eval.metrics import success_rate                               # noqa: E402
from mas.qa_chain_mas import QAChainMAS                             # noqa: E402
from tasks.hotpotqa import validation_batches                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="../results/traces/chain100_baseline.jsonl")
    ap.add_argument("--attributions", default="../results/attributions/chain100_llm_log.jsonl")
    ap.add_argument("--val-seeds", nargs="+", type=int, default=[77, 404])
    ap.add_argument("--val-n", type=int, default=60)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefix", default="mnl1_v2")
    args = ap.parse_args()

    client, effective = get_client(mode="api")
    print(f"[mnl] effective LLM mode: {effective}")
    if effective == "mock":
        sys.exit("[mnl] 需要 API 模式（笔记构建与判答都依赖真实 LLM）")

    trajs = load_trajectories(args.trace)
    failures = [t for t in trajs if not t.success]
    attributions = {p["traj_id"]: p.get("agent") for p in
                    (json.loads(l) for l in
                     Path(args.attributions).read_text(encoding="utf-8").splitlines() if l)}

    # 期望值藏在 judge_reason 里（EM vs gold '...'），从那里恢复
    import re
    def expected_of(t):
        m = re.search(r"EM vs gold '(.*)'$", t.judge_reason or "")
        return m.group(1) if m else "?"

    def failure_records(filter_agent: str | None) -> list[dict]:
        out = []
        for t in failures:
            if filter_agent and attributions.get(t.traj_id) != filter_agent:
                continue
            out.append({"question": json.loads(t.task_input).get("question", t.task_input)[:200],
                        "wrong": t.final_answer,
                        "correct": expected_of(t)})
        return out

    # --- 构建两种笔记本 ---
    all_notes = build_notes(failure_records(None), client)
    solver_notes = build_notes(failure_records("solver"), client)
    (PROJ / "results" / f"{args.prefix}_notebooks.json").write_text(
        json.dumps({"all": all_notes, "solver_only": solver_notes}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"[mnl] notes built: all={len(all_notes)} solver_only={len(solver_notes)}", flush=True)

    # --- 四臂 ---
    arms = {
        "A_none": None,
        "B_all_notes": make_context_fn(all_notes, k=None),
        "C_retrieved": make_context_fn(all_notes, k=args.top_k),
        "D_fasa_selective": make_context_fn(solver_notes, k=args.top_k),
    }

    exclude = {t.task_id for t in trajs}
    judge = lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'")  # noqa: E731
    pooled = {a: [] for a in arms}
    per_seed = {}

    task_ids = {}
    for seed, tasks in validation_batches(args.val_seeds, args.val_n, exclude):
        task_ids[seed] = [t.task_id for t in tasks]
        print(f"[mnl] seed={seed} val n={len(tasks)}", flush=True)
        per_seed[seed] = {}
        for name, ctx_fn in arms.items():
            mas = QAChainMAS(client, judge=judge, verifier_version="v0", solver_context_fn=ctx_fn)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                out = list(ex.map(mas.run, tasks))
            per_seed[seed][name] = success_rate(out)["rate"]
            pooled[name].append([bool(t.success) for t in out])
            print(f"[mnl]   {name}: {per_seed[seed][name]}", flush=True)

    def flips(x, y):
        b = sum(1 for xs, ys in zip(pooled[x], pooled[y]) for u, v in zip(xs, ys) if (not u) and v)
        c = sum(1 for xs, ys in zip(pooled[x], pooled[y]) for u, v in zip(xs, ys) if u and (not v))
        return {"improved": b, "regressed": c,
                "p": round(mcnemar_two_sided(b, c), 4)}

    mean = {a: round(sum(per_seed[s][a] for s in args.val_seeds) / len(args.val_seeds), 4)
            for a in arms}
    summary = {"task_ids": task_ids, "outcomes": pooled,
               "notes": {"all": len(all_notes), "solver_only": len(solver_notes)},
               "config": {"val_seeds": args.val_seeds, "val_n": args.val_n, "top_k": args.top_k},
               "per_seed": {str(s): per_seed[s] for s in args.val_seeds},
               "mean": mean,
               "paired_mcnemar_vs_A": {a: flips("A_none", a) for a in ("B_all_notes", "C_retrieved", "D_fasa_selective")},
               "C_vs_D": flips("C_retrieved", "D_fasa_selective")}
    (PROJ / "results" / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"mean": mean, "vs_A": summary["paired_mcnemar_vs_A"]},
                     ensure_ascii=False, indent=2))
    print(f"[mnl] done -> results/{args.prefix}_summary.json")


if __name__ == "__main__":
    main()
