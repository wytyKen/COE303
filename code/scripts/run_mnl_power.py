"""MNL B 臂功效确认：全量笔记注入 vs 不注入，3 新 seed × n=100，配对 McNemar。

复用 mnl1_notebooks.json 的 "all" 笔记本（与首轮 B 臂同一产物，臂间同物可比）。
val 用全新 seed（501/502/503），排除梯度源 chain100 任务。
逐 seed 落盘 outcomes（可断点重算，见 scripts/power_summary.py 思路）。

用法：
  python scripts/run_mnl_power.py --notebook ../results/mnl1_notebooks.json \
      --seeds 501 502 503 --val-n 100 --workers 8 --prefix mnlB_power_new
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

from baseline_mnl.notebook import make_context_fn                   # noqa: E402
from common.llm import get_client                                   # noqa: E402
from common.schema import load_trajectories                         # noqa: E402
from eval.judge import em                                           # noqa: E402
from eval.metrics import success_rate                               # noqa: E402
from mas.qa_chain_mas import QAChainMAS                             # noqa: E402
from tasks.hotpotqa import validation_batches                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", default="../results/mnl1_notebooks.json")
    ap.add_argument("--trace", default="../results/traces/chain100_baseline.jsonl")
    ap.add_argument("--seeds", nargs="+", type=int, default=[501, 502, 503])
    ap.add_argument("--val-n", type=int, default=100)
    ap.add_argument("--pilot-seeds", nargs="+", type=int, default=[77, 404])
    ap.add_argument("--pilot-n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefix", default="mnlB_power_v2")
    args = ap.parse_args()

    client, effective = get_client(mode="api")
    print(f"[mnlB] effective LLM mode: {effective}")

    notebook = json.loads(Path(args.notebook).read_text(encoding="utf-8"))["all"]
    print(f"[mnlB] notebook notes: {len(notebook)}")
    exclude = {t.task_id for t in load_trajectories(args.trace)}
    judge = lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'")  # noqa: E731

    arms = {"A_none": None, "B_all_notes": make_context_fn(notebook, k=None)}

    per_seed, pooled = {}, {a: [] for a in arms}
    for seed, tasks in validation_batches(args.seeds, args.val_n, exclude,
                                          args.pilot_seeds, args.pilot_n):
        out_file = PROJ / "results" / f"{args.prefix}_seed{seed}_outcomes.jsonl"
        if out_file.exists():
            rows = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines() if l]
            if [r["task_id"] for r in rows] != [t.task_id for t in tasks]:
                raise ValueError(f"Checkpoint {out_file} has different tasks. Use a new prefix.")
            print(f"[mnlB] seed={seed} resumed from {out_file.name}")
            per_seed[seed] = {a: round(sum(r[a] for r in rows) / len(rows), 3) for a in arms}
            for a in arms:
                pooled[a].append([bool(r[a]) for r in rows])
            continue
        print(f"[mnlB] seed={seed} val n={len(tasks)}", flush=True)
        rows = [{"task_id": t.task_id} for t in tasks]
        per_seed[seed] = {}
        for arm, ctx_fn in arms.items():
            mas = QAChainMAS(client, judge=judge, verifier_version="v0", solver_context_fn=ctx_fn)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                out = list(ex.map(mas.run, tasks))
            per_seed[seed][arm] = success_rate(out)["rate"]
            pooled[arm].append([bool(t.success) for t in out])
            for row, t in zip(rows, out):
                row[arm] = bool(t.success)
            print(f"[mnlB]   {arm}: {per_seed[seed][arm]}", flush=True)
        out_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    b = sum(1 for xs, ys in zip(pooled["A_none"], pooled["B_all_notes"])
            for u, v in zip(xs, ys) if (not u) and v)
    c = sum(1 for xs, ys in zip(pooled["A_none"], pooled["B_all_notes"])
            for u, v in zip(xs, ys) if u and (not v))
    summary = {"config": {"seeds": args.seeds, "n_per_seed": args.val_n,
                          "notes": len(notebook)},
               "per_seed": {str(s): per_seed[s] for s in args.seeds},
               "mean": {a: round(sum(per_seed[s][a] for s in args.seeds) / len(args.seeds), 4)
                        for a in arms},
               "paired_mcnemar_A_vs_B": {"B_improved": b, "B_regressed": c,
                                         "p": round(mcnemar_two_sided(b, c), 4)}}
    (PROJ / "results" / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[mnlB] done -> results/{args.prefix}_summary.json")


if __name__ == "__main__":
    main()
