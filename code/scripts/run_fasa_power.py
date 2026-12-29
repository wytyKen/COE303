"""Phase 4 功效升级：FASA 选择性 vs 全量更新 vs 不更新，3 seeds × n=100，配对 McNemar。

三臂全部复用已产出的提示词（不重新计算梯度，臂间严格同物）：
  A no-adapt        v0
  B full-update     v_bp1（solver+verifier，来自 tb1_prompts.json）
  C fasa-selective  v_fasa1（仅 solver，来自 fasa1_prompts.json）
每个 seed 采样独立 val（互不相交，且排除梯度源 chain100 的任务），三臂同任务配对。

用法：
  python scripts/run_fasa_power.py --seeds 99 202 303 --n 100 --workers 8 --prefix power1_new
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

from common.llm import get_client                                  # noqa: E402
from common.schema import load_trajectories                        # noqa: E402
from eval.judge import em                                          # noqa: E402
from eval.metrics import success_rate                              # noqa: E402
from mas.qa_chain_mas import PROMPTS_QA_CHAIN, QAChainMAS           # noqa: E402
from tasks.hotpotqa import validation_batches                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="../results/traces/chain100_baseline.jsonl")
    ap.add_argument("--tb-prompts", default="../results/tb1_prompts.json")
    ap.add_argument("--fasa-prompts", default="../results/fasa1_prompts.json")
    ap.add_argument("--seeds", nargs="+", type=int, default=[99, 202, 303])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--pilot-seeds", nargs="+", type=int, default=[99])
    ap.add_argument("--pilot-n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefix", default="power1_v2")
    args = ap.parse_args()

    client, effective = get_client(mode="api")
    print(f"[power] effective LLM mode: {effective}")

    # 注册三臂提示词（全部复用已产出物）
    full = json.loads(Path(args.tb_prompts).read_text(encoding="utf-8"))["updated"]
    if set(full) != {"solver", "verifier"} or not all(full.values()):
        raise ValueError("B requires both updated prompts")
    for agent, prompt in full.items():
        PROMPTS_QA_CHAIN[agent]["v_bp1"] = prompt
    candidate = json.loads(Path(args.fasa_prompts).read_text(encoding="utf-8"))["updated"]
    if not set(candidate) <= {"solver", "verifier"} or not all(candidate.values()):
        raise ValueError("Invalid FASA prompt set")
    for agent, prompt in candidate.items():
        PROMPTS_QA_CHAIN[agent]["v_fasa1"] = prompt

    exclude = {t.task_id for t in load_trajectories(args.trace)}  # 梯度源任务全部排除
    judge = lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'")  # noqa: E731

    ARMS = {"A_no_adapt": ("v0", "v0"),
            "B_full_update": ("v_bp1", "v_bp1"),
            "C_fasa_selective": tuple("v_fasa1" if a in candidate else "v0"
                                      for a in ("solver", "verifier"))}

    def run_val(tasks, solver_v, verifier_v):
        mas = QAChainMAS(client, judge=judge, solver_version=solver_v, verifier_version=verifier_v)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            return list(ex.map(mas.run, tasks))

    per_seed, pooled = {}, {arm: [] for arm in ARMS}
    for seed, tasks in validation_batches(args.seeds, args.n, exclude,
                                          args.pilot_seeds, args.pilot_n):
        print(f"[power] seed={seed} val n={len(tasks)}", flush=True)
        per_seed[seed] = {}
        seed_rows = [{"task_id": t.task_id} for t in tasks]
        for arm, (sv, vv) in ARMS.items():
            out = run_val(tasks, sv, vv)
            per_seed[seed][arm] = success_rate(out)["rate"]
            pooled[arm].append([bool(t.success) for t in out])
            for row, t in zip(seed_rows, out):
                row[arm] = bool(t.success)
            print(f"[power]   {arm}: {per_seed[seed][arm]}", flush=True)
        (PROJ / "results" / f"{args.prefix}_seed{seed}_outcomes.jsonl").write_text(
            "\n".join(json.dumps(r) for r in seed_rows), encoding="utf-8")

    # --- 汇总：每 seed 率 + 均值；配对 McNemar（跨 seed 合并 discordant） ---
    def pooled_flips(x: str, y: str):
        b = sum(1 for xs, ys in zip(pooled[x], pooled[y]) for a, c in zip(xs, ys) if (not a) and c)
        c = sum(1 for xs, ys in zip(pooled[x], pooled[y]) for a, c in zip(xs, ys) if a and (not c))
        return b, c, mcnemar_two_sided(b, c)

    summary = {
        "config": {"seeds": args.seeds, "n_per_seed": args.n, "arms": ARMS},
        "per_seed": per_seed,
        "mean": {a: round(sum(per_seed[s][a] for s in args.seeds) / len(args.seeds), 4)
                 for a in ARMS},
        "paired_mcnemar": {
            "A_vs_C": dict(zip(("improved", "regressed", "p"), pooled_flips("A_no_adapt", "C_fasa_selective"))),
            "A_vs_B": dict(zip(("improved", "regressed", "p"), pooled_flips("A_no_adapt", "B_full_update"))),
            "B_vs_C": dict(zip(("improved", "regressed", "p"), pooled_flips("B_full_update", "C_fasa_selective"))),
        },
    }
    (PROJ / "results" / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["mean"], indent=2))
    print(json.dumps(summary["paired_mcnemar"], ensure_ascii=False, indent=2))
    print(f"[power] done -> results/{args.prefix}_summary.json")


if __name__ == "__main__":
    main()
