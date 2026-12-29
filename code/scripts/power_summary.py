"""从已落盘的逐任务结果离线汇总功效实验（无需重跑）。

用法：python scripts/power_summary.py --prefix power1 --seeds 99 202 303
输入：results/<prefix>_seed<seed>_outcomes.jsonl（run_fasa_power.py 产出）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT))

from eval.paired import mcnemar_two_sided

ARMS = ["A_no_adapt", "B_full_update", "C_fasa_selective"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="power1")
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    args = ap.parse_args()

    rows = []
    for seed in args.seeds:
        f = PROJ / "results" / f"{args.prefix}_seed{seed}_outcomes.jsonl"
        rows.extend(json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l)
    print(f"[summary] rows={len(rows)}")

    per_seed = {}
    for seed in args.seeds:
        f = PROJ / "results" / f"{args.prefix}_seed{seed}_outcomes.jsonl"
        rs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l]
        per_seed[seed] = {a: round(sum(r[a] for r in rs) / len(rs), 3) for a in ARMS}

    mean = {a: round(sum(per_seed[s][a] for s in args.seeds) / len(args.seeds), 4)
            for a in ARMS}

    def flips(x, y):
        b = sum(1 for r in rows if (not r[x]) and r[y])
        c = sum(1 for r in rows if r[x] and (not r[y]))
        return {"improved": b, "regressed": c, "p": round(mcnemar_two_sided(b, c), 4)}

    summary = {"per_seed": {str(s): per_seed[s] for s in args.seeds}, "mean": mean,
               "paired_mcnemar": {"A_vs_C": flips("A_no_adapt", "C_fasa_selective"),
                                  "A_vs_B": flips("A_no_adapt", "B_full_update"),
                                  "B_vs_C": flips("B_full_update", "C_fasa_selective")}}
    (PROJ / "results" / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
