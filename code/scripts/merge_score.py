"""合并多个 run 的失败轨迹与归因记录，按实际标签分布评分。

用法：
  python scripts/merge_score.py --runs chain100 chain50_lossy --tolerance 1

约定：每个 run 有 results/traces/<run>_baseline.jsonl 与
results/attributions/<run>_<method>.jsonl；gold 已写入 task_meta.fault_injection。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT))

from common.schema import load_trajectories                       # noqa: E402
from eval.metrics import score_attributions                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+",
                    default=["single_agent", "llm_log", "step_by_step"])
    ap.add_argument("--tolerance", type=int, default=1)
    args = ap.parse_args()

    all_trajs, preds_by_method = [], {m: [] for m in args.methods}
    for run in args.runs:
        trajs = load_trajectories(PROJ / "results" / "traces" / f"{run}_baseline.jsonl")
        all_trajs.extend(trajs)
        for m in args.methods:
            f = PROJ / "results" / "attributions" / f"{run}_{m}.jsonl"
            if f.exists():
                preds_by_method[m].extend(json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l)

    failed = [t for t in all_trajs if not t.success]
    gold_dist = Counter(t.task_meta["fault_injection"]["agent"]
                        for t in failed if t.task_meta.get("fault_injection"))
    print(f"[merge] runs={args.runs}  trajectories={len(all_trajs)}  failures={len(failed)}")
    print(f"[merge] gold 根因分布: {dict(gold_dist)}  无gold: {len(failed) - sum(gold_dist.values())}")

    for m in args.methods:
        scores = score_attributions(preds_by_method[m], all_trajs, tolerance=args.tolerance)
        print(f"[merge] {m}: {scores}")


if __name__ == "__main__":
    main()
