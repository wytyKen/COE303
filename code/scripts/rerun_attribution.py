"""在已落盘的轨迹上补跑/重跑归因方法（不重跑 MAS，省 API 与时间）。

用法：
  python scripts/rerun_attribution.py --trace ../results/traces/chain100_baseline.jsonl \
      --methods llm_log step_by_step --prefix chain100 [--tolerance 1]
前提：轨迹的 task_meta.fault_injection 已由 run_pipeline.derive_gold 写入。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT))

from common.llm import get_client                                  # noqa: E402
from common.schema import load_trajectories                        # noqa: E402
from eval.metrics import score_attributions                        # noqa: E402
from failure_attribution.attribute import run_attribution          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--methods", nargs="+",
                    default=["single_agent", "llm_log", "step_by_step"])
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--tolerance", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mode", choices=["mock", "api"], default="api",
                    help="默认 api——对已采集的真实轨迹补跑归因时几乎总是要用 API")
    args = ap.parse_args()

    trajs = load_trajectories(args.trace)
    failed = [t for t in trajs if not t.success]
    print(f"[rerun] {len(trajs)} trajectories, {len(failed)} failures")
    client, effective = get_client(mode=args.mode)
    print(f"[rerun] effective LLM mode: {effective}")
    if effective == "mock" and "hotpot" in args.trace:
        print("[rerun][warn] mock 判官跑 hotpot 轨迹只会输出缺省回复，数字无意义！")
    out_dir = PROJ / "results" / "attributions"
    out_dir.mkdir(parents=True, exist_ok=True)

    for method in args.methods:
        preds = run_attribution(failed, client, method=method, workers=args.workers)
        out = out_dir / f"{args.prefix}_{method}.jsonl"
        out.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in preds),
                       encoding="utf-8")
        scores = score_attributions(preds, trajs, tolerance=args.tolerance)
        print(f"[rerun] {method}: {scores}")


if __name__ == "__main__":
    main()
