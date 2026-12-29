"""Phase 3 实验：MaAS 简化 supernet（按难度路由）vs 均匀深链。

同任务集跑两批：
  - supernet：LLM 路由器采样 easy/medium/hard 子网（省成本假设）
  - uniform ：每题都走完整 4-agent 深链（QAChainMAS，上限对照）
输出：总体与"路由难度分桶"的 (成功率, 平均调用数) 对比。

用法：
  python scripts/run_maas.py --n 60 --seed 5 --workers 6 --prefix maas60_new
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT))

from baseline_maas.supernet import SupernetMAS                     # noqa: E402
from common.llm import get_client                                  # noqa: E402
from common.schema import save_trajectories                        # noqa: E402
from eval.judge import em                                          # noqa: E402
from eval.metrics import usage_summary                             # noqa: E402
from mas.qa_chain_mas import QAChainMAS                            # noqa: E402
from tasks.hotpotqa import load_hotpot_tasks                       # noqa: E402


def rate(trajs):
    return round(sum(1 for t in trajs if t.success) / len(trajs), 3) if trajs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--prefix", default="maas")
    ap.add_argument("--verifier", default="v1", help="supernet/深链共用的验证档")
    args = ap.parse_args()

    client, effective = get_client(mode="api")
    print(f"[maas] effective LLM mode: {effective}")
    tasks = load_hotpot_tasks(n=args.n, seed=args.seed)
    judge = lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'")  # noqa: E731

    def run_batch(mas):
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            return list(ex.map(mas.run, tasks))

    # 1) supernet 路由版
    sup = run_batch(SupernetMAS(client, judge=judge, verifier_version=args.verifier))
    save_trajectories(sup, PROJ / "results" / "traces" / f"{args.prefix}_supernet.jsonl")

    # 2) 均匀深链对照（同验证档、同编辑器，保证只有"路由"这一个变量）
    uni = run_batch(QAChainMAS(client, judge=judge, verifier_version=args.verifier))
    save_trajectories(uni, PROJ / "results" / "traces" / f"{args.prefix}_uniform.jsonl")

    # 3) 汇总：总体 + 按路由难度分桶
    buckets = defaultdict(lambda: {"sup": [], "calls": []})
    for t in sup:
        d = t.task_meta.get("routed_difficulty", "?")
        buckets[d]["sup"].append(t)
        buckets[d]["calls"].append(t.usage.api_calls)
    summary = {
        "supernet": {"success": rate(sup), "usage": usage_summary(sup)},
        "uniform_deep": {"success": rate(uni), "usage": usage_summary(uni)},
        "by_routed_difficulty": {
            d: {"n": len(b["sup"]), "success": rate(b["sup"]),
                "avg_api_calls": round(sum(b["calls"]) / len(b["calls"]), 2)}
            for d, b in sorted(buckets.items())},
        "config": {"n": args.n, "seed": args.seed, "verifier": args.verifier},
    }
    (PROJ / "results" / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[maas] done -> results/{args.prefix}_summary.json")


if __name__ == "__main__":
    main()
