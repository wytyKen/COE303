"""Phase 2 实验：Textual Backprop 基线的"文本梯度更新"评估。

流程：
  1. 从已有失败轨迹取失败样本（--trace）
  2. 对目标 agent 计算 textual gradient → 重写提示词 → 注册为 v_bp1
  3. 在独立验证集（--val-n，独立 seed）上跑 旧提示词 vs 新提示词 两批
  4. 输出成功率对比（适配前后 Δ）与成本

用法：
  python scripts/run_textual_bp.py --trace ../results/traces/chain100_baseline.jsonl \
      --val-n 20 --val-seed 99 --workers 6 --prefix tb1_new
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT))

from baseline_textual_bp.evolve import TextualBackprop            # noqa: E402
from common.llm import get_client                                 # noqa: E402
from common.schema import load_trajectories, save_trajectories     # noqa: E402
from eval.judge import em                                         # noqa: E402
from eval.metrics import success_rate, usage_summary               # noqa: E402
from mas.qa_chain_mas import PROMPTS_QA_CHAIN, QAChainMAS          # noqa: E402
from tasks.hotpotqa import load_hotpot_tasks                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, help="失败样本来源轨迹文件")
    ap.add_argument("--val-n", type=int, default=20)
    ap.add_argument("--val-seed", type=int, default=99)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--targets", nargs="+", choices=["solver", "verifier"], default=["solver", "verifier"])
    ap.add_argument("--prefix", default="tb")
    ap.add_argument("--resume-prompts", action="store_true",
                    help="若 results/<prefix>_prompts.json 已存在则复用，不重新计算梯度")
    args = ap.parse_args()

    client, effective = get_client(mode="api")
    print(f"[tbp] effective LLM mode: {effective}")
    trajs = load_trajectories(args.trace)
    failures = [t for t in trajs if not t.success]
    print(f"[tbp] failure samples: {len(failures)}")

    # 1-2. 文本梯度 + 提示词重写 → 注册为新版本 v_bp1（可从上次运行恢复，保证前后对比一致性）
    prompts_file = PROJ / "results" / f"{args.prefix}_prompts.json"
    gradients, updated = {}, {}
    if args.resume_prompts and prompts_file.exists():
        saved = json.loads(prompts_file.read_text(encoding="utf-8"))
        gradients, updated = saved.get("gradients", {}), saved.get("updated", {})
        print(f"[tbp] resumed prompts for: {list(updated)}")
    else:
        tbp = TextualBackprop(client)
        gradients = tbp.compute_gradients(failures, args.targets)
        print(f"[tbp] gradients for: {list(gradients)}")
        current = {a: PROMPTS_QA_CHAIN[a]["v0"] for a in gradients}
        updated = tbp.apply_gradients(current, gradients)

    if set(updated) != set(args.targets) or not all(updated.values()):
        raise ValueError("Incomplete prompt update. Check target agents and saved prompts.")
    version_map = {"solver": "v0", "verifier": "v0"}  # 当前生效版本（v0）；被更新的 agent 换成 v_bp1
    for agent, new_prompt in updated.items():
        PROMPTS_QA_CHAIN[agent]["v_bp1"] = new_prompt
        version_map[agent] = "v_bp1"
    (PROJ / "results" / f"{args.prefix}_prompts.json").write_text(
        json.dumps({"gradients": gradients, "updated": updated}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    # 3. 独立验证集上对比（判分 EM；编辑器固定 v0、verifier 基线档，保证公平）
    val_tasks = load_hotpot_tasks(n=args.val_n, seed=args.val_seed,
                                  exclude_ids={t.task_id for t in trajs})
    judge = lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'")  # noqa: E731

    def run_val(solver_v: str, verifier_v: str, tag: str):
        from concurrent.futures import ThreadPoolExecutor
        mas = QAChainMAS(client, judge=judge, solver_version=solver_v,
                         verifier_version=verifier_v)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            out = list(ex.map(mas.run, val_tasks))
        sr = success_rate(out)
        us = usage_summary(out)
        print(f"[tbp] {tag}: success={sr['rate']} usage={us}", flush=True)
        return {"success": sr, "usage": us}, out

    before, out_before = run_val("v0", "v0", "before(v0)")
    # 新提示词：被更新的 agent 换 v_bp1（verifier 未更新则保持基线档）
    after_cfg = {"solver_version": version_map["solver"],
                 "verifier_version": version_map["verifier"]}
    after, out_after = run_val(after_cfg["solver_version"], after_cfg["verifier_version"],
                               tag="after(v_bp1)")

    summary = {"gradients_targets": list(gradients),
               "before": before, "after": after,
               "config": after_cfg, "val": {"n": args.val_n, "seed": args.val_seed}}
    (PROJ / "results" / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    save_trajectories(out_before, PROJ / "results" / "traces" / f"{args.prefix}_before.jsonl")
    save_trajectories(out_after, PROJ / "results" / "traces" / f"{args.prefix}_after.jsonl")
    print(f"[tbp] done -> results/{args.prefix}_summary.json")


if __name__ == "__main__":
    main()
