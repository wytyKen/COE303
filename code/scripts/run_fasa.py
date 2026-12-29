"""Phase 4：FASA 选择性适配最小实现 —— 课程主方法的首个实验。

机制链：失败轨迹 → 失败归因（llm_log 产物）→ **选择器**（只更新被归因比例高的
agent，其余冻结）→ 对被选中 agent 仅用"归因到它"的失败样本计算文本梯度 →
重写提示词（v_fasa1）。

三臂同验证集（与 tb1 同 val seed，可配对比较）：
  A. no-adapt        v0，不更新
  B. full-update     textual BP 式全量更新（solver+verifier，复用 tb1 已产出的 v_bp1）
  C. fasa-selective  仅更新被归因 agent（预期 = solver），verifier 冻结

B 与 C 比较两套策略。目标角色、所取示例和独立生成的提示词都可能不同。

用法：
  python scripts/run_fasa.py --trace ../results/traces/chain100_baseline.jsonl \
      --attributions ../results/attributions/chain100_llm_log.jsonl \
      --tb-prompts ../results/tb1_prompts.json --val-n 20 --val-seed 99 --prefix fasa1_new
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT))

from baseline_textual_bp.evolve import TextualBackprop             # noqa: E402
from common.llm import get_client                                  # noqa: E402
from common.schema import load_trajectories, save_trajectories      # noqa: E402
from eval.judge import em                                          # noqa: E402
from eval.metrics import success_rate, usage_summary                # noqa: E402
from mas.qa_chain_mas import PROMPTS_QA_CHAIN, QAChainMAS           # noqa: E402
from tasks.hotpotqa import load_hotpot_tasks                       # noqa: E402


def select_agents(attributions: list[dict], threshold: float) -> tuple[list[str], dict]:
    """FASA 选择器：被归因比例 ≥ threshold 的 agent 入选更新名单。

    归因为 None（判官拒绝）不计入分母——它们是"不知道该怪谁"的样本，
    选择器对其保守：不据此扩大更新面。
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    tally = Counter(p["agent"] for p in attributions
                    if p.get("agent") in ("decomposer", "solver", "editor", "verifier"))
    non_null = sum(tally.values())
    selected = sorted(a for a, c in tally.items()
                      if a in ("solver", "verifier") and c / non_null >= threshold)
    detail = {"attribution_tally": dict(tally), "non_null": non_null,
              "threshold": threshold, "selected": selected}
    return selected, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--attributions", required=True, help="llm_log 归因产物 jsonl")
    ap.add_argument("--tb-prompts", required=True, help="textual BP 全量更新的提示词（B 臂）")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--val-n", type=int, default=20)
    ap.add_argument("--val-seed", type=int, default=99)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--prefix", default="fasa")
    args = ap.parse_args()

    client, effective = get_client(mode="api")
    print(f"[fasa] effective LLM mode: {effective}")
    trajs = load_trajectories(args.trace)
    by_id = {t.traj_id: t for t in trajs}
    failures = [t for t in trajs if not t.success]
    attributions = [json.loads(l) for l in
                    Path(args.attributions).read_text(encoding="utf-8").splitlines() if l]

    # --- 选择器：归因 → 改谁 ---
    tb_prompts = json.loads(Path(args.tb_prompts).read_text(encoding="utf-8"))["updated"]
    if set(tb_prompts) != {"solver", "verifier"} or not all(tb_prompts.values()):
        raise ValueError("B requires both updated prompts")
    if len(attributions) != len(failures) or {p["traj_id"] for p in attributions} != {t.traj_id for t in failures}:
        raise ValueError("Attributions must cover each failed trajectory exactly once")
    selected, sel_detail = select_agents(attributions, args.threshold)
    print(f"[fasa] selector: {json.dumps(sel_detail, ensure_ascii=False)}")

    # --- 选择性梯度：仅用"归因到该 agent"的失败样本 ---
    tbp = TextualBackprop(client)
    fasa_updates = {}
    for agent in selected:
        blamed = [by_id[p["traj_id"]] for p in attributions
                  if p.get("agent") == agent and p["traj_id"] in by_id]
        grads = tbp.compute_gradients(blamed, [agent], samples_per_agent=3)
        current = {a: PROMPTS_QA_CHAIN[a]["v0"] for a in grads}
        fasa_updates.update(tbp.apply_gradients(current, grads))
    if set(fasa_updates) != set(selected):
        raise ValueError("Missing a selected prompt update")
    fasa_version = {}
    for agent, new_prompt in fasa_updates.items():
        PROMPTS_QA_CHAIN[agent]["v_fasa1"] = new_prompt
        fasa_version[agent] = "v_fasa1"
    print(f"[fasa] updated agents: {list(fasa_updates)}")

    # --- B 臂：复用 textual BP 全量更新产物 ---
    tb_version = {}
    for agent, prompt in tb_prompts.items():
        PROMPTS_QA_CHAIN[agent]["v_bp1"] = prompt
        tb_version[agent] = "v_bp1"

    # --- 三臂同验证集 ---
    val_tasks = load_hotpot_tasks(n=args.val_n, seed=args.val_seed,
                                  exclude_ids={t.task_id for t in trajs})
    judge = lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'")  # noqa: E731

    def run_val(solver_v: str, verifier_v: str):
        mas = QAChainMAS(client, judge=judge, solver_version=solver_v,
                         verifier_version=verifier_v)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            return list(ex.map(mas.run, val_tasks))

    arms = {
        "A_no_adapt": ("v0", "v0"),
        "B_full_update": (tb_version["solver"], tb_version["verifier"]),
        "C_fasa_selective": (fasa_version.get("solver", "v0"),
                             fasa_version.get("verifier", "v0")),
    }
    results, outcomes = {}, {}
    for name, (sv, vv) in arms.items():
        out = run_val(sv, vv)
        results[name] = {"success": success_rate(out), "usage": usage_summary(out),
                         "config": {"solver": sv, "verifier": vv}}
        outcomes[name] = [bool(t.success) for t in out]
        print(f"[fasa] {name}: {results[name]['success']['rate']} "
              f"({results[name]['usage']['avg_calls_per_task']} calls/task)", flush=True)

    # --- 配对翻转（选择性 vs 不更新）---
    flips = {"A→C improved": 0, "A→C regressed": 0}
    for a, c in zip(outcomes["A_no_adapt"], outcomes["C_fasa_selective"]):
        flips["A→C improved"] += (not a) and c
        flips["A→C regressed"] += a and (not c)

    summary = {"selector": sel_detail, "fasa_updated": list(fasa_updates),
               "task_ids": [t.task_id for t in val_tasks], "outcomes": outcomes,
               "arms": results, "paired_flips_A_vs_C": flips,
               "val": {"n": args.val_n, "seed": args.val_seed}}
    (PROJ / "results" / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (PROJ / "results" / f"{args.prefix}_prompts.json").write_text(
        json.dumps({"selected": selected, "updated": fasa_updates}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"[fasa] paired flips A→C: {flips}")
    print(f"[fasa] done -> results/{args.prefix}_summary.json")


if __name__ == "__main__":
    main()
