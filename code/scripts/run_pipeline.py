"""端到端管线（Phase 0 冒烟 → Phase 1 归因 → 选择性适配机制演示）：

  Stage 1  基线运行（verifier v0 弱验证）→ 失败轨迹落盘
  Stage 2  失败归因（single_agent / llm_log 双方法）→ 归因准确率
  Stage 3  选择性适配演示：依据归因结论只升级被牵连环节（verifier v0→v1），
           重跑并对比成功率 —— 即 FASA 主线 "归因→选择性适配" 的最小组件链

用法：
  python scripts/run_pipeline.py                     # mock 模式，零成本冒烟
  python scripts/run_pipeline.py --mode api --n 50   # API 模式（需 .env 配 key）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # code/
PROJ = ROOT.parent                              # COE303/
sys.path.insert(0, str(ROOT))

from common.llm import get_client                                    # noqa: E402
from common.schema import load_trajectories, save_trajectories        # noqa: E402
from eval.judge import em                                            # noqa: E402
from eval.metrics import score_attributions, success_rate, usage_summary  # noqa: E402
from failure_attribution.attribute import run_attribution             # noqa: E402
from mas.qa_chain_mas import QAChainMAS                               # noqa: E402
from mas.qa_mas import QASolverVerifierMAS                            # noqa: E402
from mas.simple_mas import SolverVerifierMAS                          # noqa: E402
from tasks.hotpotqa import load_hotpot_tasks                          # noqa: E402
from tasks.toy import gen_toy_tasks                                   # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed       # noqa: E402


def run_batch(tasks, client, mas_cls, judge, workers: int = 8, **kw):
    """并发跑一批任务（每任务独立 Trajectory，requests 无共享状态，线程安全）。"""
    mas = mas_cls(client, judge=judge, **kw)
    results = [None] * len(tasks)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(mas.run, t): i for i, t in enumerate(tasks)}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(f"    [batch] {done}/{len(tasks)}", flush=True)
    return results


def derive_gold(trajs, tasks, judge):
    """步级 ground truth：第一个未通过判分的求解步即失败根因。

    两种域通用：算术域数值比对、QA 域 EM 比对；动态覆盖生成时的静态假设，
    使"solver 修复轮反而改错"等情况也有正确 gold。
    """
    expected = {t.task_id: t.expected for t in tasks}
    for tr in trajs:
        if tr.success:
            continue
        exp = expected.get(tr.task_id)
        for s in tr.steps:
            if (s.parsed.get("_role") in ("solve", "edit")   # 答案承载步
                    and s.parsed.get("answer") is not None
                    and not judge(s.parsed["answer"], exp)[0]):
                tr.task_meta["fault_injection"] = {"agent": s.agent, "step_id": s.step_id}
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["mock", "api"], default="mock")
    ap.add_argument("--domain", choices=["toy", "hotpot"], default="toy")
    ap.add_argument("--mas", choices=["simple", "chain"], default="simple",
                    help="chain = 4 智能体异构链（仅 hotpot），simple = solver-verifier")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--editor", default="v0",
                    help="chain MAS 编辑器版本（v_lossy=激进压缩，制造 editor 比例的失败）")
    ap.add_argument("--magnitude", choices=["small", "large", "extreme"], default="small")
    ap.add_argument("--prefix", default="smoke_v2")
    args = ap.parse_args()
    if args.mas == "chain" and args.domain != "hotpot":
        ap.error("--mas chain requires --domain hotpot")
    if args.editor != "v0" and args.mas != "chain":
        ap.error("--editor requires --mas chain")

    out_traces = PROJ / "results" / "traces"
    out_attrib = PROJ / "results" / "attributions"
    client, effective = get_client(mode=args.mode)
    print(f"[pipeline] mode={args.mode} (effective: {effective})  domain={args.domain}  n={args.n}")

    if args.domain == "hotpot":
        if effective == "mock":
            sys.exit("[pipeline] hotpot 域需要真实 LLM 判答，请配置 code/.env 后用 --mode api 运行")
        tasks = load_hotpot_tasks(n=args.n, seed=args.seed)
        if args.mas == "chain":
            mas_cls = QAChainMAS
        else:
            mas_cls = QASolverVerifierMAS
        judge = lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'")  # noqa: E731
    else:
        tasks = gen_toy_tasks(n=args.n, seed=args.seed, magnitude=args.magnitude)
        mas_cls = SolverVerifierMAS
        judge = lambda ans, exp: (ans is not None and ans == exp,  # noqa: E731
                                  f"expected {exp}, got {ans}")

    # --- Stage 1: 基线（弱验证 v0） ---
    extra = {"verifier_version": "v0"}
    if args.mas == "chain":
        extra["editor_version"] = args.editor
    base = run_batch(tasks, client, mas_cls, judge, workers=args.workers, **extra)
    derive_gold(base, tasks, judge)
    save_trajectories(base, out_traces / f"{args.prefix}_baseline.jsonl")
    sr_base = success_rate(base)
    print(f"[stage1] baseline success_rate={sr_base['rate']}  by_difficulty={sr_base['by_difficulty']}")

    failed = [t for t in base if not t.success]
    print(f"[stage1] failures={len(failed)} -> results/traces/{args.prefix}_baseline.jsonl")

    # --- Stage 2: 归因（三种方法；step_by_step 为多调用，论文 step 级最优法） ---
    out_attrib.mkdir(parents=True, exist_ok=True)
    all_scores = {}
    for method in ("single_agent", "llm_log", "step_by_step"):
        preds = run_attribution(failed, client, method=method, workers=args.workers)
        (out_attrib / f"{args.prefix}_{method}.jsonl").write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in preds), encoding="utf-8")
        scores = score_attributions(preds, base, tolerance=1)
        all_scores[method] = scores
        print(f"[stage2] attribution[{method}] {scores}", flush=True)

    # --- Stage 3: 选择性适配 —— 依据归因只升级 verifier（solver 缺陷保留） ---
    llm_log = all_scores["llm_log"]
    adapted_cfg = dict(extra)
    if (llm_log["n_scored"] or 0) > 0:
        # 适配策略（此处为演示性规则；Phase 4 将由 FASA selector 决策）：
        # 归因显示失败源于求解错误未被检出 → 只升级验证环节
        adapted_cfg["verifier_version"] = "v1"
    adapted = run_batch(tasks, client, mas_cls, judge, workers=args.workers, **adapted_cfg)
    save_trajectories(adapted, out_traces / f"{args.prefix}_adapted.jsonl")
    sr_adapted = success_rate(adapted)
    print(f"[stage3] adapted(config={adapted_cfg}) success_rate={sr_adapted['rate']} "
          f"by_difficulty={sr_adapted['by_difficulty']}")

    # --- 汇总 ---
    summary = {"baseline": {"success": sr_base, "usage": usage_summary(base)},
               "attribution": all_scores,
               "adapted": {"config": adapted_cfg, "success": sr_adapted,
                           "usage": usage_summary(adapted)}}
    out_summary = PROJ / "results" / f"{args.prefix}_summary.json"
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] summary -> {out_summary}")


if __name__ == "__main__":
    main()
