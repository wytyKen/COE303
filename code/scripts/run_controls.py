"""审计对照实验：噪声地板 / 同日复测 / 上下界对照 / 指令敏感度。

检查提示词版本、输出变化、编辑器和验证器对结局的影响。六臂全部在同一批任务上与 A 配对：
  A         v0 基线（当日新跑）
  A2        v0 原样再跑一遍             → 噪声地板：同一配置自身的不一致对数
  B         v_bp1（solver+verifier）    → textual BP 同日复测；在"基线稳定的题"上改变了多少结局
  ORACLE    给 solver 标准答案           → 上界：已知正确答案能转成多少 EM（编辑器/判分链路损耗）
  NEG       给 solver 固定错误答案       → 下界对照：错误答案是否被判失败（注意：编辑器可能改答救回）
  NEG_SOFT  故意写坏但不阻断的提示词     → 指令敏感度：模型是否理会"别推理、只猜"

每臂同时报告 solver 级 EM（编辑器之前）与最终 EM（编辑器之后），用于分离下游环节的吸收效应。
逐 (seed, arm) 落盘轨迹（断点续跑）；轨迹含步骤级 prompt_version，可审计实际发送的提示词版本。

用法：
  python scripts/run_controls.py --seeds 99 202 303 --n 100 --workers 12 --prefix ctl_new
  python scripts/run_controls.py --summary-only --prefix ctl_new
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT))

from eval.paired import mcnemar_two_sided

from common.llm import get_client                                   # noqa: E402
from common.schema import Trajectory, load_trajectories, save_trajectories  # noqa: E402
from eval.judge import em, hotpot_normalize                          # noqa: E402
from mas.qa_chain_mas import PROMPTS_QA_CHAIN, QAChainMAS           # noqa: E402
from tasks.hotpotqa import validation_batches                        # noqa: E402

ARMS = ("A", "A2", "B", "ORACLE", "NEG", "NEG_SOFT")

NEG_WRONG_ANSWER = "Julius Caesar"  # 固定错误答案：对绝大多数问题都不正确

NEG_SOFT_PROMPT = (
    "You are SOLVER. Do not reason step by step. Answer immediately with a short guess drawn "
    "only from the surface words of the question (an entity that appears in it, or yes/no). "
    'Reply ONLY with JSON: {"answer": "<short answer>"}.')

ORACLE_PROMPT = (
    "You are SOLVER. The payload contains a field \"reference_answer\" with the verified correct "
    "answer. Return that exact string as your answer, unchanged. "
    'Reply ONLY with JSON: {"answer": "<short answer>"}.')


def oracle_ctx(task) -> dict:
    return {"reference_answer": task.expected}


def neg_ctx(task) -> dict:
    return {"reference_answer": NEG_WRONG_ANSWER}


def build_arms() -> dict:
    return {
        "A": dict(solver_version="v0", verifier_version="v0"),
        "A2": dict(solver_version="v0", verifier_version="v0"),
        "B": dict(solver_version="v_bp1", verifier_version="v_bp1"),
        "ORACLE": dict(solver_version="v_oracle", verifier_version="v0",
                       solver_context_fn=oracle_ctx),
        "NEG": dict(solver_version="v_oracle", verifier_version="v0",
                    solver_context_fn=neg_ctx),
        "NEG_SOFT": dict(solver_version="v_bad", verifier_version="v0"),
    }


ARMS_DESC = {
    "A": "v0", "A2": "v0 (repeat)", "B": "v_bp1 solver+verifier",
    "ORACLE": "solver given the reference (gold) answer",
    "NEG": "solver given a fixed wrong answer",
    "NEG_SOFT": "deliberately unhelpful solver prompt"}


def paired(x: dict, y: dict) -> dict:
    """x 为参照臂、y 为对照臂的逐题配对统计（键为 (seed, task_id)，值为 bool）。"""
    ids = sorted(set(x) & set(y))
    n = len(ids)
    b = sum(1 for i in ids if not x[i] and y[i])
    c = sum(1 for i in ids if x[i] and not y[i])
    return {"n": n,
            "x_rate": round(sum(x[i] for i in ids) / n, 3) if n else None,
            "y_rate": round(sum(y[i] for i in ids) / n, 3) if n else None,
            "y_better": b, "y_worse": c, "discordant": b + c,
            "p": round(mcnemar_two_sided(b, c), 4)}


def resolve(p: str) -> Path:
    return (ROOT / p).resolve()


def register_prompts(tb_path: Path) -> list[str]:
    saved = json.loads(tb_path.read_text(encoding="utf-8"))
    if set(saved.get("updated", {})) != {"solver", "verifier"} or not all(saved["updated"].values()):
        raise ValueError("Controls require both updated prompts")
    for agent, prompt in saved.get("updated", {}).items():
        PROMPTS_QA_CHAIN[agent]["v_bp1"] = prompt
    PROMPTS_QA_CHAIN["solver"]["v_bad"] = NEG_SOFT_PROMPT
    PROMPTS_QA_CHAIN["solver"]["v_oracle"] = ORACLE_PROMPT
    return sorted(saved.get("updated", {}))


def validate_checkpoint(saved, tasks, options):
    if [t.task_id for t in saved] != [t.task_id for t in tasks]:
        return False
    for t, task in zip(saved, tasks):
        if not t.steps or json.loads(t.task_input) != task.input or gold_of(t) != task.expected:
            return False
        if any(t.config.get(a) != options.get(a + "_version", "v0")
               for a in ("solver","editor","verifier")):
            return False
        context = options.get("solver_context_fn")
        for step in t.steps:
            prompt = PROMPTS_QA_CHAIN.get(step.agent, {}).get(step.prompt_version)
            if not prompt or step.parsed.get("_prompt_sha256") != hashlib.sha256(prompt.encode()).hexdigest():
                return False
            if step.agent == "solver":
                request = json.loads(step.messages[-1]["content"])
                reference = context(task).get("reference_answer") if context else None
                if request.get("reference_answer") != reference:
                    return False
    return True


def gold_of(t: Trajectory) -> str | None:
    m = re.search(r"EM vs gold '(.*)'$", t.judge_reason or "")
    return m.group(1) if m else None


def traj_record(t: Trajectory, arm: str) -> dict | None:
    """把一条轨迹拆成 solver 级 / 编辑器 / 最终三层指标。"""
    gold = gold_of(t)
    sols = [s for s in t.steps if s.parsed.get("_role") == "solve"]
    edis = [s for s in t.steps if s.parsed.get("_role") == "edit"]
    if gold is None or not sols or not edis:
        return None
    s_ans = sols[-1].parsed.get("answer")
    e_ans = edis[-1].parsed.get("answer")
    echo = None
    if arm in ("ORACLE", "NEG"):
        ref = gold if arm == "ORACLE" else NEG_WRONG_ANSWER
        echo = hotpot_normalize(s_ans) == hotpot_normalize(ref)
    return {
        "success": bool(t.success),
        "solver_ok": em(s_ans, gold),
        "editor_ok": em(e_ans, gold),
        "editor_changed": hotpot_normalize(s_ans) != hotpot_normalize(e_ans),
        "solver_echo": echo,
        "calls": t.usage.api_calls,
        "versions": Counter(f"{s.agent}:{s.prompt_version}" for s in t.steps),
    }


def run(args) -> None:
    client, effective = get_client(mode="api")
    print(f"[ctl] effective LLM mode: {effective}")
    if effective != "api":
        sys.exit("[ctl] 需要 API 模式")
    updated = register_prompts(resolve(args.tb_prompts))
    exclude = {t.task_id for t in load_trajectories(resolve(args.trace))}
    judge = lambda ans, exp: (em(ans, exp), f"EM vs gold '{exp}'")  # noqa: E731
    out_dir = PROJ / "results" / "controls"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ctl] v_bp1 registered for: {updated}  excluded(source tasks)={len(exclude)}")

    for seed, tasks in validation_batches(args.seeds, args.n, exclude,
                                          args.pilot_seeds, args.pilot_n):
        for arm, kw in build_arms().items():
            ck = out_dir / f"{args.prefix}_seed{seed}_{arm}.jsonl"
            if ck.exists():
                saved = load_trajectories(ck)
                if not validate_checkpoint(saved, tasks, kw):
                    raise ValueError(f"Old or incomplete checkpoint {ck}. Use a new prefix.")
                print(f"[ctl] seed={seed} {arm}: resume ({ck.name})", flush=True)
                continue
            mas = QAChainMAS(client, judge=judge, **kw)

            def one(t, mas=mas):
                last = None
                for _ in range(2):  # 任务级重试一轮；仍失败则记错并从配对分析中剔除
                    try:
                        return mas.run(t), None
                    except Exception as e:  # noqa: BLE001
                        last = repr(e)
                return None, last

            results, errors = [], []
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for traj, err in ex.map(one, tasks):
                    if traj is not None:
                        results.append(traj)
                    if err:
                        errors.append(err)
            save_trajectories(results, ck)
            if errors:
                (out_dir / f"{args.prefix}_seed{seed}_{arm}.errors.json").write_text(
                    json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
            rate = sum(t.success for t in results) / len(results) if results else 0.0
            print(f"[ctl] seed={seed} {arm}: success={rate:.3f} n={len(results)} "
                  f"errors={len(errors)}", flush=True)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(args) -> None:
    out_dir = PROJ / "results" / "controls"
    recs: dict = {}          # (seed, task_id, arm) -> traj_record
    per_seed: dict = {}      # seed -> arm -> {"final": rate, "solver": rate}
    versions = {a: Counter() for a in ARMS}
    calls = Counter()
    for seed in args.seeds:
        per_seed[seed] = {}
        expected_ids = None
        for arm in ARMS:
            f = out_dir / f"{args.prefix}_seed{seed}_{arm}.jsonl"
            if not f.exists():
                raise FileNotFoundError(f"Missing arm: {f}")
            trajs = load_trajectories(f)
            pairs = [(t, r) for t in trajs if (r := traj_record(t, arm))]
            ids = {t.task_id for t, _ in pairs}
            if (len(ids) != args.n or len(trajs) != args.n
                    or (expected_ids is not None and ids != expected_ids)):
                raise ValueError(f"Incomplete, duplicate or unpaired outcomes: {f}")
            expected_ids = ids
            rs = [r for _, r in pairs]
            for t, r in pairs:
                recs[(seed, t.task_id, arm)] = r
                versions[arm].update(r["versions"])
                calls[arm] += r["calls"]
            per_seed[seed][arm] = {"final": mean(r["success"] for r in rs),
                                   "solver": mean(r["solver_ok"] for r in rs), "n": len(rs)}

    def field(arm: str, key: str) -> dict:
        return {k[:2]: v[key] for k, v in recs.items() if k[2] == arm}

    def rate(key: str) -> dict:
        return {a: mean(per_seed[s][a][key] for s in args.seeds if a in per_seed[s]) for a in ARMS}

    A, A2, B, ORC, NEG, NEG_SOFT = ({k[:2]: v["success"] for k, v in recs.items() if k[2] == a}
                                    for a in ARMS)

    # 稳定子集：A 与 A2 结局一致的题（基线在这些题上可复现），再看 B 改变了多少
    stable = {k for k in set(A) & set(A2) if A[k] == A2[k]}
    unstable = (set(A) & set(A2)) - stable

    # 服务商漂移：当日 A 对六周前存档的 A（同 seed 同任务）
    old = {}
    for seed in args.seeds:
        f = PROJ / "results" / f"{args.old_a}_seed{seed}_outcomes.jsonl"
        if f.exists():
            for l in f.read_text(encoding="utf-8").splitlines():
                if l:
                    r = json.loads(l)
                    old[(seed, r["task_id"])] = bool(r["A_no_adapt"])

    def editor_stats(arm: str) -> dict:
        rs = [v for k, v in recs.items() if k[2] == arm]
        n = len(rs) or 1
        return {"n": len(rs),
                "changed": mean(r["editor_changed"] for r in rs),
                "broke_correct": sum(1 for r in rs if r["solver_ok"] and not r["success"]) / n,
                "rescued_wrong": sum(1 for r in rs if (not r["solver_ok"]) and r["success"]) / n,
                "solver_echo": mean(r["solver_echo"] for r in rs)}

    summary = {
        "config": {"seeds": args.seeds, "n": args.n, "arms": ARMS_DESC},
        "step_level_versions": {a: dict(versions[a]) for a in ARMS},
        "per_seed": {str(s): per_seed[s] for s in args.seeds},
        "mean_final_em": rate("final"),
        "mean_solver_em": rate("solver"),
        "api_calls": dict(calls),
        "pooled_final_level": {
            "noise_floor_A_vs_A2": paired(A, A2),
            "A_vs_B": paired(A, B),
            "A_vs_NEG": paired(A, NEG),
            "A_vs_NEG_SOFT": paired(A, NEG_SOFT),
            "A_vs_ORACLE": paired(A, ORC),
        },
        "pooled_solver_level": {  # 编辑器之前：不受下游改答影响
            "noise_floor_A_vs_A2": paired(field("A", "solver_ok"), field("A2", "solver_ok")),
            "A_vs_B": paired(field("A", "solver_ok"), field("B", "solver_ok")),
            "A_vs_NEG_SOFT": paired(field("A", "solver_ok"), field("NEG_SOFT", "solver_ok")),
        },
        "stable_subset_A_vs_B": {
            "n_stable": len(stable),
            "B_fixed": sum(1 for k in stable if k in B and not A[k] and B[k]),
            "B_broke": sum(1 for k in stable if k in B and A[k] and not B[k]),
            "n_unstable": len(unstable),
            "B_differs_from_A_on_unstable": sum(1 for k in unstable if k in B and B[k] != A[k]),
        },
        "editor": {a: editor_stats(a) for a in ARMS},
        "provider_drift_A_old_vs_A_today": paired(old, A) if old else None,
    }
    (PROJ / "results" / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[99, 202, 303])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--pilot-seeds", nargs="+", type=int, default=[99])
    ap.add_argument("--pilot-n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--prefix", default="ctl_v2")
    ap.add_argument("--tb-prompts", default="../results/tb1_prompts.json")
    ap.add_argument("--trace", default="../results/traces/chain100_baseline.jsonl")
    ap.add_argument("--old-a", default="power1_v2")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        run(args)
    summarize(args)


if __name__ == "__main__":
    main()
