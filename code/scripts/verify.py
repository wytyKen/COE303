"""One-command offline verification. Run from any directory. No API credentials needed."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0,str(CODE))
from scripts import audit_results, review, run_extensions


def check(condition, label):
    if not condition:
        raise ValueError("Verification failed: " + label)


def manifest():
    file = ROOT/"SHA256SUMS.txt"
    if not file.exists():
        return
    for line in file.read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ",1)
        member = (ROOT/name).resolve()
        check(member.is_relative_to(ROOT), "manifest paths")
        check(hashlib.sha256(member.read_bytes()).hexdigest()==expected, name)
    print("Verified packaged file hashes")


def offline_replay():
    args = SimpleNamespace(out=review.REVIEW,live=False,workers=2,probe=False)
    studies = {}
    for func in (review.repair, review.matched, review.stream, review.editor):
        with contextlib.redirect_stdout(io.StringIO()):
            result = func(args)
        saved = review.REVIEW/(func.__name__+"_summary.json")
        check(result == json.loads(saved.read_text(encoding="utf8")), saved.name)
        check(not result["usage"]["unused"], "no unused recordings")
        studies[func.__name__] = result
    for func in (run_extensions.errorprobe, run_extensions.recoverability, run_extensions.deep_dive):
        with contextlib.redirect_stdout(io.StringIO()):
            result = func(args)
        saved = review.REVIEW/(func.__name__+"_summary.json")
        check(result == json.loads(saved.read_text(encoding="utf8")), saved.name)
        check(not result["usage"]["unused"], "no unused recordings")
        studies[func.__name__] = result
    return studies


def report_checks(studies):
    """Check the report against the immutable first release of the four studies."""
    report = (ROOT/"REPORT.md").read_text("utf8")
    stream = studies["stream"]
    batches, tasks = stream["batches"], stream["tasks"]
    check(len(batches)==6 and len(tasks)==96,"stream sample sizes")
    # Check IDs from every available historical log, including any optional
    # probes in the working tree. Separately reconstruct the two early pilots.
    earlier = set()
    for pattern in ("traces/*.jsonl","*_outcomes.jsonl","controls/*.jsonl"):
        for path in review.RESULTS.glob(pattern):
            if path.name.startswith(("chain100_", "chain50_lossy_", "tb1_", "maas60_",
                                     "power1_", "mnlB_power_", "ctl_seed")):
                earlier.update(row["task_id"] for row in audit_results.records(path))
    pilot, mnl, _ = audit_results.pilots(audit_results.trace("chain100_baseline"))
    split = json.loads((review.REVIEW/"split.json").read_text(encoding="utf8"))
    check((earlier|pilot|mnl).issubset(set(split["excluded_ids"])), "historical exclusion coverage")
    check(not (earlier|pilot|mnl).intersection(t["task_id"] for t in tasks), "historical leakage")
    for idx,event in enumerate(batches):
        batch = tasks[16*idx:16*(idx+1)]
        check(all(r["batch"]==idx for r in batch), "batch boundary")
        for field in ("selected","growing"):
            failed = {r["task_id"] for r in batch
                      if not r["outcomes"][r[field] if field=="selected" else
                                          ("growing" if idx else "A")]["correct"]}
            supplied = ({x["task_id"] for x in event["votes"]} if field=="selected"
                        else set(event["memory_source"]))
            check(supplied == (failed if idx<5 else set()), "feedback ownership " + field)
        if idx:
            check(event["notes_before"]==batches[idx-1]["notes_after"], "memory continuity")
    votes = Counter(v["agent"] for b in batches for v in b["votes"])
    check(votes=={"solver":47,"verifier":1,None:2},"selection votes")
    check(sum(b["changed_solver_requests"] for b in batches[1:])==48,"memory exposure")
    check(sum(b["changed_final_answers"] for b in batches[1:])==14,"answer changes")
    table = {"A":"保持原配置","S":"固定求解器","V":"固定验证器","B":"两角色都改",
             "selected":"归因选一个","random":"随机选一个","frozen":"冻结初始笔记","growing":"逐批追加笔记"}
    for arm, name in table.items():
        r = stream["scores"][arm]
        check(r["hits"] == r["official_hits"], "official answer scoring")
        extra = r["retries"] if arm not in ("frozen","growing") else 1 if arm=="frozen" else 5
        row = (f'| {name} | {r["hits"]} | {r["official_f1"]*100:.1f}% | {extra} | '
               f'{r["total_calls"]:,} | {r["total_tokens"]:,} |')
        check(row in report, name)
    core_totals = {field:sum(studies[k]["usage"][field] for k in ("repair","matched","stream","editor"))
                   for field in ("api_calls","prompt_tokens","completion_tokens")}
    ext_totals = {field:sum(studies[k]["usage"][field] for k in ("errorprobe","recoverability","deep_dive"))
                  for field in ("api_calls","prompt_tokens","completion_tokens")}
    all_calls = core_totals["api_calls"] + ext_totals["api_calls"]
    check(all(f"{v:,}" in report for v in core_totals.values()), "reported core usage")
    check(all(f"{v:,}" in report for v in ext_totals.values()), "reported extension usage")
    check(f"{all_calls:,}" in report, "reported combined usage")
    check(studies["matched"]["scores"]["llm_log"]["correct"]==81 and "81/144" in report,
          "paired attribution")
    check(studies["errorprobe"]["scores"]["errorprobe"]["correct"]==81 and "69/72" in report,
          "errorprobe attribution")
    check(studies["recoverability"]["scores"]["policies_on_matched"]["answer_changed_routed"]["recovered"]==53
          and "53/144" in report, "recoverability routing")
    check(studies["deep_dive"]["scores"]["stream_by_type"]["bridge"]["n"]==62 and "22.6%" in report,
          "deep dive type split")
    check(studies["editor"]["scores"]["changed"]==16 and studies["editor"]["scores"]["lossy"]["hits"]==34,
          "editor control")
    check(studies["repair"]["scores"]["B"]["hybrid_total"]==145, "repair")
    print("Replayed core + extension studies:", {"core": core_totals, "extension": ext_totals, "total_calls": all_calls})


def main():
    manifest()
    # Explicitly block network access even when the developer's .env exists.
    with patch("requests.sessions.Session.request", side_effect=AssertionError("Offline only")):
        suite=unittest.defaultTestLoader.discover(str(CODE/"tests"))
        with contextlib.redirect_stdout(io.StringIO()):
            ok=unittest.TextTestRunner(verbosity=1).run(suite)
        check(ok.wasSuccessful(), "unit tests")
        expected=json.loads(audit_results.OUT.read_text(encoding="utf8"))
        check(expected==audit_results.build(),"historical evidence")
        print("Verified historical paired outcomes, task IDs, attribution, and six control arms")
        report_checks(offline_replay())
    print("All offline checks passed.")


if __name__=="__main__":
    main()
