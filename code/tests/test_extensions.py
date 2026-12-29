"""Offline tests for ErrorProbe, counterfactual recoverability, and deep-dive analysis."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baseline_errorprobe.probe import backward_trace, errorprobe_attribute
from common.llm import LLMResponse
from common.schema import Step, Trajectory
from scripts.review import REVIEW, historical, masked


class _StubClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        return LLMResponse(next(self.replies), finish_reason="stop")


class TestExtensions(unittest.TestCase):
    def test_backward_trace_order_and_no_gold_leak(self):
        example = next(iter(historical("ORACLE").values()))
        view = backward_trace(masked(example))
        ids = [s["step_id"] for s in view["backward_chain"]]
        self.assertEqual(ids, [3, 2, 1, 0])
        self.assertEqual(len(view["adjacent_handoffs"]), 3)
        self.assertNotIn("reference_answer", json.dumps(view))

    def test_errorprobe_valid_and_malformed_outputs(self):
        traj = Trajectory(
            task_id="t1",
            final_answer="19th century",
            success=False,
            steps=[
                Step(0, "decomposer", "v0", [{"role": "user", "content": '{"question":"Q"}'}],
                     '{"subquestions":["S1"]}', {"subquestions": ["S1"]}),
                Step(1, "solver", "v0", [{"role": "user", "content": '{"question":"Q"}'}],
                     '{"answer":"end of the 18th century"}', {"answer": "end of the 18th century"}),
                Step(2, "editor", "v0", [{"role": "user", "content": '{"question":"Q"}'}],
                     '{"answer":"19th century"}', {"answer": "19th century"}),
                Step(3, "verifier", "v0", [{"role": "user", "content": '{"question":"Q"}'}],
                     '{"verdict":"OK"}', {"verdict": "OK"}),
            ],
        )
        client = _StubClient([
            json.dumps({"mast_tags": [{"step_id": 2, "agent": "editor", "mode": "FC2", "note": "shifted"}],
                        "editor_changed_solver": True}),
            json.dumps({"agent": "Editor", "step_id": "2", "mast_mode": "FC2",
                        "confidence": 0.91, "reason": "editor changed century"}),
        ])
        out = errorprobe_attribute(traj, client)
        self.assertEqual(out["agent"], "editor")
        self.assertEqual(out["step_id"], 2)
        self.assertEqual(out["mast_mode"], "FC2")
        self.assertAlmostEqual(out["confidence"], 0.91)
        self.assertEqual(len(client.calls), 2)

        bad_client = _StubClient(["not json", "still not json"])
        bad = errorprobe_attribute(traj, bad_client)
        self.assertIsNone(bad["agent"])
        self.assertIsNone(bad["step_id"])

    def test_errorprobe_summary_integrity(self):
        ep = json.loads((REVIEW / "errorprobe_summary.json").read_text(encoding="utf8"))
        self.assertEqual(ep["scores"]["errorprobe"]["n"], 144)
        self.assertEqual(ep["usage"]["api_calls"], 288)
        self.assertEqual(ep["usage"]["unused"], 0)

    def test_recoverability_ceiling_and_regimes(self):
        rec = json.loads((REVIEW / "recoverability_summary.json").read_text(encoding="utf8"))
        self.assertEqual(rec["scores"]["matched_all"]["n"], 144)
        self.assertEqual(rec["scores"]["natural_stream"]["n"], 52)
        pol = rec["scores"]["policies_on_matched"]
        self.assertEqual(pol["answer_changed_routed"]["recovered"], pol["oracle_ceiling"]["recovered"])
        nat = rec["scores"]["policies_on_natural"]
        self.assertEqual(nat["answer_changed_routed"], rec["scores"]["natural_stream"]["either_hits"])

    def test_deep_dive_partition_and_cases(self):
        dd = json.loads((REVIEW / "deep_dive_summary.json").read_text(encoding="utf8"))
        sbt = dd["scores"]["stream_by_type"]
        self.assertEqual(sbt["bridge"]["n"] + sbt["comparison"]["n"], 80)
        self.assertEqual(len(dd["cases"]), 4)
        self.assertEqual(dd["usage"]["api_calls"], 0)


if __name__ == "__main__":
    unittest.main()
