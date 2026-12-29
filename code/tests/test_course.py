"""Offline tests. No live model requests or changes to saved experimental records."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.llm import LLMResponse
from common.schema import load_trajectories, save_trajectories
from eval.judge import em
from eval.paired import compare, first_seen, replay
from mas.qa_chain_mas import PROMPTS_QA_CHAIN, QAChainMAS
from scripts import audit_results, run_textual_bp, run_pipeline
from scripts.run_fasa import select_agents
from tasks.hotpotqa import validation_batches
from tasks.toy import Task


class RecordedClient:
    def __init__(self, replies):
        self.calls = []
        self.replies = iter(replies)

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        return LLMResponse(json.dumps(next(self.replies)), finish_reason="stop")


def replies(verdict="OK"):
    return [{"subquestions": ["Q"]}, {"answer": "wrong"}, {"answer": "wrong"},
            {"verdict": verdict}]


class TestRouting(unittest.TestCase):
    def test_prompt_versions_and_repair_without_suggestion(self):
        for label in ["WRONG", "NOT OK", "not_ok", "INCORRECT"]:
            with self.subTest(label=label):
                client = RecordedClient(replies(label) + [{"answer": "correct"}, {"answer": "correct"},
                                                          {"verdict": "WRONG"}])
                t = QAChainMAS(client, editor_version="v_lossy").run(Task("1", {"question": "Q"}, "correct"))
                self.assertTrue(t.success)
                self.assertEqual(len(t.steps), 7)
                for i in (2, 5):
                    self.assertEqual(t.steps[i].prompt_version, "v_lossy")
                    self.assertEqual(client.calls[i][0]["content"], PROMPTS_QA_CHAIN["editor"]["v_lossy"])
                self.assertEqual(t.steps[3].parsed["raw_verdict"], label)
                self.assertEqual(t.steps[3].parsed["verdict"], "WRONG")
                self.assertEqual(t.steps[4].prompt_version, "v1_repair")
                self.assertEqual(len(t.steps[4].parsed["_prompt_sha256"]), 64)

    def test_missing_verdict_not_ok(self):
        t = QAChainMAS(RecordedClient(replies(None))).run(Task("1", {"question": "Q"}, "correct"))
        self.assertEqual(t.steps[-1].parsed["verdict"], "UNKNOWN")
        self.assertFalse(t.success)

    def test_early_stop_and_bad_version(self):
        with self.assertRaises(ValueError):
            QAChainMAS(None, editor_version="typo")
        t = QAChainMAS(RecordedClient(replies("WRONG")), max_retries=0).run(
            Task("1", {"question": "Q"}, "correct"))
        self.assertEqual(len(t.steps), 4)

    def test_textual_before_is_baseline(self):
        client = RecordedClient(replies() + replies())
        old = QAChainMAS(RecordedClient(replies())).run(Task("train", {"question": "Q"}, "correct"))
        with TemporaryDirectory() as d, patch.object(run_textual_bp, "PROJ", Path(d)), \
                patch.object(run_textual_bp, "get_client", return_value=(client, "offline")), \
                patch.object(run_textual_bp, "load_hotpot_tasks",
                             return_value=[Task("validation", {"question": "Q2"}, "wrong")]) as loader, \
                patch.dict(PROMPTS_QA_CHAIN["solver"]), patch.dict(PROMPTS_QA_CHAIN["verifier"]):
            path = Path(d) / "results"
            save_trajectories([old], path / "source.jsonl")
            (path / "tb_prompts.json").write_text(json.dumps(
                {"updated": {"solver": "new-s", "verifier": "new-v"}}), encoding="utf-8")
            with patch.object(sys, "argv", ["tb", "--trace", str(path / "source.jsonl"), "--resume-prompts"]):
                run_textual_bp.main()
            self.assertEqual(loader.call_args.kwargs["exclude_ids"], {"train"})
            self.assertEqual(client.calls[1][0]["content"], PROMPTS_QA_CHAIN["solver"]["v0"])
            self.assertEqual(client.calls[5][0]["content"], "new-s")
            self.assertEqual(client.calls[7][0]["content"], "new-v")
            for name, v in (("before", "v0"), ("after", "v_bp1")):
                t, = load_trajectories(path / "traces" / f"tb_{name}.jsonl")
                self.assertEqual(t.config["solver"], v)
                self.assertEqual(t.steps[3].prompt_version, v)

    def test_mock_pipeline(self):
        with TemporaryDirectory() as d, patch.object(run_pipeline, "PROJ", Path(d)), \
                patch.object(sys, "argv", ["run", "--mode", "mock", "--prefix", "trial"]), \
                patch("requests.post", side_effect=AssertionError("network disabled")):
            run_pipeline.main()
            result = json.loads((Path(d)/"results/trial_summary.json").read_text(encoding="utf-8"))
            self.assertLess(result["baseline"]["success"]["rate"], 1)
            self.assertEqual(result["adapted"]["success"]["rate"], 1)

    def test_selector(self):
        seq = [{"agent": a} for a in [None, "none", "other", "solver", "verifier", "solver"]]
        agents, info = select_agents(seq, .6)
        self.assertEqual(info["non_null"], 3)
        self.assertEqual(agents, ["solver"])
        self.assertEqual(select_agents([], .3)[1]["non_null"], 0)


class TestEvidence(unittest.TestCase):
    def test_pair_orientation(self):
        data = [{"b": False, "c": True}]*6 + [{"b": True, "c": True}]
        stats = compare(data, "b", "c")
        self.assertEqual(stats["improved"], 6)
        self.assertEqual(stats["p"], .03125)
        self.assertEqual(compare(data, "c", "b")["regressed"], 6)
        self.assertEqual(compare(data, "b", "b")["p"], 1.)

    def test_prior_batch_only(self):
        rows = [dict(task_id=i, a=a, b=b) for i, (a, b) in enumerate(
            [(False, True), (True, True), (True, False), (True, False), (False, True)])]
        result = replay(rows, "a", "b", 1)
        self.assertEqual([b["active"] for b in result["batches"]], ["a", "b", "b", "a", "a"])
        self.assertEqual(result["hits"], 2)
        self.assertEqual(list(first_seen(rows + rows, {0})), rows[1:])
        with self.assertRaises(ValueError):
            replay(rows+rows, "a", "b", 2)

    def test_disjoint_batches(self):
        def loader(n, seed, exclude_ids):
            return [Task(str(i), {}) for i in range(12) if str(i) not in exclude_ids][:n]
        with patch("tasks.hotpotqa.load_hotpot_tasks", side_effect=loader):
            output = list(validation_batches([10, 20], 2, {"0"}, [10], 2))
            self.assertEqual([t.task_id for _, ts in output for t in ts], ["3", "4", "5", "6"])
            with self.assertRaises(ValueError):
                list(validation_batches([10, 10], 2, set()))

    def test_answer_scoring(self):
        self.assertFalse(em("A.B.", "AB"))
        self.assertEqual(audit_results.answer_metrics("A.B.", "AB"), (True, 1.))
        self.assertEqual(audit_results.answer_metrics("yes indeed", "yes"), (False, 0.))
        self.assertAlmostEqual(audit_results.answer_metrics("Bill Clinton", "William Clinton")[1], .5)


if __name__ == "__main__":
    unittest.main()
