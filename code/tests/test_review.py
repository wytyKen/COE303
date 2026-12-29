"""Regression tests for the follow-up protocol. Never contact the model provider."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.recorded import Journal, ScopedClient, digest
from common.schema import Trajectory, Usage
from common.llm import LLMResponse
from eval.metrics import score_attributions
from mas.stream import choose, load_stream, run_stream
from scripts.review import REVIEW, historical, masked
from scripts.run_controls import register_prompts, validate_checkpoint
from mas.qa_chain_mas import QAChainMAS
from tasks.toy import Task


class TestJournal(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.log = Path(d.name)/"trial.jsonl"

    def test_replay_never_sends_unrecorded_calls(self):
        with patch("requests.post", side_effect=AssertionError("network forbidden")):
            with self.assertRaises(ValueError):
                Journal(self.log).ask("test", [], 0)

    def test_retry_scope_and_no_key_persistence(self):
        account = SimpleNamespace(model="deepseek-flash", api_key="SECRET_TEST",
                                  base_url="https://api.deepseek.com")
        response = SimpleNamespace(status_code=200, json=lambda:dict(
            model="simulator", choices=[dict(message=dict(content="only output",
                reasoning_content="PRIVATE"), finish_reason="stop")],
            usage=dict(prompt_tokens=1,completion_tokens=1)))
        with patch("common.recorded.get_client",return_value=(account,"api")), \
                patch("time.sleep"), patch("requests.post",side_effect=[requests.Timeout(),response]) as post:
            journal = Journal(self.log,live=True,limit=2,token_limit=5)
            client = ScopedClient(journal,"same")
            self.assertEqual(client.chat([]).content,"only output")
            self.assertEqual(client.chat([]).content,"only output")
            self.assertEqual(post.call_count,2)
            self.assertEqual(journal.stats()["api_calls"],1)
            with self.assertRaises(RuntimeError):
                journal.ask("different",[],0.)
        log = self.log.read_text(encoding="utf8")
        self.assertNotIn("SECRET_TEST",log)
        self.assertNotIn("PRIVATE",log)
        saved = Journal(self.log)
        self.assertEqual(ScopedClient(saved,"same").chat([]).usage.prompt_tokens,1)
        with self.assertRaises(ValueError):
            ScopedClient(saved,"other").chat([])
        with self.assertRaises(ValueError):
            ScopedClient(saved,"same").chat([dict(content="different prompt")])
        with self.assertRaises(ValueError):
            ScopedClient(Journal(self.log,thinking=True),"same").chat([])

    def test_refuse_ambiguous_recordings(self):
        self.log.write_text('{"key":"x"}\n{"key":"x"}\n',encoding="utf8")
        with self.assertRaises(ValueError):
            Journal(self.log)


class FakeJournal:
    """Make all query runs fail to expose which batch supplied each note."""
    def __init__(self):
        self.events = []
        self.rows = {}
        self.used = set()

    def ask(self,scope,messages,temperature):
        p = messages[0]["content"]
        data = json.loads(messages[1]["content"])
        self.events.append((scope,p,data))
        if scope.startswith("vote/"):
            ans = dict(agent="verifier",step_id=3)
        elif scope.startswith("notes/"):
            ans = dict(notes=[dict(pattern="case",lesson="from "+scope)])
        elif "DECOMPOSER" in p:
            ans = dict(subquestions=["part"])
        elif "VERIFIER" in p:
            ans = dict(verdict="OK")
        else:
            ans = dict(answer="wrong")
        return digest(messages), LLMResponse(json.dumps(ans), Usage(api_calls=1))

    def stats(self):
        return {}


class TestProtocol(unittest.TestCase):
    def test_reject_stale_checkpoint(self):
        task = Task("test",{"question":"demo"},"expected")
        tr = QAChainMAS(ScopedClient(FakeJournal(),"test")).run(task)
        self.assertTrue(validate_checkpoint([tr],[task],{}))
        self.assertFalse(validate_checkpoint([tr],[task],{"editor_version":"v_lossy"}))
        tr.steps[1].parsed["_prompt_sha256"]="stale"
        self.assertFalse(validate_checkpoint([tr],[task],{}))

    def test_repeated_parse_keeps_original(self):
        original = Trajectory(task_id="id").to_dict()
        a = Trajectory.from_dict(original)
        b = Trajectory.from_dict(original)
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertIn("steps",original)

    def test_labels_not_exposed(self):
        example = next(iter(historical("ORACLE").values()))
        cleaned = masked(example)
        self.assertEqual(cleaned.judge_reason,"")
        self.assertTrue(all(s.prompt_version=="masked" for s in cleaned.steps))
        self.assertNotIn("reference_answer",str(cleaned.to_dict()))
        self.assertIn("reference_answer",example.steps[1].messages[1]["content"])
        self.assertEqual(cleaned.steps[1].parsed["answer"],example.steps[1].parsed["answer"])

    def test_equal_budget_policy(self):
        self.assertEqual(choose([]),"S")
        self.assertEqual(choose([{"agent":"editor"},{"agent":"verifier"}]),"V")
        self.assertEqual(choose([{"agent":"solver"},{"agent":"verifier"}]),"S")

    def test_bad_step_is_not_a_hit(self):
        t = Trajectory(task_meta={"fault_injection":{"agent":"solver","step_id":1}})
        preds = [dict(traj_id=t.traj_id,agent="solver",step_id=x) for x in (True,None,"bad","1")]
        self.assertEqual(score_attributions(preds,[t],1)["step_acc"],.25)

    def test_split_and_stream_no_future_information(self):
        spec=json.loads((REVIEW/"split.json").read_text(encoding="utf8"))
        batches=load_stream(REVIEW/"split.json")
        self.assertEqual([len(b) for b in batches],[16]*6)
        self.assertTrue(set(spec["excluded_ids"]).isdisjoint(spec["ids"]))
        self.assertEqual(len(set(spec["ids"])),96)
        tasks = [[Task(str(i), {"question":"case "+str(i)}, "unique-gold-"+str(i))] for i in range(3)]
        register_prompts(ROOT.parent/"results/tb1_prompts.json")
        journal = FakeJournal()
        res = run_stream(journal,tasks,1)
        self.assertEqual([x["selected"] for x in res["batches"]], ["A","V","V"])
        self.assertEqual([x["notes_before"] for x in res["batches"]], [0,1,2])
        self.assertEqual(res["scores"]["S"]["n"],2)
        self.assertEqual(res["batches"][2]["memory_source"],[])
        for scope, prompt, data in journal.events:
            if scope.startswith("notes/"):
                self.assertEqual(data[0]["correct"], "unique-gold-"+scope.split("/")[1])
            else:
                self.assertNotIn("unique-gold",json.dumps(data))
            if "lessons" in data:
                for l in data["lessons"]:
                    self.assertLess(int(l["lesson"].split("/")[-1]),int(scope.split("/")[-1]))
        with self.assertRaises(ValueError):
            run_stream(journal,[tasks[0],tasks[0]],1)


if __name__=="__main__":
    unittest.main()
