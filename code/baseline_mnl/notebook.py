"""MNL 式失败笔记本（Mistake Notebook Learning, arXiv:2512.11485）机制级简化复现。

与论文差异声明：
  论文：batch 聚类失败 → 笔记条目，embedding 相似度检索，多 agent 场景
  本复现：LLM 批量聚类写结构化笔记；检索用词面 Jaccard（零成本确定性替身）；
        注入点为 solver 的 inference-time 上下文（payload.lessons）

三要素：
  build_notes(failures)     LLM 批量聚类 → 结构化笔记 [{"pattern", "lesson"}]
  retrieve(notes, q, k)     词面 Jaccard top-k
  make_context_fn(...)      组装 QAChainMAS.solver_context_fn
"""
from __future__ import annotations

import json
import re

from common.llm import extract_json

NOTE_BUILD_PROMPT = (
    "You are building a MISTAKE NOTEBOOK for a multi-hop QA agent. Given failure records "
    "(question, wrong answer, correct answer), cluster them into recurring mistake patterns. "
    "Produce 4-8 concise notes; each note covers one pattern and states an actionable lesson "
    "the agent can apply to FUTURE questions (no reference to specific question ids). "
    'Reply ONLY with JSON: {"notes": [{"pattern": "<when this happens>", '
    '"lesson": "<do this>"}]}.')

_STOP = set("a an the of in on at to for and or is are was were be been it its this that "
            "what which who whom whose when where why how did does do from with by as".split())


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in _STOP and len(t) > 2}


def build_notes(failures: list[dict], client, batch_size: int = 25) -> list[dict]:
    """failures: [{"question","wrong","expected"}]；LLM 分批聚类写笔记。"""
    notes: list[dict] = []
    for i in range(0, len(failures), batch_size):
        batch = failures[i:i + batch_size]
        resp = client.chat([{"role": "system", "content": NOTE_BUILD_PROMPT},
                            {"role": "user", "content": json.dumps(batch, ensure_ascii=False)}])
        parsed = extract_json(resp.content)
        if isinstance(parsed, dict) and isinstance(parsed.get("notes"), list):
            notes.extend(n for n in parsed["notes"] if isinstance(n, dict) and n.get("lesson"))
    return notes


def retrieve(notes: list[dict], question: str, k: int = 3) -> list[dict]:
    """词面 Jaccard 相似度 top-k（零成本确定性替身，论文用 embedding——差异已声明）。"""
    q = _tokens(question)
    if not q:
        return notes[:k]

    def score(note: dict) -> float:
        t = _tokens(note.get("pattern", "") + " " + note.get("lesson", ""))
        return len(q & t) / len(q | t) if q | t else 0.0

    return sorted(notes, key=score, reverse=True)[:k]


def make_context_fn(notes: list[dict], k: int | None = 3):
    """组装 solver_context_fn：k=None 注入全部（无检索），k=int 检索 top-k。"""
    def fn(task) -> dict:
        picked = notes if k is None else retrieve(notes, task.input["question"], k=k)
        return {"lessons": picked}
    return fn
