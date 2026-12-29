"""MAS 基础设施：Agent 与 Orchestrator 基类，统一记录 Step / Usage。"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import Any

from common.schema import Step, Trajectory, Usage


class Agent:
    """一个 agent = 角色 + 提示词版本 + LLM 客户端。prompt_version 是适配的作用面。"""

    def __init__(self, name: str, system_prompt: str, client, prompt_version: str = "v0",
                 temperature: float = 0.0):
        self.name = name
        self.system_prompt = system_prompt
        self.client = client
        self.prompt_version = prompt_version
        self.temperature = temperature

    def __call__(self, step_id: int, user_content: str, traj: Trajectory,
                 parsed: dict | None = None, role: str = "") -> str:
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_content}]
        t0 = time.perf_counter()
        resp = self.client.chat(messages, temperature=self.temperature)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        traj.add_step(Step(
            step_id=step_id, agent=self.name, prompt_version=self.prompt_version,
            messages=[{"role": "system", "content": "<system prompt omitted>"}, messages[1]],
            output=resp.content, parsed=parsed or {}, latency_ms=latency_ms, usage=resp.usage,
        ))
        # step 的诊断标签挂在 parsed 里，供归因/审计读取
        traj.steps[-1].parsed = {**(parsed or {}), "_role": role,
                                 "_prompt_sha256": hashlib.sha256(self.system_prompt.encode()).hexdigest(),
                                 "_finish_reason": resp.finish_reason}
        return resp.content


class Orchestrator:
    """子类实现 run()；基类负责 Trajectory 生命周期与统一落盘格式。"""

    name = "base"

    def __init__(self, client):
        self.client = client

    def new_traj(self, task) -> Trajectory:
        return Trajectory(
            traj_id=uuid.uuid4().hex[:12], task_id=task.task_id,
            task_input=json.dumps(task.input, ensure_ascii=False),
            task_meta=dict(task.meta),
        )

    def run(self, task) -> Trajectory:
        raise NotImplementedError


def normalize_verdict(value, step: Step) -> dict:
    """接受提示词改写后常见的拒绝值。无法解析的输出保留 UNKNOWN，不冒充通过。"""
    data = value if isinstance(value, dict) else {}
    raw = data.get("verdict")
    label = " ".join(str(raw).upper().replace("_", " ").replace("-", " ").split())
    if label in {"WRONG", "NOT OK", "INCORRECT"}:
        verdict = "WRONG"
    elif label == "OK":
        verdict = "OK"
    else:
        verdict = "UNKNOWN"
    step.parsed.update(verdict=verdict, raw_verdict=raw)
    return {**data, "verdict": verdict}
