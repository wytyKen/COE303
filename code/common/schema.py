"""统一轨迹日志 schema —— 所有模块共享的唯一轨迹格式。

一条 Trajectory = 一次任务的完整执行记录（JSONL 中占一行）。
Step 是选择性适配的最小作用单元：prompt_version 标记该步所用提示词版本，
归因与适配都围绕 (agent, step_id, prompt_version) 展开。
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    api_calls: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.api_calls += other.api_calls


@dataclass
class Step:
    step_id: int
    agent: str                    # 如 solver / verifier
    prompt_version: str           # 如 v0 / v1_repair
    messages: list                # 发给 LLM 的消息（system 除外可截断）
    output: str                   # LLM 原始输出
    parsed: dict = field(default_factory=dict)  # 结构化解析（answer / verdict ...）
    latency_ms: int = 0
    usage: Usage = field(default_factory=Usage)


@dataclass
class Trajectory:
    traj_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    task_id: str = ""
    task_input: str = ""          # 任务的自然语言/JSON 输入
    task_meta: dict = field(default_factory=dict)  # 难度、gold 标注等
    success: Optional[bool] = None
    final_answer: Optional[str] = None
    judge_reason: str = ""
    steps: list = field(default_factory=list)      # list[Step]
    usage: Usage = field(default_factory=Usage)
    config: dict = field(default_factory=dict)     # 各 agent 的 prompt 版本等运行配置
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def add_step(self, step: Step) -> None:
        self.steps.append(step)
        self.usage.add(step.usage)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        d = d.copy()
        steps = [Step(**{**s, "usage": Usage(**s.get("usage", {}))}) for s in d.pop("steps", [])]
        d["usage"] = Usage(**d.pop("usage", {}))
        traj = cls(**{**d, "steps": steps})
        return traj


def save_trajectories(trajs: list[Trajectory], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for t in trajs:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")


def load_trajectories(path: str | Path) -> list[Trajectory]:
    trajs = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                trajs.append(Trajectory.from_dict(json.loads(line)))
    return trajs
