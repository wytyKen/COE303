"""HotpotQA 任务域：多跳问答，自然产生真实 LLM 失败（知识/推理错误）。

数据：distractor validation split（本地 parquet，经 hf-mirror 获取）。
gold answer 官方给出，判分用归一化 EM（eval/judge.py）。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tasks.toy import Task

DEFAULT_PARQUET = Path(__file__).resolve().parents[2] / "data" / "hotpot_validation.parquet"


def load_hotpot_tasks(n: int = 50, seed: int = 0, parquet: Path = DEFAULT_PARQUET,
                      exclude_ids: set[str] | None = None) -> list[Task]:
    """exclude_ids：从采样中剔除的任务 id（如梯度源/训练集），保证 val 与适配信号不相交。"""
    if n <= 0:
        raise ValueError("n must be positive")
    df = pd.read_parquet(parquet, columns=["id", "question", "answer", "type", "level"])
    exclude = exclude_ids or set()
    # 多采 20% 再过滤，保证剔除后仍有 n 条
    df = df.sample(n=min(len(df), int(n * 1.2) + len(exclude)), random_state=seed)
    df = df[~df["id"].astype(str).isin(exclude)].head(n).reset_index(drop=True)
    if len(df) != n or df["id"].nunique() != n:
        raise ValueError(f"Cannot sample {n} unique tasks after exclusions")
    return [
        Task(
            task_id=str(row["id"]),
            input={"question": str(row["question"])},
            expected=str(row["answer"]),
            meta={"domain": "hotpot", "type": str(row["type"]),
                  "level": str(row["level"]), "difficulty": str(row["level"])},
        )
        for _, row in df.iterrows()
    ]


def validation_batches(seeds, n, exclude_ids, pilot_seeds=(), pilot_n=0):
    """Exclude source, pilot, and previously sampled tasks across seeds."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct validation seeds")
    used = set(exclude_ids)
    if pilot_n:
        for seed in pilot_seeds:
            pilot = load_hotpot_tasks(pilot_n, seed, exclude_ids=used)
            used.update(t.task_id for t in pilot)
    for seed in seeds:
        batch = load_hotpot_tasks(n, seed, exclude_ids=used)
        used.update(t.task_id for t in batch)
        yield seed, batch
