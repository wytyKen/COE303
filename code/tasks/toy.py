"""Toy 任务域：算术表达式求值。

刻意内置一个可注入的 solver 缺陷（buggy_eval：硬题丢乘法项），
用于在零 API 成本下产出"结构真实的失败轨迹"，供归因/适配链路冒烟。
gold 标注由生成器写入 task.meta（fault_injection），API 模式下换成真实任务集时删除。
"""
from __future__ import annotations

from typing import Any

import ast
import random
from dataclasses import dataclass, field


@dataclass
class Task:
    task_id: str
    input: dict
    expected: Any = None
    meta: dict = field(default_factory=dict)


def safe_eval(expr: str) -> int:
    """AST 白名单求值，仅支持 + - * 一元负号与整数。"""
    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            l, r = _ev(node.left), _ev(node.right)
            return l + r if isinstance(node.op, ast.Add) else \
                   l - r if isinstance(node.op, ast.Sub) else l * r
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_ev(node.operand)
        raise ValueError(f"unsupported node: {ast.dump(node)}")
    return _ev(ast.parse(expr, mode="eval"))


def buggy_eval(expr: str) -> int:
    """模拟 solver 缺陷：表达式含乘法时丢掉 '* rhs' 子项（能力缺口 → 必错硬题）。"""
    if " * " in expr:
        return safe_eval(expr.split(" * ")[0])
    return safe_eval(expr)


def gen_toy_tasks(n: int = 20, seed: int = 0, magnitude: str = "small") -> list[Task]:
    """magnitude=small：mock 冒烟用；large：多位数+乘法密集，真实 LLM 会自然出错（API 模式用）。"""
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        if magnitude == "extreme":
            # API 模式专用：深嵌套 + 多乘法 + 大数，且 JSON-only 输出禁止笔算列式，
            # 逼出真实 LLM 的心算失败（deepseek-flash 在 large 档仍 100% 正确）
            k = rng.randint(4, 6)
            vals = [rng.randint(101, 9999) for _ in range(k)]
            ops = [rng.choice(["*", "+", "-", "*", "*"]) for _ in range(k - 1)]
            expr = str(vals[0])
            for op, v in zip(ops, vals[1:]):
                expr = f"({expr} {op} {v})" if rng.random() < 0.6 else f"{expr} {op} {v}"
            hard = True
        elif magnitude == "large":
            a, b, c = (rng.randint(101, 9999) for _ in range(3))
            op1 = rng.choice(["+", "-", "*", "*"])
            op2 = rng.choice(["+", "-", "*"])
        else:
            a, b, c = (rng.randint(2, 20) for _ in range(3))
            op1, op2 = rng.choice(["+", "-", "*"]), rng.choice(["+", "-"])
        expr = f"{a} {op1} {b} {op2} {c}" if magnitude != "extreme" else expr
        hard = " * " in expr if magnitude != "extreme" else True
        tasks.append(Task(
            task_id=f"toy-{i:03d}",
            input={"expression": expr},
            expected=safe_eval(expr),
            meta={"difficulty": "hard" if hard else "easy",
                  "magnitude": magnitude,
                  "fault_injection": {"agent": "solver", "step_id": 0} if hard else None},
        ))
    return tasks
