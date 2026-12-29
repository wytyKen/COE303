"""沿用历史实验的 EM 口径。与官方删除标点的实现有差异。"""
from __future__ import annotations

from collections import Counter

import re
import string


def hotpot_normalize(s: str) -> str:
    """本项目的 normalize：小写、标点替换为空格、去冠词、压缩空白。"""
    s = str(s).lower()
    s = re.sub(rf"[{re.escape(string.punctuation)}]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(answer, expected) -> bool:
    if answer is None:
        return False
    return hotpot_normalize(answer) == hotpot_normalize(expected)


def em_score(answer, expected) -> float:
    return 1.0 if em(answer, expected) else 0.0


def answer_metrics(answer, gold):
    """HotpotQA answer EM and token F1. See hotpot_evaluate_v1.py (linked in REPORT)."""
    def canonical(s):
        s = str(s).lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(?:a|an|the)\b", " ", s).split()
    if answer is None:
        return False, 0.
    x, y = canonical(answer), canonical(gold)
    common = (Counter(x) & Counter(y)).total()
    categorical = {"yes", "no", "noanswer"}
    if x != y and ({" ".join(x), " ".join(y)} & categorical):
        common = 0
    return x == y, (2 * common / (len(x) + len(y)) if common else 0.)
