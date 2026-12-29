"""Paired comparisons and full-feedback replay on already recorded binary outcomes."""
from __future__ import annotations

import math
import numpy as np


def mcnemar_two_sided(b: int, c: int) -> float:
    """Two-sided exact binomial test conditional on discordant pairs."""
    n = b + c
    return min(1.0, (2 * sum(math.comb(n, j) for j in range(min(b, c) + 1))) / (2 ** n))


def compare(rows, x: str, y: str) -> dict:
    """Report y minus x. Bootstrap whole pairs via counts of (+1,-1,0)."""
    if not rows or any(type(r[a]) is not bool for r in rows for a in (x, y)):
        raise ValueError("Expected non-empty paired binary outcomes")
    n = len(rows)
    better = sum(not r[x] and r[y] for r in rows)
    worse = sum(r[x] and not r[y] for r in rows)
    rng = np.random.default_rng(303)
    sample = rng.multinomial(n, [better / n, worse / n, (n - better - worse) / n], size=50000)
    ci = np.quantile((sample[:, 0] - sample[:, 1]) * 100 / n, [.025, .975])
    return dict(n=n, reference=x, candidate=y, reference_hits=sum(r[x] for r in rows),
                candidate_hits=sum(r[y] for r in rows), improved=better, regressed=worse,
                delta_pp=round((better-worse)*100/n, 4), ci95_pp=ci.round(4).tolist(),
                p=mcnemar_two_sided(better, worse))


def first_seen(rows, excluded=()):
    seen = set(excluded)
    for row in rows:
        if row["task_id"] not in seen:
            seen.add(row["task_id"])
            yield row


def replay(rows, base: str, candidate: str, batch_size: int) -> dict:
    """Offline simulation. Start at base. After a batch, keep its winner for the next.

    Both outcomes are observed after each batch. This cannot simulate a deployment
    with only chosen-arm feedback. Ties retain the current state.
    """
    if batch_size < 1 or not rows or len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique tasks and positive batch size")
    active = base
    log = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        hits = sum(r[active] for r in batch)
        # Only now reveal the alternative arm. No same-batch selection.
        score = {arm: sum(r[arm] for r in batch) for arm in (base, candidate)}
        other = candidate if active == base else base
        following = other if score[other] > hits else active
        log.append(dict(offset=i, n=len(batch), active=active, hits=hits,
                        scores=score, next_active=following))
        active = following
    return dict(n=len(rows), batch_size=batch_size, batches=log,
                candidate_uses=sum(b["n"] for b in log if b["active"] == candidate),
                hits=sum(b["hits"] for b in log), base_hits=sum(r[base] for r in rows),
                fixed_hits=sum(r[candidate] for r in rows))
