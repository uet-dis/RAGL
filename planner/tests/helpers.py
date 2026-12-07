"""Shared builders for planner tests. Synthetic ranges follow main.tex sec:sim setup."""
from __future__ import annotations

import random

from planner.model import Candidate, Problem

INF = float("inf")


def cand(node, p, b, w, mu=1.0, v=1.0, s_lo=0.0, s_hi=INF, cls="H") -> Candidate:
    return Candidate(node, cls, "m", "fp32", mu, v, p, b, w, s_lo, s_hi)


def timeline_problem(**kw) -> Problem:
    """Two identical units that both must be recalled; isolated stops collide on staging."""
    a = cand("a", 5, 15, 5, **kw)
    b = cand("b", 5, 15, 5)
    return Problem((a, b), demand=2.0, deadline=40.0, horizon=80.0)


def random_problem(rng: random.Random, n: int, deadline=60.0, horizon=120.0, frac=None,
                   s_hi_prob=0.0) -> Problem:
    def jit(x):
        return x * rng.uniform(0.8, 1.2)
    cs = []
    for i in range(n):
        b = jit(rng.choice((16, 18, 20, 24)))
        if rng.random() < 0.45:
            b *= 0.2  # cached checkpoint
        s_hi = rng.uniform(15, 45) if rng.random() < s_hi_prob else INF
        cs.append(cand(f"u{i}", jit(rng.choice((5, 6, 8, 10))), b, jit(rng.choice((4, 5, 7, 9))),
                       mu=jit(rng.choice((1, 1.5, 2.4, 3.6))), v=jit(rng.choice((0.8, 1.4, 2.1, 3.0))),
                       s_lo=rng.uniform(0, 12), s_hi=s_hi))
    f = frac if frac is not None else rng.uniform(0.3, 0.4)
    return Problem(tuple(cs), demand=f * sum(c.mu for c in cs), deadline=deadline, horizon=horizon)
