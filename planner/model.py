"""Planner inputs: one recall candidate per GPU node, one decision episode.

Symbols follow main.tex Table `tab:notation` (l.296) and the single-deadline specialization
`sec:specialization` (l.363): candidate i has ready capacity mu_i, training rate v_i, legal
stop window [s_lo, s_hi], and a three-stage conversion p_i (private prep) -> b_i (shared,
serial staging) -> w_i (private warm-up). Times are seconds from the executor's t0 = 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Candidate:
    node: str            # inventory hostname, e.g. serving-worker-gpu-3
    gpu_class: str       # H / M
    model: str           # serving model this replica would run
    precision: str
    mu: float            # mu_i: serving capacity at SLO for the workload (req/s, C5)
    v: float             # v_i: training rate (samples/s, C6)
    p: float             # p_i: private preparation (s, C3)
    b: float             # b_i: shared staging (s, C3)
    w: float             # w_i: private warm-up (s, C3)
    s_lo: float = 0.0    # earliest legal stop: max(t + notice, protected-until), eq:lease
    s_hi: float = float("inf")  # latest allowed stop (lease expiry); capped at horizon
    cache_state: str = "warm"


@dataclass(frozen=True)
class Problem:
    candidates: tuple[Candidate, ...]
    demand: float        # d-bar: additional capacity required by the deadline (req/s)
    deadline: float      # d_t
    horizon: float       # H
    # h: gap the executor's staging lock leaves between one unit's staging end and the next
    # unit's staging start (P0.6 revision). 0 = the paper's model (eq:forward).
    handover: float = 0.0
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    def by_node(self) -> dict[str, Candidate]:
        return {c.node: c for c in self.candidates}

    def s_hi(self, c: Candidate) -> float:
        return min(c.s_hi, self.horizon)
