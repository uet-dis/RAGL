"""Serial-staging recurrences (main.tex eq:forward l.328, eq:backward l.428, prop:latest l.504).

`order` is always the forward staging order pi: order[0] stages first.
"""
from __future__ import annotations

from dataclasses import dataclass

from .model import Candidate, Problem

EPS = 1e-9


@dataclass(frozen=True)
class Timeline:
    stop: dict[str, float]           # s_i
    stage_start: dict[str, float]    # start of b_i on the shared server
    stage_end: dict[str, float]      # f_i
    ready: dict[str, float]          # T_i^ready = f_i + w_i


def forward(problem: Problem, order: list[str], stops: dict[str, float],
            staging: str = "serial") -> Timeline:
    """Readiness for given stops and order (eq:forward), t0 = 0.

    staging="serial": one non-preemptive server, the paper's model.
    staging="parallel": no shared queue, f_i = a_i + b_i. Used only to evaluate a plan under
    the overlap T04 measured on the real testbed; planning itself always assumes serial.
    With problem.handover = h > 0, a queued unit starts h after its predecessor's f.
    """
    c = problem.by_node()
    start, end, ready = {}, {}, {}
    f_prev = float("-inf")
    for n in order:
        a = stops[n] + c[n].p
        s = max(a, f_prev + problem.handover) if staging == "serial" else a
        end[n] = s + c[n].b
        start[n] = s
        ready[n] = end[n] + c[n].w
        if staging == "serial":
            f_prev = end[n]
    return Timeline(dict(stops), start, end, ready)


def prepend(problem: Problem, cand: Candidate, tau: float) -> tuple[float, float, float]:
    """One backward step (eq:backward): put `cand` in front of a suffix that needs it to finish
    staging by tau (the suffix's earliest staging start minus the handover, or d_t for the
    last unit). Returns (F_i, B_i, s_i); caller rejects s_i < s_lo."""
    F = min(tau, problem.deadline - cand.w)
    B = F - cand.b
    s = min(problem.s_hi(cand), B - cand.p)
    return F, B, s


def backward(problem: Problem, order: list[str]) -> dict[str, float] | None:
    """Latest legal stops for a fixed forward order (Prop. 1), or None if some s_i < s_lo."""
    c = problem.by_node()
    tau = problem.deadline
    stops: dict[str, float] = {}
    for n in reversed(order):
        _, B, s = prepend(problem, c[n], tau)
        if s < c[n].s_lo - EPS:
            return None
        stops[n] = s
        tau = B - problem.handover
    return stops


def isolated_latest_stop(problem: Problem, cand: Candidate) -> float:
    """Latest stop if `cand` had the staging server to itself (what Startup assumes)."""
    return min(problem.s_hi(cand), problem.deadline - cand.w - cand.b - cand.p)
