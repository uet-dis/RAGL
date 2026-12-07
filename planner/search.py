"""Backward beam search (main.tex alg:ragl l.435) and exact enumeration over ordered subsets.

Both minimize L = sum_{i in S} v_i (H - s_i) (eq:specialized) subject to sum mu_i >= demand
and every s_i >= s_lo, with stops from the backward recurrence. Ties break on cost, then
on the staging order's node names, so results are deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass

from .model import Problem
from .recurrence import EPS, isolated_latest_stop, prepend


@dataclass(frozen=True)
class State:
    suffix: tuple[str, ...]          # forward staging order of the chosen units
    tau: float                       # staging must end by: suffix start - handover (d_t at root)
    cap: float
    cost: float
    stops: tuple[tuple[str, float], ...]

    def key(self) -> tuple:
        return (round(self.cost, 9), self.suffix)


def _extend(problem: Problem, st: State, node: str) -> State | None:
    c = problem.by_node()[node]
    _, B, s = prepend(problem, c, st.tau)
    if s < c.s_lo - EPS:
        return None
    return State((node,) + st.suffix, B - problem.handover, st.cap + c.mu,
                 st.cost + c.v * (problem.horizon - s), st.stops + ((node, s),))


def _root(problem: Problem) -> State:
    return State((), problem.deadline, 0.0, 0.0, ())


def _better(a: State | None, b: State) -> bool:
    return a is None or b.key() < a.key()


def beam_search(problem: Problem, width: int = 32) -> State | None:
    """Algorithm 1. Partial states are ranked by cost + residual heuristic: the remaining
    capacity times the cheapest optimistic cost per capacity among unused units (isolated
    latest stop). Truncation to W states drops this guarantee — no approximation ratio is
    claimed (main.tex l.434)."""
    cands = problem.candidates
    unit = {c.node: c.v * (problem.horizon - isolated_latest_stop(problem, c)) / c.mu
            for c in cands if c.mu > 0}

    def score(st: State) -> tuple:
        used = set(st.suffix)
        rest = [unit[n] for n in unit if n not in used]
        h = max(0.0, problem.demand - st.cap) * (min(rest) if rest else 0.0)
        return (round(st.cost + h, 9),) + st.key()

    best: State | None = None
    frontier = [_root(problem)]
    for _ in range(len(cands)):
        nxt: list[State] = []  # a suffix has one parent, so no duplicates arise
        for st in frontier:
            used = set(st.suffix)
            for c in cands:
                if c.node in used or c.mu <= 0:
                    continue
                new = _extend(problem, st, c.node)
                if new is None:
                    continue
                if new.cap >= problem.demand - EPS:
                    if _better(best, new):
                        best = new
                else:
                    nxt.append(new)
        frontier = sorted(nxt, key=score)[:width]
        if not frontier:
            break
    return best


def exact_search(problem: Problem, max_units: int = 8) -> State | None:
    """Exhaustive reference: every ordered subset, built backward from the deadline.
    A complete state is never extended (more units only add cost and pull stops earlier),
    and branches are cut when cost + a lower bound on the rest exceeds the best. The bound is
    residual capacity x cheapest isolated cost per capacity among unused units; it is valid
    because a coupled stop never exceeds the isolated one (fractional-knapsack relaxation)."""
    if len(problem.candidates) > max_units:
        raise ValueError(f"exact search limited to {max_units} units, got {len(problem.candidates)}")
    cands = [c for c in problem.candidates if c.mu > 0]
    unit = {c.node: c.v * (problem.horizon - isolated_latest_stop(problem, c)) / c.mu for c in cands}
    best: State | None = None

    def bound(st: State) -> float:
        rest = [unit[n] for n in unit if n not in st.suffix]
        return st.cost + max(0.0, problem.demand - st.cap) * (min(rest) if rest else 0.0)

    def dfs(st: State) -> None:
        nonlocal best
        used = set(st.suffix)
        for c in cands:
            if c.node in used:
                continue
            new = _extend(problem, st, c.node)
            if new is None or (best is not None and bound(new) > best.cost + 1e-7):
                continue
            if new.cap >= problem.demand - EPS:
                if _better(best, new):
                    best = new
            else:
                dfs(new)

    dfs(_root(problem))
    return best
