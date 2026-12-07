"""Decision rules. Every policy receives the same Problem (profiles, demand, deadline, lease
bounds) and nothing else — no realized errors (decision contract, main.tex l.579). Each
docstring is that policy's contract. Ties break on node name.
"""
from __future__ import annotations

import dataclasses
from itertools import permutations
from statistics import mean

from .model import Problem
from .plan import Plan
from .recurrence import EPS, backward, isolated_latest_stop
from .search import beam_search, exact_search


def _from_state(policy: str, st, **notes) -> Plan:
    return Plan(policy, st.suffix, dict(st.stops), True, None, notes)


def minready(problem: Problem, policy: str = "minready") -> Plan:
    """MinReady (l.576): every unit stops at its earliest legal time s_lo; greedily append the
    unit with the earliest predicted completion on the serial staging path until the demand
    is covered. Prioritizes readiness over training retention."""
    left = sorted(problem.candidates, key=lambda x: x.node)
    order, stops, f, cap = [], {}, 0.0, 0.0
    while left and cap < problem.demand - EPS:
        def done(x):
            return max(x.s_lo + x.p, f) + x.b + x.w
        x = min(left, key=lambda x: (done(x), x.node))
        left.remove(x)
        order.append(x.node)
        stops[x.node] = x.s_lo
        f = max(x.s_lo + x.p, f) + x.b
        cap += x.mu
    ok = cap >= problem.demand - EPS
    return Plan(policy, tuple(order), stops, ok, None, {} if ok else {"reason": "total capacity < demand"})


def _fallback(problem: Problem, policy: str, reason: str) -> Plan:
    """Flagged early-recall fallback for infeasible rules (l.579): MinReady's plan."""
    fb = minready(problem)
    return Plan(policy, fb.staging_order, fb.stops, False, "minready", {"reason": reason})


def ragl(problem: Problem, width: int = 32) -> Plan:
    """RAGL (alg:ragl): joint recall set, staging order and latest stops by backward beam
    search, width W."""
    st = beam_search(problem, width)
    if st is None:
        return _fallback(problem, "ragl", f"beam W={width} found no feasible plan")
    return _from_state("ragl", st, beam_width=width)


def ragl_blind(problem: Problem, width: int = 32) -> Plan:
    """RAGL-blind (P0.6 revision, decision 2): heterogeneity-blind RAGL. Every unit gets the
    pool-average (mu, v, p, b, w); lease bounds (s_lo, s_hi) stay per unit. RAGL's beam search
    runs on that averaged problem, so set, order and stops come from the averaged profiles and
    equal units tie on node name. `feasible` is the rule's own belief; predict() scores the plan
    under the true profiles, so a believed-feasible plan may still miss the deadline or demand
    (reported as measured, not repaired — P0.6 choice A1). In a homogeneous pool it equals RAGL."""
    cs = problem.candidates
    avg = {k: mean(getattr(c, k) for c in cs) for k in ("mu", "v", "p", "b", "w")} if cs else {}
    blind = dataclasses.replace(problem, candidates=tuple(dataclasses.replace(c, **avg) for c in cs))
    st = beam_search(blind, width)
    if st is None:
        return _fallback(problem, "ragl-blind", f"beam W={width} found no feasible plan on averaged profiles")
    return _from_state("ragl-blind", st, beam_width=width,
                       believed_profile={k: round(v, 4) for k, v in avg.items()})


def ragl_exact(problem: Problem) -> Plan:
    """Exhaustive reference for RAGL's objective (<= 8 units)."""
    st = exact_search(problem)
    if st is None:
        return _fallback(problem, "ragl-exact", "no ordered subset meets demand and bounds")
    return _from_state("ragl-exact", st)


def _isolated(problem: Problem, policy: str, ranked, **notes) -> Plan:
    """Shared tail of Startup / ServerlessLLM-style: walk the ranking, keep units whose
    isolated latest stop is legal, recall each at that stop; staging order = arrival order
    (FIFO at the shared server). The shared queue is not considered."""
    order, stops, cap = [], {}, 0.0
    for x in ranked:
        if cap >= problem.demand - EPS:
            break
        s = isolated_latest_stop(problem, x)
        if s < x.s_lo - EPS:
            continue
        order.append(x)
        stops[x.node] = s
        cap += x.mu
    if cap < problem.demand - EPS:
        return _fallback(problem, policy, "isolated-start candidates cannot cover demand")
    order.sort(key=lambda x: (stops[x.node] + x.p, x.node))
    return Plan(policy, tuple(x.node for x in order), stops, True, None, notes)


def startup(problem: Problem) -> Plan:
    """Startup (l.573): rank units by isolated startup-aware opportunity cost per capacity,
    v_i (H - s_iso_i) / mu_i ascending, where s_iso_i = min(s_hi, d_t - p_i - b_i - w_i).
    Take units until demand is covered; recall each at s_iso_i."""
    H = problem.horizon
    ranked = sorted((x for x in problem.candidates if x.mu > 0),
                    key=lambda x: (x.v * (H - isolated_latest_stop(problem, x)) / x.mu, x.node))
    return _isolated(problem, "startup", ranked)


def serverlessllm(problem: Problem) -> Plan:
    """ServerlessLLM-style startup-aware placement (external-style baseline, todo.md #8).

    Ported: ServerlessLLM's placement rule (OSDI'24, sec. 'startup-time-optimized model
    scheduling') picks the server with the lowest estimated model startup time, where the
    estimate depends on where the checkpoint is cached (locality). Here the estimate is the
    unit's measured p_i + b_i + w_i for its current cache state (warm = image cached), rank
    ascending, ties by larger mu then name; recall each at its latest isolated start.
    Not ported: live migration of running inference, its multi-tier checkpoint store and
    loader, per-server loading queues (each unit hosts one replica here). Training cost is
    ignored by design — ServerlessLLM optimizes serving startup only."""
    ranked = sorted((x for x in problem.candidates if x.mu > 0),
                    key=lambda x: (x.p + x.b + x.w, -x.mu, x.node))
    return _isolated(problem, "serverlessllm", ranked)


def serverlessllm_q(problem: Problem) -> Plan:
    """Queue-aware ServerlessLLM-style placement (P0.8 revision, option 1).

    As `serverlessllm`, but the startup estimate includes the wait in the shared staging
    queue — ServerlessLLM's estimator counts the queue in front of a server's loader (OSDI'24,
    'startup-time-optimized model scheduling'); here that queue is the one shared staging
    server. Greedy: with all units dispatched at the same instant, add the unit with the
    lowest estimated time to ready, max(p_i, q) + b_i + w_i, where q = when the queue frees
    (previous unit's staging end + handover); ties by larger mu then name; stop when demand is
    covered. Staging order = dispatch order. Stops = latest legal stops for that order
    (backward recurrence, Prop. 1), so the plan is on time if any timing of that order is.
    Not ported: as `serverlessllm`. Training cost is ignored by design (set and order come
    from startup time only); that is the difference from RAGL."""
    left = [x for x in problem.candidates if x.mu > 0]
    order, q, cap = [], float("-inf"), 0.0
    while left and cap < problem.demand - EPS:
        def ready(x):
            return max(x.p, q + problem.handover) + x.b + x.w
        x = min(left, key=lambda x: (ready(x), -x.mu, x.node))
        left.remove(x)
        order.append(x.node)
        q = max(x.p, q + problem.handover) + x.b
        cap += x.mu
    if cap < problem.demand - EPS:
        return _fallback(problem, "serverlessllm-q", "total capacity < demand")
    stops = backward(problem, order)
    if stops is None:
        return _fallback(problem, "serverlessllm-q", "dispatch order cannot meet the deadline within lease bounds")
    return Plan("serverlessllm-q", tuple(order), stops, True)


def best_order(problem: Problem, nodes: list[str]) -> tuple[tuple[str, ...], dict] | None:
    """RAGL's coupled optimizer on a fixed set: the order whose backward stops minimize cost."""
    c = problem.by_node()
    best = None
    if len(nodes) <= 8:
        for perm in permutations(sorted(nodes)):
            stops = backward(problem, list(perm))
            if stops is None:
                continue
            cost = sum(c[n].v * (problem.horizon - s) for n, s in stops.items())
            if best is None or (round(cost, 9), perm) < (round(best[0], 9), best[1]):
                best = (cost, perm, stops)
    else:
        sub = Problem(tuple(c[n] for n in nodes), sum(c[n].mu for n in nodes) - EPS,
                      problem.deadline, problem.horizon, handover=problem.handover)
        st = beam_search(sub)
        if st is not None:
            best = (st.cost, st.suffix, dict(st.stops))
    return None if best is None else (best[1], best[2])


def capfirst(problem: Problem) -> Plan:
    """CapFirst (l.575): take units by decreasing mu (ties by name) until demand is covered,
    then apply RAGL's coupled order optimizer to that fixed set. Isolates set choice."""
    chosen, cap = [], 0.0
    for x in sorted(problem.candidates, key=lambda x: (-x.mu, x.node)):
        if cap >= problem.demand - EPS or x.mu <= 0:
            break
        chosen.append(x.node)
        cap += x.mu
    if cap < problem.demand - EPS:
        return _fallback(problem, "capfirst", "total capacity < demand")
    res = best_order(problem, chosen)
    if res is None:
        return _fallback(problem, "capfirst", "no order of the capacity-first set meets the deadline")
    return Plan("capfirst", res[0], res[1], True)


POLICIES = {
    "ragl": ragl,
    "ragl-exact": ragl_exact,
    "ragl-blind": ragl_blind,
    "startup": startup,
    "capfirst": capfirst,
    "serverlessllm": serverlessllm,
    "serverlessllm-q": serverlessllm_q,
    "minready": minready,
}
