"""Plan object, predicted metrics, and the C8 JSON (docs/tasks/CONTRACTS.md)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .model import Problem
from .recurrence import EPS, forward


@dataclass(frozen=True)
class Plan:
    policy: str
    staging_order: tuple[str, ...]   # forward order pi = recall set S
    stops: dict[str, float]          # s_i
    feasible: bool                   # the policy's own rule produced this plan
    fallback: str | None = None      # set when an infeasible rule fell back (main.tex l.579)
    notes: dict = field(default_factory=dict)


def predict(problem: Problem, plan: Plan, staging: str = "serial") -> dict:
    """Predicted readiness and the paper's two metrics for this plan, using the same profiles
    for every policy. Startup-style plans are evaluated on the serial path they ignored."""
    order = list(plan.staging_order)
    tl = forward(problem, order, plan.stops, staging)
    c = problem.by_node()
    D, d_t, H = problem.demand, problem.deadline, problem.horizon

    # capacity-deficit area, eq:deficit (l.582): integral over [d_t, H] of [D - C_ready]+
    events = sorted((max(t, d_t), c[n].mu) for n, t in tl.ready.items() if t < H)
    area, cap, prev = 0.0, 0.0, d_t
    for t, mu in events:
        area += max(0.0, D - cap) * (t - prev)
        cap, prev = cap + mu, t
    area += max(0.0, D - cap) * (H - prev)
    deficit = 100.0 * area / (D * (H - d_t)) if D > 0 and H > d_t else 0.0

    cap_at_dt = sum(c[n].mu for n, t in tl.ready.items() if t <= d_t + EPS)
    # retained training work U (l.581), all candidates; SIGTERM recall loses no progress
    ref = sum(x.v * H for x in problem.candidates)
    kept = sum(x.v * (min(max(plan.stops[x.node], 0.0), H) if x.node in plan.stops else H)
               for x in problem.candidates)
    return {
        "staging_model": staging,
        "ready_s": {n: round(t, 3) for n, t in tl.ready.items()},
        "stage_start_s": {n: round(t, 3) for n, t in tl.stage_start.items()},
        "capacity_at_deadline_rps": round(cap_at_dt, 4),
        "capacity_hit": cap_at_dt >= D - EPS,
        "capacity_deficit_area": round(deficit, 4),
        "retained_work_pct": round(100.0 * kept / ref, 4) if ref > 0 else 0.0,
        "opportunity_cost": round(sum(c[n].v * (H - s) for n, s in plan.stops.items()), 4),
    }


def to_c8(problem: Problem, plan: Plan, plan_id: str, inputs: dict) -> dict:
    c = problem.by_node()
    order = list(plan.staging_order)
    return {
        "plan_id": plan_id,
        "policy": plan.policy,
        "inputs": inputs,
        "feasible": plan.feasible,
        "fallback": plan.fallback,
        "recall_set": sorted(order),
        "stop_times_s": {n: round(plan.stops[n], 3) for n in order},
        "staging_order": order,
        "model_per_node": {n: c[n].model for n in order},
        "candidates": [
            {"node": x.node, "gpu_class": x.gpu_class, "mu": x.mu, "v": x.v,
             "p": round(x.p, 3), "b": round(x.b, 3), "w": round(x.w, 3),
             "s_lo": x.s_lo, "s_hi": None if x.s_hi == float("inf") else x.s_hi,
             "cache_state": x.cache_state}
            for x in problem.candidates
        ],
        "predicted": predict(problem, plan, "serial"),
        "predicted_parallel_staging": predict(problem, plan, "parallel"),
        "notes": plan.notes,
    }
