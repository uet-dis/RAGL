import json
import random

import pytest

from planner.model import Problem
from planner.plan import predict, to_c8
from planner.policies import (POLICIES, capfirst, ragl, ragl_blind, ragl_exact, serverlessllm,
                              serverlessllm_q, startup)

from .helpers import cand, random_problem, timeline_problem


def test_startup_misses_ragl_hits_on_timeline():
    pr = timeline_problem()
    st, rg = startup(pr), ragl(pr)
    ps, pg = predict(pr, st), predict(pr, rg)
    assert st.stops == {"a": 15, "b": 15}
    assert ps["ready_s"] == {"a": 40, "b": 55}
    assert not ps["capacity_hit"] and ps["capacity_deficit_area"] > 0
    assert pg["capacity_hit"] and pg["capacity_deficit_area"] == 0
    assert pg["retained_work_pct"] < ps["retained_work_pct"]


def test_parallel_staging_rescues_startup():
    pr = timeline_problem()
    assert predict(pr, startup(pr), "parallel")["capacity_hit"]


def test_serverlessllm_ranks_by_startup_time():
    pr = Problem((cand("fast", 1, 1, 1, v=10), cand("slow", 5, 15, 5)),
                 demand=1, deadline=40, horizon=80)
    assert serverlessllm(pr).staging_order == ("fast",)
    assert startup(pr).staging_order == ("slow",)


def test_serverlessllm_q_sees_the_queue():
    # Same two-unit collision Startup/ServerlessLLM miss: the queue-aware variant backs the
    # first unit's stop off so both are ready at d_t.
    pr = timeline_problem()
    p = serverlessllm_q(pr)
    assert p.feasible and predict(pr, p)["capacity_hit"]
    assert not predict(pr, serverlessllm(pr))["capacity_hit"]


def test_serverlessllm_q_still_ranks_by_startup_time():
    pr = Problem((cand("fast", 1, 1, 1, v=10), cand("slow", 5, 15, 5)),
                 demand=1, deadline=40, horizon=80)
    assert serverlessllm_q(pr).staging_order == ("fast",)


def test_serverlessllm_q_orders_by_startup_not_training_cost():
    # Both units needed. Dispatch order = fastest startup first (fast, slow); RAGL instead
    # stages the low-v unit first so the high-v unit keeps training longer.
    pr = Problem((cand("fast", 1, 10, 1, v=10), cand("slow", 5, 10, 5, v=1)),
                 demand=2, deadline=40, horizon=80)
    q, rg = serverlessllm_q(pr), ragl(pr)
    assert q.staging_order == ("fast", "slow") and q.stops == {"fast": 14, "slow": 20}
    assert rg.staging_order == ("slow", "fast")
    cost = lambda p: predict(pr, p)["opportunity_cost"]
    assert predict(pr, q)["capacity_hit"] and cost(q) > cost(rg)


@pytest.mark.parametrize("seed", range(30))
def test_serverlessllm_q_plans_are_on_time(seed):
    pr = random_problem(random.Random(4000 + seed), 5)
    p = serverlessllm_q(pr)
    if p.feasible:
        assert predict(pr, p)["capacity_hit"]


def test_capfirst_takes_largest_mu():
    pr = Problem((cand("a", 1, 1, 1, mu=1), cand("b", 1, 1, 1, mu=2), cand("c", 1, 1, 1, mu=1.5)),
                 demand=3, deadline=40, horizon=80)
    assert set(capfirst(pr).staging_order) == {"b", "c"}


@pytest.mark.parametrize("name", [n for n in POLICIES if n != "minready"])
def test_infeasible_falls_back_flagged(name):
    pr = Problem(timeline_problem().candidates, demand=5, deadline=40, horizon=80)
    plan = POLICIES[name](pr)
    assert plan.policy == name and not plan.feasible and plan.fallback == "minready"


@pytest.mark.parametrize("seed", range(30))
def test_ragl_exact_no_worse_than_capfirst(seed):
    pr = random_problem(random.Random(3000 + seed), 6)
    ex, cf = ragl_exact(pr), capfirst(pr)
    if ex.feasible and cf.feasible:
        cost = lambda p: predict(pr, p)["opportunity_cost"]
        assert cost(ex) <= cost(cf) + 1e-6


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("name", list(POLICIES))
def test_deterministic_and_within_bounds(name, seed):
    pr = random_problem(random.Random(4000 + seed), 6, s_hi_prob=0.3)
    p1, p2 = POLICIES[name](pr), POLICIES[name](pr)
    assert p1 == p2
    c = pr.by_node()
    assert set(p1.stops) == set(p1.staging_order)
    if p1.feasible:
        for n, s in p1.stops.items():
            assert c[n].s_lo - 1e-9 <= s <= pr.s_hi(c[n]) + 1e-9
        if name != "ragl-blind":  # blind covers demand only under its averaged belief
            assert sum(c[n].mu for n in p1.staging_order) >= pr.demand - 1e-9


def test_c8_roundtrip():
    pr = timeline_problem()
    doc = json.loads(json.dumps(to_c8(pr, ragl(pr), "ragl-x-01", {"deadline_s": 40})))
    for k in ("plan_id", "policy", "recall_set", "stop_times_s", "staging_order", "model_per_node",
              "predicted", "predicted_parallel_staging", "feasible", "fallback", "candidates"):
        assert k in doc
    assert doc["staging_order"] == ["a", "b"] and doc["stop_times_s"] == {"a": 0, "b": 15}


def test_ragl_blind_equals_ragl_when_homogeneous():
    pr = Problem(tuple(cand(f"u{i}", 6, 18, 5, mu=2, v=1.5) for i in range(4)),
                 demand=3.5, deadline=60, horizon=120)
    rb, rg = ragl_blind(pr), ragl(pr)
    assert (rb.staging_order, rb.stops) == (rg.staging_order, rg.stops)


def test_ragl_blind_misses_demand_under_true_profiles():
    # H (mu 38) and M (mu 21); demand 25. Averaged mu = 29.5 >= 25, so blind takes one unit
    # and the tie on equal averaged cost goes to the name "a-m" -> the M unit, which can't cover.
    h = cand("b-h", 5, 30, 10, mu=38, v=431, cls="H")
    m = cand("a-m", 5, 30, 10, mu=21, v=271, cls="M")
    pr = Problem((h, m), demand=25, deadline=200, horizon=400)
    rb = ragl_blind(pr)
    assert rb.feasible and rb.staging_order == ("a-m",)
    assert not predict(pr, rb)["capacity_hit"]
    assert ragl(pr).staging_order == ("b-h",) and predict(pr, ragl(pr))["capacity_hit"]
    assert rb.notes["believed_profile"]["mu"] == 29.5
