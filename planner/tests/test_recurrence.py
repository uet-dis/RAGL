import dataclasses
import random

import pytest

from planner.model import Problem
from planner.recurrence import EPS, backward, forward, isolated_latest_stop

from .helpers import cand, random_problem, timeline_problem


def test_isolated_stops_collide_on_staging():
    pr = timeline_problem()
    a, b = pr.candidates
    assert isolated_latest_stop(pr, a) == isolated_latest_stop(pr, b) == 15
    tl = forward(pr, ["a", "b"], {"a": 15, "b": 15})
    assert tl.ready == {"a": 40, "b": 55}


def test_backward_staggers_stops():
    pr = timeline_problem()
    stops = backward(pr, ["a", "b"])
    assert stops == {"a": 0, "b": 15}
    assert forward(pr, ["a", "b"], stops).ready == {"a": 25, "b": 40}


def three(s_hi_c=float("inf")):
    return Problem((cand("A", 2, 4, 3), cand("B", 3, 5, 2), cand("C", 1, 6, 1, s_hi=s_hi_c)),
                   demand=3, deadline=30, horizon=60)


def test_three_unit_hand_case():
    pr = three()
    stops = backward(pr, ["A", "B", "C"])
    assert stops == {"A": 12, "B": 15, "C": 22}
    tl = forward(pr, ["A", "B", "C"], stops)
    assert tl.stage_start == {"A": 14, "B": 18, "C": 23}
    assert tl.ready == {"A": 21, "B": 25, "C": 30}


def test_s_hi_caps_stop_but_keeps_queue_slot():
    pr = three(s_hi_c=20)
    stops = backward(pr, ["A", "B", "C"])
    assert stops == {"A": 12, "B": 15, "C": 20}
    assert forward(pr, ["A", "B", "C"], stops).ready["C"] == 30


def test_s_lo_violation_rejects_order():
    pr = timeline_problem(s_lo=10)
    assert backward(pr, ["a", "b"]) is None      # a first would need s_a = 0 < 10
    assert backward(pr, ["b", "a"]) == {"b": 0, "a": 15}


def legal(pr, order, stops):
    c = pr.by_node()
    if any(stops[n] < c[n].s_lo - EPS or stops[n] > pr.s_hi(c[n]) + EPS for n in order):
        return False
    return all(t <= pr.deadline + EPS for t in forward(pr, order, stops).ready.values())


@pytest.mark.parametrize("seed", range(200))
def test_prop1_latest_stops_are_componentwise_maximal(seed):
    rng = random.Random(seed)
    pr = random_problem(rng, rng.randint(2, 5), s_hi_prob=0.3)
    order = [c.node for c in pr.candidates]
    rng.shuffle(order)
    latest = backward(pr, order)
    if latest is None:
        return
    assert legal(pr, order, latest)
    c = pr.by_node()
    for _ in range(50):  # random legal schedules never stop later than backward's
        trial = {n: latest[n] + rng.uniform(-6, 2) for n in order}
        if legal(pr, order, trial):
            assert all(trial[n] <= latest[n] + 1e-7 for n in order)
    for n in order:     # each latest stop is tight unless capped by s_hi
        if latest[n] < pr.s_hi(c[n]) - 0.01:
            assert not legal(pr, order, {**latest, n: latest[n] + 0.01})


def test_handover_zero_is_paper_model():
    pr = three()
    assert pr.handover == 0.0
    assert backward(pr, ["A", "B", "C"]) == {"A": 12, "B": 15, "C": 22}


def test_handover_hand_case():
    # h = 1: each queued unit's staging starts 1 s after its predecessor's f
    pr = dataclasses.replace(three(), handover=1.0)
    stops = backward(pr, ["A", "B", "C"])
    assert stops == {"A": 10, "B": 14, "C": 22}
    tl = forward(pr, ["A", "B", "C"], stops)
    assert tl.stage_start == {"A": 12, "B": 17, "C": 23}
    assert tl.ready == {"A": 19, "B": 24, "C": 30}


def test_handover_not_added_when_unit_arrives_late():
    pr = dataclasses.replace(timeline_problem(), handover=2.0)
    # a: stop 0 -> staging ends at 20; b arrives at 35, after the handover window
    tl0 = forward(dataclasses.replace(pr, handover=0.0), ["a", "b"], {"a": 0, "b": 30})
    tl = forward(pr, ["a", "b"], {"a": 0, "b": 30})
    assert tl.ready == tl0.ready


@pytest.mark.parametrize("seed", range(100))
def test_handover_backward_is_tight_and_legal(seed):
    rng = random.Random(seed)
    pr = dataclasses.replace(random_problem(rng, rng.randint(1, 5)), handover=rng.uniform(0, 5))
    order = [c.node for c in pr.candidates]
    rng.shuffle(order)
    stops = backward(pr, order)
    if stops is None:
        return
    assert legal(pr, order, stops)
    # Prop. 1 still holds: pushing any stop later by a bit breaks the deadline or s_hi
    c = pr.by_node()
    for n in order:
        if stops[n] < pr.s_hi(c[n]) - 1e-6:
            later = dict(stops, **{n: stops[n] + 1e-3})
            assert not legal(pr, order, later)
