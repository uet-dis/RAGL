import dataclasses
import random

import pytest

from planner.model import Problem
from planner.search import beam_search, exact_search
from planner.recurrence import forward

from .helpers import cand, random_problem, timeline_problem


def test_timeline_cost():
    st = beam_search(timeline_problem())
    assert st.cost == pytest.approx(145)
    assert exact_search(timeline_problem()).cost == pytest.approx(145)


def test_prefers_cached_unit():
    pr = Problem((cand("a", 5, 15, 5), cand("b", 5, 15, 5), cand("c", 5, 3, 5, v=1.2)),
                 demand=2, deadline=40, horizon=80)
    for st in (beam_search(pr), exact_search(pr)):
        assert st.suffix == ("a", "c")
        assert st.cost == pytest.approx(68 + 1.2 * 53)


def test_infeasible_returns_none():
    pr = Problem(timeline_problem().candidates, demand=5, deadline=40, horizon=80)
    assert beam_search(pr) is None and exact_search(pr) is None


@pytest.mark.parametrize("seed", range(60))
def test_beam_matches_exact(seed):
    rng = random.Random(1000 + seed)
    pr = random_problem(rng, rng.randint(3, 8))
    ex, bm = exact_search(pr), beam_search(pr, 32)
    assert (ex is None) == (bm is None)
    if ex is not None:
        assert bm.cost == pytest.approx(ex.cost, rel=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_narrow_beam_never_beats_exact(seed):
    rng = random.Random(2000 + seed)
    pr = random_problem(rng, 7, frac=0.5)
    ex, bm = exact_search(pr), beam_search(pr, 1)
    if bm is not None:
        assert ex is not None and bm.cost >= ex.cost - 1e-7


def test_exact_refuses_large_instances():
    pr = random_problem(random.Random(0), 9)
    with pytest.raises(ValueError):
        exact_search(pr)


@pytest.mark.parametrize("seed", range(30))
def test_beam_matches_exact_with_handover(seed):
    rng = random.Random(3000 + seed)
    pr = dataclasses.replace(random_problem(rng, rng.randint(3, 7)), handover=rng.uniform(1, 6))
    ex, bm = exact_search(pr), beam_search(pr, 32)
    assert (ex is None) == (bm is None)
    if ex is not None:
        assert bm.cost == pytest.approx(ex.cost, rel=1e-9)
        # every unit is ready by the deadline under the handover-aware forward model
        tl = forward(pr, list(bm.suffix), dict(bm.stops))
        assert max(tl.ready.values()) <= pr.deadline + 1e-6
