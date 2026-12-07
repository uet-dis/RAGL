"""live_metrics.py on hand-made rows and summaries."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_metrics as lm  # noqa: E402

SLO = {"ttft_p95_ms": 500, "itl_p95_ms": 100, "request_timeout_s": 30}


def ok(t, ttft=100.0, itl=50.0):
    return {"arrival_s": t, "result": "success", "ttft_ms": ttft, "itl_ms": [itl] * 10, "e2e_ms": ttft + 500,
            "replica": "r1"}


def fail(t, kind="no_replica"):
    return {"arrival_s": t, "result": kind, "ttft_ms": None, "itl_ms": [], "replica": None}


def test_attainment_counts_failures_and_slow_requests():
    rows = [ok(1), ok(2), ok(3, ttft=900), ok(4, itl=150), fail(5)]
    m = lm.request_metrics(rows, SLO, span_s=10)
    assert m["n_requests"] == 5 and m["n_success"] == 4 and m["n_slo_ok"] == 2
    assert m["slo_attainment"] == 0.4
    assert m["fail_rate"] == 0.2 and m["fail_kinds"] == {"no_replica": 1}
    assert m["goodput_rps"] == 0.2
    assert m["ttft_p95_ms"] is None          # the failure is +inf -> null
    assert m["ttft_p50_ms"] == 100.0


def test_windows_and_time_to_slo():
    # window 0 (0-30 s): all fail; window 1 (30-60): pass; window 2 (60-70, partial): pass
    rows = [fail(t) for t in range(0, 30, 3)] + [ok(t) for t in range(30, 70, 2)]
    m = lm.request_metrics(rows, SLO, span_s=70)
    assert [w["pass"] for w in m["windows"]] == [False, True, True]
    assert m["windows"][-1]["end_s"] == 70
    assert m["time_to_slo_s"] == 30.0


def test_time_to_slo_never_when_last_window_fails():
    rows = [ok(t) for t in range(0, 30, 2)] + [fail(t) for t in range(30, 60, 2)]
    assert lm.request_metrics(rows, SLO, span_s=60)["time_to_slo_s"] is None


def test_empty_window_fails():
    rows = [ok(t) for t in range(0, 30, 2)]
    m = lm.request_metrics(rows, SLO, span_s=60)
    assert m["windows"][1] == {"start_s": 30.0, "end_s": 60, "n": 0, "pass": False}


PLAN = {"candidates": [{"node": "a", "mu": 30.0, "v": 400.0}, {"node": "b", "mu": 20.0, "v": 200.0}]}


def summary(ready_b, stop_b=200.0):
    return {"target_capacity_rps": 20.0, "deadline_s": 400.0, "horizon_s": 600.0,
            "capacity_at_deadline_rps": 20.0 if ready_b <= 400 else 0.0,
            "nodes": {"a": {"recalled": False, "trained_s": 600.0},
                      "b": {"recalled": True, "measured_stop_s": stop_b, "measured_ready_s": ready_b}}}


def test_capacity_hit_no_deficit_and_retained_work():
    c = lm.capacity_metrics(summary(395.0), PLAN)
    assert c["capacity_hit"] and c["capacity_deficit_area"] == 0.0
    # U = (400*600 + 200*200) / (600*600) = 280000/360000
    assert c["retained_work_pct"] == pytest.approx(77.7778, abs=1e-3)
    assert c["deadline_missed_by_s"] == {}


def test_late_unit_gives_deficit():
    c = lm.capacity_metrics(summary(420.0), PLAN)
    # unmet 20 rps for 20 s of a 200 s window at D = 20 -> 10 %
    assert not c["capacity_hit"] and c["capacity_deficit_area"] == pytest.approx(10.0)
    assert c["deadline_missed_by_s"] == {"b": 20.0}


def test_never_ready_unit_is_full_deficit():
    s = summary(395.0)
    s["nodes"]["b"]["measured_ready_s"] = None
    s["capacity_at_deadline_rps"] = 0.0
    assert lm.capacity_metrics(s, PLAN)["capacity_deficit_area"] == pytest.approx(100.0)


def test_bootstrap_ci_brackets_mean():
    m, lo, hi = lm.bootstrap_ci([0.9, 0.92, 0.95, 0.97, 1.0])
    assert lo <= m <= hi and m == pytest.approx(0.948)
    assert lm.bootstrap_ci([None, None]) == (None, None, None)
    assert lm.bootstrap_ci([0.5]) == (0.5, None, None)


def test_report_attributes_shared_plan_to_every_policy(tmp_path):
    for rep in (1, 2):
        d = tmp_path / f"run{rep}"
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({
            "cell": "HM-0.30", "policies": ["ragl", "serverlessllm"], "plan_key": "k", "rep": rep,
            "slo_attainment": 0.9 + rep / 100, "ttft_p95_ms": 300, "itl_p95_ms": 60, "e2e_p95_ms": 2000,
            "fail_rate": 0.01, "time_to_slo_s": None if rep == 1 else 0.0,
            "capacity_deficit_area": 0.0, "retained_work_pct": 76.0, "deadline_missed_by_s": {}}))
    table = lm.report(str(tmp_path))
    assert [(r["policy"], r["n"]) for r in table] == [("ragl", 2), ("serverlessllm", 2)]
    assert table[0]["never_slo"] == 1 and table[0]["deadline_misses"] == 0
