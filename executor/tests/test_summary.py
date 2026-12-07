import json

from executor.plan import load_plan
from executor.run import ExecutionResult, NodeRun
from executor.summary import build_summary, write_summary
from .test_plan import write_plan


def _write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def test_build_summary_measured_vs_predicted(tmp_path):
    plan = load_plan(write_plan(tmp_path))
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()

    t0_ns = 1_000_000_000_000
    op1 = "ragl-20261011-01__gpu-1"
    _write_jsonl(logs_dir / f"{op1}.jsonl", [
        {"operation_id": op1, "resource_id": "x", "epoch": 1, "stage": "recall_signal",
         "timestamp_ns": t0_ns + 79_133_000_000, "result": "ok", "metadata": {}},
        {"operation_id": op1, "resource_id": "x", "epoch": 2, "stage": "warmup_complete",
         "timestamp_ns": t0_ns + 110_000_000_000, "result": "ok", "metadata": {}},
    ])
    # gpu-3 never produced a log (simulate a failure before warmup)

    result = ExecutionResult(plan_id=plan.plan_id, t0_wall=t0_ns / 1e9)
    result.nodes["serving-worker-gpu-1"] = NodeRun(node="serving-worker-gpu-1", op_id=op1)
    result.nodes["serving-worker-gpu-3"] = NodeRun(
        node="serving-worker-gpu-3", op_id="ragl-20261011-01__gpu-3")
    result.errors["serving-worker-gpu-3"] = "phase2-handoff.sh exited 1"

    summary = build_summary(plan, result, logs_dir, t0_ns)

    assert summary["capacity_at_deadline_rps"] == 0.0  # fixture candidates carry no mu
    g1 = summary["nodes"]["serving-worker-gpu-1"]
    assert g1["measured_ready_s"] == 110.0
    assert g1["predicted_ready_s"] == 116.668
    assert g1["deadline_met"] is True  # 110 <= 120 deadline

    g3 = summary["nodes"]["serving-worker-gpu-3"]
    assert g3["measured_ready_s"] is None
    assert g3["deadline_met"] is False
    assert g3["error"] == "phase2-handoff.sh exited 1"

    assert summary["deadline_s"] == 120.0
    assert summary["recall_set"] == plan.recall_set


def test_write_summary_creates_file(tmp_path):
    out = write_summary({"a": 1}, tmp_path / "run1")
    assert out.exists()
    assert json.loads(out.read_text()) == {"a": 1}


def test_lock_wait_split_from_p(tmp_path):
    plan = load_plan(write_plan(tmp_path))
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    t0 = 1_000_000_000_000
    op = "ragl-20261011-01__gpu-3"
    S = 1_000_000_000
    _write_jsonl(logs_dir / f"{op}.jsonl", [
        {"stage": st, "timestamp_ns": t0 + sec * S} for st, sec in (
            ("recall_signal", 80), ("ownership_transferred", 100), ("isvc_applied", 130),
            ("model_staging_start", 132), ("model_staging_complete", 160),
            ("warmup_complete", 175))])
    result = ExecutionResult(plan_id=plan.plan_id, t0_wall=t0 / 1e9)
    result.nodes["serving-worker-gpu-3"] = NodeRun(
        node="serving-worker-gpu-3", op_id=op, stage_after=tmp_path / "gate")
    result.events.append({"event": "staging_gate_open", "node": "serving-worker-gpu-3",
                          "wall_ns": t0 + 129 * S})
    g = build_summary(plan, result, logs_dir, t0)["nodes"]["serving-worker-gpu-3"]
    assert g["lock_wait_s"] == 29.0
    assert g["measured_p_s"] == 21.0   # 50 s recall->apply minus 29 s queued
    assert g["measured_b_s"] == 28.0 and g["measured_w_s"] == 15.0
    assert g["measured_ready_s"] == 175.0 and g["deadline_met"] is False


def test_write_summary_events(tmp_path):
    write_summary({"a": 1}, tmp_path, [{"event": "t0", "node": None, "wall_ns": 1}])
    assert json.loads((tmp_path / "events.jsonl").read_text()) == {"event": "t0", "node": None, "wall_ns": 1}
