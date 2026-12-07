"""Per-run summary: predicted vs. measured ready time per node, deadline met y/n.

Measured ready_s is read from each node's C7 event log (logs/<op_id>.jsonl):
warmup_complete timestamp minus t0 — matching the plan's ready_s definition (predict() in
planner/plan.py: tl.ready = model_staging_complete + w_i, i.e. end of warm-up).

Measured stages follow the planner's split (C3): p = recall_signal -> isvc_applied minus the
lock wait, b = model_staging_start -> model_staging_complete, w = model_staging_complete ->
warmup_complete. lock_wait_s = staging gate open (executor event) - ownership_transferred,
floored at 0: the time a prepared unit queued for the shared staging server. C7 is unchanged;
the lock wait lives in the executor's own events.jsonl.
"""
from __future__ import annotations

import json
from pathlib import Path

from .plan import Plan
from .run import ExecutionResult


def _stages(logs_dir: Path, op_id: str) -> dict[str, int]:
    path = logs_dir / f"{op_id}.jsonl"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["stage"]] = rec["timestamp_ns"]
    return out


def _s(a: int | None, b: int | None) -> float | None:
    return None if a is None or b is None else round((b - a) / 1e9, 3)


def build_summary(plan: Plan, result: ExecutionResult, logs_dir: Path,
                   t0_epoch_ns: int) -> dict:
    inp = plan.raw["inputs"]
    deadline_s = inp["deadline_s"]
    mu = {c["node"]: c.get("mu") for c in plan.raw["candidates"]}
    gate_open = {e["node"]: e["wall_ns"] for e in result.events if e["event"] == "staging_gate_open"}
    per_node, cap = {}, 0.0
    for node, nr in result.nodes.items():
        if not nr.recalled:
            stopped = nr.stopped_wall_s
            per_node[node] = {
                "op_id": nr.op_id, "recalled": False,
                "trained_s": round(stopped - t0_epoch_ns / 1e9, 3) if stopped else None,
                "error": result.errors.get(node),
            }
            continue
        st = _stages(logs_dir, nr.op_id)
        ready_ns = st.get("warmup_complete")
        measured_s = _s(t0_epoch_ns, ready_ns)
        lock = None
        if nr.stage_after is not None and "ownership_transferred" in st and node in gate_open:
            lock = max(0.0, round((gate_open[node] - st["ownership_transferred"]) / 1e9, 3))
        p = _s(st.get("recall_signal"), st.get("isvc_applied"))
        met = measured_s is not None and measured_s <= deadline_s
        if met and mu.get(node):
            cap += mu[node]
        per_node[node] = {
            "op_id": nr.op_id, "recalled": True,
            "stop_time_s": plan.stop_times_s.get(node),
            "measured_stop_s": _s(t0_epoch_ns, st.get("recall_signal")),
            "predicted_ready_s": plan.predicted_ready_s.get(node),
            "measured_ready_s": measured_s,
            "lock_wait_s": lock,
            "measured_p_s": round(p - (lock or 0.0), 3) if p is not None else None,
            "measured_b_s": _s(st.get("model_staging_start"), st.get("model_staging_complete")),
            "measured_w_s": _s(st.get("model_staging_complete"), ready_ns),
            "deadline_met": met,
            "error": result.errors.get(node),
        }
    pred = plan.raw.get("predicted", {})
    return {
        "plan_id": plan.plan_id,
        "policy": plan.policy,
        "setup": {k: inp.get(k) for k in ("model", "precision", "runtime", "train_batch", "workload_id")},
        "t0_wall_epoch_ns": t0_epoch_ns,
        "deadline_s": deadline_s,
        "horizon_s": inp.get("horizon_s"),
        "target_capacity_rps": inp.get("target_capacity_rps"),
        "capacity_at_deadline_rps": round(cap, 4),
        "predicted_capacity_at_deadline_rps": pred.get("capacity_at_deadline_rps"),
        "recall_set": plan.recall_set,
        "staging_order": plan.staging_order,
        "staging": "serial, enforced by the executor's staging lock (P0.2 disclosure)",
        "non_recalled_candidates": result.non_recalled,
        "all_ready": result.all_ready,
        "nodes": per_node,
        "errors": result.errors,
    }


def write_summary(summary: dict, out_dir: Path, events: list[dict] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    if events is not None:
        (out_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return path
