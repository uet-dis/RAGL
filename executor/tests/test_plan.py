import json
import os

import pytest

from executor.plan import load_inventory_nodes, load_plan, serving_model_name

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")


def write_plan(tmp_path, **overrides):
    plan = {
        "plan_id": "ragl-20261011-01",
        "policy": "ragl",
        "inputs": {"model": "distilgpt2", "precision": "fp32", "workload_id": "w1",
                   "deadline_s": 120.0, "horizon_s": 240.0, "b_scale": 1.0},
        "feasible": True,
        "fallback": None,
        "recall_set": ["serving-worker-gpu-1", "serving-worker-gpu-3"],
        "stop_times_s": {"serving-worker-gpu-1": 79.133, "serving-worker-gpu-3": 79.585},
        "staging_order": ["serving-worker-gpu-1", "serving-worker-gpu-3"],
        "model_per_node": {"serving-worker-gpu-1": "distilgpt2",
                            "serving-worker-gpu-3": "distilgpt2"},
        "candidates": [{"node": "serving-worker-gpu-1", "gpu_class": "H"},
                        {"node": "serving-worker-gpu-2", "gpu_class": "H"},
                        {"node": "serving-worker-gpu-3", "gpu_class": "M"}],
        "predicted": {"ready_s": {"serving-worker-gpu-1": 116.668,
                                    "serving-worker-gpu-3": 120.0}},
    }
    plan.update(overrides)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def test_load_plan_basic(tmp_path):
    p = load_plan(write_plan(tmp_path))
    assert p.plan_id == "ragl-20261011-01"
    assert p.recall_set == ["serving-worker-gpu-1", "serving-worker-gpu-3"]
    assert p.staging_order == ["serving-worker-gpu-1", "serving-worker-gpu-3"]
    assert p.stop_times_s["serving-worker-gpu-1"] == pytest.approx(79.133)
    assert p.candidate_nodes == ["serving-worker-gpu-1", "serving-worker-gpu-2",
                                  "serving-worker-gpu-3"]
    assert p.predicted_ready_s["serving-worker-gpu-3"] == pytest.approx(120.0)
    assert p.feasible is True
    assert p.fallback is None


def test_load_plan_rejects_b_scale(tmp_path):
    bad = write_plan(tmp_path, inputs={"model": "distilgpt2", "precision": "fp32",
                                        "workload_id": "w1", "deadline_s": 120.0,
                                        "horizon_s": 240.0, "b_scale": 0.5})
    with pytest.raises(SystemExit, match="b_scale"):
        load_plan(bad)


def test_load_plan_infeasible_fallback(tmp_path):
    p = load_plan(write_plan(tmp_path, feasible=False, fallback="minready"))
    assert p.feasible is False
    assert p.fallback == "minready"


def test_load_inventory_nodes():
    nodes = load_inventory_nodes(os.path.join(FIX, "inventory.yaml"))
    assert nodes["serving-worker-gpu-1"].gpu_class == "H"
    assert nodes["serving-worker-gpu-1"].gpu_id == "0"
    assert nodes["serving-worker-gpu-3"].gpu_class == "M"


def test_serving_model_name():
    assert serving_model_name(os.path.join(FIX, "inventory.yaml")) == "distilgpt2"
