"""Load a C8 plan JSON and the parts of gpu-inventory.yaml the executor needs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Plan:
    plan_id: str
    policy: str
    model: str
    feasible: bool
    fallback: str | None
    recall_set: list[str]              # nodes to actually recall + reserve
    stop_times_s: dict[str, float]      # s_i, seconds relative to t0
    staging_order: list[str]            # pi — shared model-pull gate order
    model_per_node: dict[str, str]
    candidate_nodes: list[str]          # every node the planner considered (incl. non-recalled)
    predicted_ready_s: dict[str, float]
    raw: dict


def load_plan(path: str | Path) -> Plan:
    raw = json.loads(Path(path).read_text())
    if raw["inputs"].get("b_scale", 1.0) != 1.0:
        raise SystemExit(f"{path}: inputs.b_scale != 1 — this is a synthetic sensitivity plan "
                          "(CONTRACTS.md C8), not meant to be executed on the cluster")
    return Plan(
        plan_id=raw["plan_id"],
        policy=raw["policy"],
        model=raw["inputs"]["model"],
        feasible=raw["feasible"],
        fallback=raw.get("fallback"),
        recall_set=list(raw["recall_set"]),
        stop_times_s={k: float(v) for k, v in raw["stop_times_s"].items()},
        staging_order=list(raw["staging_order"]),
        model_per_node=dict(raw["model_per_node"]),
        candidate_nodes=[c["node"] for c in raw["candidates"]],
        predicted_ready_s=dict(raw.get("predicted", {}).get("ready_s", {})),
        raw=raw,
    )


@dataclass(frozen=True)
class NodeInfo:
    hostname: str
    gpu_class: str
    gpu_id: str


def load_inventory_nodes(inventory_path: str | Path) -> dict[str, NodeInfo]:
    d = yaml.safe_load(Path(inventory_path).read_text())
    out = {}
    for n in d["nodes"]:
        out[n["hostname"]] = NodeInfo(n["hostname"], n["gpu_class"], str(n["gpu_id"]))
    return out


def serving_model_name(inventory_path: str | Path) -> str:
    d = yaml.safe_load(Path(inventory_path).read_text())
    return d["models"]["serving"][0]["name"]
