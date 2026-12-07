"""Build a planner `Problem` from measured profiles (CONTRACTS.md C3/C4/C5/C6) + inventory.

Per candidate node i (inventory roles include serving and training):
  p_i, b_i, w_i  <- C3 readiness-stages.csv, concurrency==1 rows, chosen cache_state,
                    reduced by `stat` (median | pNN nearest-rank | max), ms -> s, x time_factor.
                    With `runtime` set, only rows whose (model, runtime[, train_batch]) columns
                    match (C3 v2): p/b/w depend on the serving stack and trainer batch, so rows
                    from another setup must not mix in. Unlabeled rows are rejected.
  mu_i           <- C5 serving-capacity.csv, median mu_at_slo_rps for (model, precision,
                    workload); node-specific rows preferred, else class-level median
  v_i            <- C6 training.csv, median samples_per_s (optionally filtered by train_model;
                    with `train_batch` set, batch_size==train_batch rows, else all rows + a
                    fallback note)
  chi            <- C4 compatibility-matrix.csv (optional): chi==0 for (model, class,
                    precision) excludes the class
"""
from __future__ import annotations

import csv
import math
import os
import re
import statistics

import yaml

from .model import Candidate, Problem

_STAGES = (("p", "p_i_ms"), ("b", "b_i_ms"), ("w", "w_i_ms"))


def stage_stat(values: list[float], stat: str) -> float:
    """Reduce samples: 'median', 'max', or 'pNN' (nearest-rank percentile, deterministic)."""
    vals = sorted(float(v) for v in values)
    if not vals:
        raise ValueError("stage_stat: no values")
    if stat == "median":
        return float(statistics.median(vals))
    if stat == "max":
        return vals[-1]
    m = re.fullmatch(r"p(\d+(?:\.\d+)?)", stat)
    if not m:
        raise ValueError(f"stage_stat: unknown stat {stat!r} (use median, max, pNN)")
    q = float(m.group(1))
    if not 0 < q <= 100:
        raise ValueError(f"stage_stat: percentile out of range in {stat!r}")
    rank = math.ceil(q / 100.0 * len(vals))
    return vals[max(rank, 1) - 1]


def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _float(cell: str | None) -> float | None:
    if cell is None or str(cell).strip() == "":
        return None
    try:
        return float(cell)
    except ValueError:
        return None


def _median_of(rows, col) -> float | None:
    vals = [x for x in (_float(r.get(col)) for r in rows) if x is not None]
    return float(statistics.median(vals)) if vals else None


def load_problem(profile_dirs: list[str], *, inventory: str, model: str, precision: str = "fp32",
                 workload: str = "w1", demand: float, deadline: float,
                 horizon: float | None = None, stat: str = "median",
                 cache_state: str | dict[str, str] = "warm", time_factor: float = 1.0,
                 protect: dict[str, float] | None = None, expiry: dict[str, float] | None = None,
                 nodes: list[str] | None = None, base_dir: str = ".",
                 train_model: str | None = None, runtime: str | None = None,
                 train_batch: int | None = None) -> Problem:
    protect = protect or {}
    expiry = expiry or {}
    if horizon is None:
        horizon = 2.0 * deadline

    def resolve(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(base_dir, p)

    with open(resolve(inventory)) as f:
        inv = yaml.safe_load(f)

    profiles: dict[str, str] = {}
    for d in profile_dirs:
        cls = os.path.basename(os.path.normpath(d))
        profiles[cls] = resolve(d)

    excluded: dict[str, str] = {}
    fallbacks: dict[str, list[str]] = {}
    sources: dict[str, dict] = {}
    class_data: dict[str, dict] = {}

    def load_class(cls: str) -> dict:
        if cls in class_data:
            return class_data[cls]
        pdir = profiles[cls]
        data: dict = {"chi0": None}

        compat = os.path.join(pdir, "compatibility-matrix.csv")
        if os.path.exists(compat):
            for r in _read_csv(compat):
                if (r.get("model") == model and r.get("gpu_class", cls) == cls
                        and r.get("precision") == precision and _float(r.get("chi")) == 0.0):
                    data["chi0"] = (r.get("incompatible_reason") or "").strip() or "chi=0"
                    break
        if data["chi0"] is not None:
            class_data[cls] = data
            return data

        def check_class(rows, fname):
            bad = {r.get("gpu_class") for r in rows if r.get("gpu_class") not in (None, "", cls)}
            if bad:
                raise ValueError(f"{pdir}/{fname}: gpu_class {sorted(bad)} != dir class {cls!r}")

        cap = os.path.join(pdir, "serving-capacity.csv")
        cap_rows = []
        if os.path.exists(cap):
            cap_rows = [r for r in _read_csv(cap) if r.get("model") == model
                        and r.get("precision") == precision and r.get("workload_id") == workload]
            check_class(cap_rows, "serving-capacity.csv")
        data["cap_rows"] = cap_rows
        data["mu_class"] = _median_of(cap_rows, "mu_at_slo_rps")
        if data["mu_class"] is None:
            raise ValueError(f"class {cls}: no mu_at_slo_rps in {cap} for model={model} "
                             f"precision={precision} workload={workload}")

        tr = os.path.join(pdir, "training.csv")
        tr_rows = _read_csv(tr) if os.path.exists(tr) else []
        check_class(tr_rows, "training.csv")
        if train_model:
            tr_rows = [r for r in tr_rows if r.get("model") == train_model]
        data["v_note"] = None
        if train_batch is not None:
            same = [r for r in tr_rows if _float(r.get("batch_size")) == float(train_batch)]
            if same:
                tr_rows = same
            elif tr_rows:
                got = sorted({r.get("batch_size", "") for r in tr_rows})
                data["v_note"] = f"v: no batch_size={train_batch} rows, used batch_size {got}"
        data["v"] = _median_of(tr_rows, "samples_per_s")
        if data["v"] is None:
            raise ValueError(f"class {cls}: no samples_per_s in {tr}"
                             + (f" for train_model={train_model}" if train_model else ""))

        rs = os.path.join(pdir, "readiness-stages.csv")
        rs_rows = _read_csv(rs) if os.path.exists(rs) else []
        rs_rows = [r for r in rs_rows if str(r.get("concurrency", "")).strip() == "1"]
        if runtime is not None:
            def setup_ok(r):
                return (r.get("model") == model and r.get("runtime") == runtime
                        and (train_batch is None or _float(r.get("train_batch")) == float(train_batch)))
            kept = [r for r in rs_rows if setup_ok(r)]
            if rs_rows and not kept:
                got = sorted({(r.get("model") or "?", r.get("runtime") or "?", r.get("train_batch") or "?")
                              for r in rs_rows})
                raise ValueError(f"{rs}: no concurrency-1 rows for model={model} runtime={runtime}"
                                 f" train_batch={train_batch}; rows have (model, runtime, train_batch)"
                                 f" {got} ('?' = unlabeled, pre-C3 v2)")
            rs_rows = kept
        data["rs_rows"] = rs_rows
        class_data[cls] = data
        return data

    def stages(rows, label) -> dict[str, float]:
        out = {}
        for key, col in _STAGES:
            vals = [x for x in (_float(r.get(col)) for r in rows) if x is not None]
            if not vals:
                raise ValueError(f"{label}: no values for {col}")
            out[key] = stage_stat(vals, stat) / 1000.0 * time_factor
        return out

    cands = []
    for n in inv.get("nodes", []):
        host = n["hostname"]
        cls = str(n.get("gpu_class"))
        roles = set(n.get("roles") or [])
        if not {"serving", "training"} <= roles:
            continue
        if nodes is not None and host not in nodes:
            continue
        if cls not in profiles:
            continue
        data = load_class(cls)
        if data["chi0"] is not None:
            excluded[host] = f"class {cls} incompatible (chi=0) for {model}/{precision}: {data['chi0']}"
            continue

        cs = cache_state.get(host, "warm") if isinstance(cache_state, dict) else cache_state
        node_rows = [r for r in data["rs_rows"] if r.get("node") == host and r.get("cache_state") == cs]
        if node_rows:
            used = node_rows
        else:
            used = [r for r in data["rs_rows"] if r.get("cache_state") == cs]
            if not used:
                raise ValueError(f"class {cls}: no concurrency-1 {cs} readiness rows for {host}")
            fallbacks.setdefault(host, []).append(f"readiness: no {cs} rows for node, used class {cls} rows ({len(used)})")
        st = stages(used, f"{host} ({cs})")

        node_cap = [r for r in data["cap_rows"] if r.get("node") == host]
        mu_node = _median_of(node_cap, "mu_at_slo_rps")
        mu = mu_node if mu_node is not None else data["mu_class"]
        if mu_node is None:
            fallbacks.setdefault(host, []).append(f"mu: no rows for node, used class {cls} median")

        if data["v_note"]:
            fallbacks.setdefault(host, []).append(data["v_note"])

        sources[host] = {"readiness_rows": len(used),
                         "capacity_rows": len(node_cap) if node_cap else len(data["cap_rows"])}
        cands.append(Candidate(node=host, gpu_class=cls, model=model, precision=precision,
                               mu=mu, v=data["v"], p=st["p"], b=st["b"], w=st["w"],
                               s_lo=float(protect.get(host, 0.0)),
                               s_hi=float(expiry.get(host, math.inf)), cache_state=cs))

    cands.sort(key=lambda c: c.node)
    meta = {"profiles": profiles, "workload_id": workload, "model": model, "precision": precision,
            "runtime": runtime, "train_batch": train_batch,
            "stat": stat, "cache_state": cache_state, "time_factor": time_factor,
            "excluded": excluded, "fallbacks": fallbacks, "sources": sources}
    return Problem(candidates=tuple(cands), demand=demand, deadline=deadline,
                   horizon=horizon, meta=meta)
