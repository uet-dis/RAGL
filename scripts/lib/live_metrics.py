#!/usr/bin/env python3
"""live_metrics.py — per-run metrics and the policy table for T10 live runs (P0.6 / todo #4).

    live_metrics.py run RUN_DIR            # writes RUN_DIR/metrics.json, prints one line
    live_metrics.py report RUNS_ROOT       # table over every RUN_DIR/metrics.json below

RUN_DIR (written by live_run.py) holds requests.jsonl (pool_loadgen rows), run.json (spec,
t0, workload, executor result dir) and a copy of the executor's summary.json.

Per run, over requests arriving in [d_t, H] (every failure counts, matched-SLO protocol in
docs/tasks/T10-live-policy-runs.md):
  - slo_attainment: share of requests that succeeded with TTFT <= ttft target and their own
    ITL p95 <= itl target.
  - TTFT / e2e p50/p95/p99 (failures = +inf, reported null), pooled ITL p50/p95/p99,
    goodput (SLO-meeting requests per second), fail rate by kind.
  - windows: the C5 verdict (slo_stats.summarize rules: TTFT p95 with failures = inf, pooled
    ITL p95) per WINDOW_S window from d_t; the last window may be shorter.
    time_to_slo_s = start of the first window from which every later window passes
    (null = never).
  - measured capacity-deficit area (eq:deficit) from the measured ready times and the plan's
    mu, and measured retained work U (C6 v x time trained; SIGTERM recall loses no progress,
    P0.7), both computed exactly like planner/plan.py predict().
Percentiles are nearest-rank (slo_stats.pct). The report gives mean and a percentile
bootstrap 95 % CI over runs (descriptive, n = 5).
"""
import glob
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slo_stats import pct  # noqa: E402

WINDOW_S = 30.0
BOOT = 10000


def _finite(v):
    return None if v is None or (isinstance(v, float) and math.isinf(v)) else v


def window_verdict(rows, slo):
    if not rows:
        return None
    ttft = [r["ttft_ms"] if r["result"] == "success" else math.inf for r in rows]
    itl = [g for r in rows if r["result"] == "success" for g in r["itl_ms"]]
    t95, i95 = pct(ttft, 95), pct(itl, 95)
    return {"n": len(rows), "ttft_p95_ms": _finite(t95), "itl_p95_ms": i95,
            "pass": bool(i95 is not None and t95 <= slo["ttft_p95_ms"] and i95 <= slo["itl_p95_ms"])}


def request_metrics(rows, slo, span_s):
    n = len(rows)
    ok = [r for r in rows if r["result"] == "success"]
    good = [r for r in ok if r["ttft_ms"] is not None and r["ttft_ms"] <= slo["ttft_p95_ms"]
            and (pct(r["itl_ms"], 95) or 0.0) <= slo["itl_p95_ms"]]
    ttft = [r["ttft_ms"] if r["result"] == "success" else math.inf for r in rows]
    e2e = [r.get("e2e_ms") if r["result"] == "success" and r.get("e2e_ms") is not None
           else math.inf for r in rows]
    itl = [g for r in ok for g in r["itl_ms"]]
    out = {
        "n_requests": n, "n_success": len(ok), "n_slo_ok": len(good),
        "slo_attainment": round(len(good) / n, 4) if n else None,
        "fail_rate": round(1 - len(ok) / n, 4) if n else None,
        "fail_kinds": {k: sum(r["result"] == k for r in rows)
                       for k in sorted({r["result"] for r in rows} - {"success"})},
        "goodput_rps": round(len(good) / span_s, 3) if span_s > 0 else None,
        "per_replica": {k: sum(r.get("replica") == k for r in rows)
                        for k in sorted({r.get("replica") for r in rows if r.get("replica")})},
    }
    for name, vals in (("ttft", ttft), ("e2e", e2e), ("itl", itl)):
        for p in (50, 95, 99):
            out[f"{name}_p{p}_ms"] = _finite(pct(vals, p))
    windows, k = [], 0
    while k * WINDOW_S < span_s - 1e-9:
        lo, hi = k * WINDOW_S, min((k + 1) * WINDOW_S, span_s)
        v = window_verdict([r for r in rows if lo <= r["arrival_s"] < hi], slo)
        windows.append({"start_s": lo, "end_s": hi, **(v or {"n": 0, "pass": False})})
        k += 1
    tts = None
    for i in range(len(windows)):
        if all(w["pass"] for w in windows[i:]):
            tts = windows[i]["start_s"]
            break
    out["windows"] = windows
    out["time_to_slo_s"] = tts
    return out


def capacity_metrics(summary, plan):
    """Measured counterpart of planner/plan.py predict(): deficit area and U."""
    cands = {c["node"]: c for c in plan["candidates"]}
    D, d_t, H = summary["target_capacity_rps"], summary["deadline_s"], summary["horizon_s"]
    ready = {n: x["measured_ready_s"] for n, x in summary["nodes"].items()
             if x["recalled"] and x.get("measured_ready_s") is not None}
    events = sorted((max(t, d_t), cands[n]["mu"]) for n, t in ready.items() if t < H)
    area, cap, prev = 0.0, 0.0, d_t
    for t, mu in events:
        area += max(0.0, D - cap) * (t - prev)
        cap, prev = cap + mu, t
    area += max(0.0, D - cap) * (H - prev)
    ref = sum(c["v"] * H for c in cands.values())
    kept = 0.0
    for n, c in cands.items():
        x = summary["nodes"].get(n, {})
        t = x.get("measured_stop_s") if x.get("recalled") else x.get("trained_s")
        kept += c["v"] * min(max(t or 0.0, 0.0), H)
    return {
        "capacity_at_deadline_rps": summary["capacity_at_deadline_rps"],
        "capacity_hit": summary["capacity_at_deadline_rps"] >= D - 1e-9,
        "capacity_deficit_area": round(100.0 * area / (D * (H - d_t)), 4) if D > 0 else 0.0,
        "retained_work_pct": round(100.0 * kept / ref, 4) if ref > 0 else 0.0,
        "ready_s": ready,
        "deadline_missed_by_s": {n: round(t - d_t, 3) for n, t in ready.items() if t > d_t},
    }


def run_metrics(run_dir):
    with open(os.path.join(run_dir, "run.json")) as f:
        run = json.load(f)
    with open(os.path.join(run_dir, "requests.jsonl")) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(run_dir, "summary.json")) as f:
        summary = json.load(f)
    with open(run["plan_path"]) as f:
        plan = json.load(f)
    span = summary["horizon_s"] - summary["deadline_s"]
    out = {"run_id": run["run_id"], "cell": run["cell"], "plan_key": run["plan_key"],
           "policies": run["policies"], "rep": run["rep"], "valid": run.get("valid", True),
           **request_metrics(rows, run["workload"]["slo"], span),
           **capacity_metrics(summary, plan)}
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    return out


def bootstrap_ci(vals, seed=0):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, None
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return m, None, None
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(BOOT))
    return m, means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]


REPORT_KEYS = ("slo_attainment", "ttft_p95_ms", "itl_p95_ms", "e2e_p95_ms", "fail_rate",
               "time_to_slo_s", "capacity_deficit_area", "retained_work_pct")


def report(root, max_rep=None):
    runs = []
    for p in sorted(glob.glob(os.path.join(root, "**", "metrics.json"), recursive=True)):
        with open(p) as f:
            m = json.load(f)
        # run.json is the source of truth for validity: a run can be invalidated after its
        # metrics were computed (bug #41: image eviction found later), metrics.json keeps the old flag
        rj = os.path.join(os.path.dirname(p), "run.json")
        if os.path.exists(rj):
            with open(rj) as f:
                m["valid"] = json.load(f).get("valid", False)
        runs.append(m)
    rows = {}
    for r in runs:
        if not r.get("valid", True):
            continue
        if max_rep is not None and r["rep"] > max_rep:
            continue
        for pol in r["policies"]:
            rows.setdefault((r["cell"], pol), []).append(r)
    table = []
    for (cell, pol), rs in sorted(rows.items()):
        line = {"cell": cell, "policy": pol, "n": len(rs), "plan_key": rs[0]["plan_key"]}
        for k in REPORT_KEYS:
            vals = [r[k] for r in rs]
            # time_to_slo null = never: keep it visible instead of averaging it away
            if k == "time_to_slo_s":
                line["never_slo"] = sum(v is None for v in vals)
            line[k] = bootstrap_ci(vals)
        line["deadline_misses"] = sum(bool(r["deadline_missed_by_s"]) for r in rs)
        table.append(line)
    return table


def fmt_ci(t):
    m, lo, hi = t
    if m is None:
        return "-"
    return f"{m:.3g}" if lo is None else f"{m:.3g} [{lo:.3g}, {hi:.3g}]"


def main():
    cmd, arg = sys.argv[1], sys.argv[2]
    if cmd == "run":
        m = run_metrics(arg)
        print(f"{m['cell']} {'/'.join(m['policies'])} rep {m['rep']}: SLO {m['slo_attainment']:.3f} "
              f"fail {m['fail_rate']:.3f} tts {m['time_to_slo_s']} deficit {m['capacity_deficit_area']} "
              f"U {m['retained_work_pct']} missed {m['deadline_missed_by_s']}")
    elif cmd == "report":
        mr = sys.argv[sys.argv.index("--max-rep") + 1] if "--max-rep" in sys.argv else None
        table = report(arg, int(mr) if mr else None)
        print(json.dumps(table, indent=1) if "--json" in sys.argv else "")
        if "--json" not in sys.argv:
            hdr = ["cell", "policy", "n"] + list(REPORT_KEYS) + ["never_slo", "deadline_misses"]
            print(" | ".join(hdr))
            for line in table:
                print(" | ".join([line["cell"], line["policy"], str(line["n"])]
                                 + [fmt_ci(line[k]) for k in REPORT_KEYS]
                                 + [str(line["never_slo"]), str(line["deadline_misses"])]))
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
