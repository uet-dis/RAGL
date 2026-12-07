#!/usr/bin/env python3
"""Run spec for the P0.6 revision live runs (results/P0.6-revision/README.md, "Run decisions").

    python3 runs/p06/make_spec.py        # from experiment/, inside shell.nix

Writes runs/p06/plans/<plan_id>.json and runs/p06/spec.json. Plans: p90 profiles + modeled
staging-lock handover h for every policy; one sensitivity cell with the paper's model
(median, h = 0) for RAGL only. Identical plans (same staging order, stops within 1 s) are run
once and reported under every policy that produced them.
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
D_T, HORIZON = 400, 600
HANDOVER = 6.74      # p90 of the 30 lock gaps in profiles/*/concurrency-*-lock (README)
FRACS = (0.30, 0.55, 0.85)
REPS = 5
POLICIES = ("ragl", "ragl-blind", "startup", "capfirst", "serverlessllm")
SETTINGS = {
    # setting: (candidate nodes, pool mu (w2, rps), load-generator node outside the setting)
    "hm": (["serving-worker-gpu-1", "serving-worker-gpu-3"], 59.0, "serving-worker-gpu-2"),
    "hh": (["serving-worker-gpu-1", "serving-worker-gpu-2"], 76.0, "serving-worker-gpu-3"),
}
ORDER_SEED = 20261020


def plan_cell(cell, nodes, dbar, stat, handover, policies):
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-m", "planner", "--profiles", "profiles/H", "profiles/M",
               "--deadline", str(D_T), "--horizon", str(HORIZON), "--target-rps", str(dbar),
               "--stat", stat, "--handover", str(handover), "--nodes", *nodes, "--out", tmp]
        if len(policies) == 1:
            cmd += ["--policy", policies[0]]
        subprocess.run(cmd, cwd=EXP, check=True, capture_output=True)
        out = {}
        for f in Path(tmp).glob("*.json"):
            p = json.loads(f.read_text())
            if p["policy"] in policies:
                out[p["policy"]] = p
        return out


def main():
    (HERE / "plans").mkdir(exist_ok=True)
    entries = []
    cells = [(f"{s}{int(f * 100):03d}", s, f, "p90", HANDOVER, POLICIES)
             for s in SETTINGS for f in FRACS]
    cells.append(("hm085-median", "hm", 0.85, "median", 0.0, ("ragl",)))
    for cell, s, frac, stat, h, pols in cells:
        nodes, pool, load_node = SETTINGS[s]
        dbar = round(frac * pool, 1)
        plans = plan_cell(cell, nodes, dbar, stat, h, pols)
        groups = {}
        for pol in pols:
            p = plans[pol]
            key = (tuple(p["staging_order"]), tuple(round(p["stop_times_s"][n]) for n in p["staging_order"]))
            groups.setdefault(key, []).append(pol)
        for key, group in groups.items():
            lead = group[0]
            p = plans[lead]
            p["plan_id"] = f"p06-{cell}-{lead}"
            p["notes"]["p06"] = {"cell": cell, "same_plan_policies": group}
            path = HERE / "plans" / f"{p['plan_id']}.json"
            path.write_text(json.dumps(p, indent=2) + "\n")
            entries.append({"cell": cell, "plan_key": lead, "policies": group,
                            "plan": str(path.relative_to(EXP)), "lambda_rps": dbar,
                            "load_node": load_node, "stat": stat, "handover_s": h,
                            "recall": [f"{n[-5:]}@{p['stop_times_s'][n]:.0f}" for n in p["staging_order"]],
                            "predicted": {k: p["predicted"][k] for k in
                                          ("capacity_hit", "capacity_deficit_area", "retained_work_pct")}})
    runs = [{"entry": i, "rep": r} for i in range(len(entries)) for r in range(1, REPS + 1)]
    random.Random(ORDER_SEED).shuffle(runs)
    spec = {"deadline_s": D_T, "horizon_s": HORIZON, "reps": REPS, "order_seed": ORDER_SEED,
            "entries": entries, "order": runs}
    (HERE / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    for i, e in enumerate(entries):
        print(f"{i:2d} {e['cell']:<13} {','.join(e['policies']):<32} λ={e['lambda_rps']:<5} "
              f"{' '.join(e['recall']):<28} pred hit={e['predicted']['capacity_hit']} "
              f"U={e['predicted']['retained_work_pct']:.1f}")
    print(f"{len(entries)} plans, {len(runs)} runs")


if __name__ == "__main__":
    main()
