#!/usr/bin/env python3
"""Run spec for the P0.8 revision (option 1: queue-aware ServerlessLLM-style baseline).

    python3 runs/p08/make_spec.py        # from experiment/, inside shell.nix

Same inputs as P0.6 by construction (todo #8 l.83): each cell's problem is rebuilt from the
candidates, demand, deadline, horizon and handover stored in that cell's P0.6 RAGL plan, so
every policy sees the identical (μ, v, p, b, w, lease bounds, d̄, d_t, h). A
serverlessllm-q plan identical to a P0.6 plan (same order, stops within 1 s) is not re-run;
its P0.6 results are credited to it (listed under "reused"). Arrival seed = 1000 + rep, as in
P0.6, so rep r sees the same request stream as P0.6 rep r.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
sys.path.insert(0, str(EXP))

from planner.model import Candidate, Problem  # noqa: E402
from planner.plan import to_c8  # noqa: E402
from planner.policies import POLICIES  # noqa: E402

CELLS = ("hm030", "hm055", "hm085")
POLICY = "serverlessllm-q"
REPS = 5                      # rev1 (2026-12-02): n = 5, as P0.6 rerun
ORDER_SEED = 20261021
P06 = EXP / "runs" / "p06"


def problem_from(plan: dict) -> Problem:
    i = plan["inputs"]
    inf = float("inf")
    cs = tuple(Candidate(c["node"], c["gpu_class"], i["model"], i["precision"], c["mu"], c["v"],
                         c["p"], c["b"], c["w"], c["s_lo"], inf if c["s_hi"] is None else c["s_hi"],
                         c["cache_state"])
               for c in plan["candidates"])
    return Problem(cs, i["target_capacity_rps"], i["deadline_s"], i["horizon_s"],
                   handover=i["handover_s"])


def key(p: dict):
    return (tuple(p["staging_order"]), tuple(round(p["stop_times_s"][n]) for n in p["staging_order"]))


def main():
    p06 = json.loads((P06 / "spec.json").read_text())
    (HERE / "plans").mkdir(exist_ok=True)
    entries, reused = [], []
    for cell in CELLS:
        src = json.loads((P06 / "plans" / f"p06-{cell}-ragl.json").read_text())
        pr = problem_from(src)
        plan = POLICIES[POLICY](pr)
        doc = to_c8(pr, plan, f"p08-{cell}-{POLICY}",
                    dict(src["inputs"], beam_width=None, derived_from=f"runs/p06/plans/p06-{cell}-ragl.json"))
        same = [e for e in p06["entries"] if e["cell"] == cell
                and key(json.loads((EXP / e["plan"]).read_text())) == key(doc)]
        if same:
            reused.append({"cell": cell, "policy": POLICY, "same_as": same[0]["plan"],
                           "p06_policies": same[0]["policies"]})
            continue
        path = HERE / "plans" / f"{doc['plan_id']}.json"
        doc["notes"] = {"p08": {"cell": cell, "same_plan_policies": [POLICY]}}
        path.write_text(json.dumps(doc, indent=2) + "\n")
        e06 = next(e for e in p06["entries"] if e["cell"] == cell)
        entries.append({"cell": cell, "plan_key": POLICY, "policies": [POLICY],
                        "plan": str(path.relative_to(EXP)), "lambda_rps": e06["lambda_rps"],
                        "load_node": e06["load_node"], "stat": e06["stat"],
                        "handover_s": e06["handover_s"],
                        "recall": [f"{n[-5:]}@{doc['stop_times_s'][n]:.0f}" for n in doc["staging_order"]],
                        "predicted": {k: doc["predicted"][k] for k in
                                      ("capacity_hit", "capacity_deficit_area", "retained_work_pct")}})
    runs = [{"entry": i, "rep": r} for i in range(len(entries)) for r in range(1, REPS + 1)]
    random.Random(ORDER_SEED).shuffle(runs)
    spec = {"deadline_s": p06["deadline_s"], "horizon_s": p06["horizon_s"], "reps": REPS,
            "order_seed": ORDER_SEED, "entries": entries, "reused": reused, "order": runs}
    (HERE / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    for r in reused:
        print(f"   {r['cell']:<6} {POLICY} = {','.join(r['p06_policies'])} (P0.6 plan reused)")
    for i, e in enumerate(entries):
        print(f"{i:2d} {e['cell']:<6} {POLICY} λ={e['lambda_rps']:<5} {' '.join(e['recall']):<24} "
              f"pred hit={e['predicted']['capacity_hit']} U={e['predicted']['retained_work_pct']:.1f}")
    print(f"{len(entries)} new plans, {len(runs)} runs")


if __name__ == "__main__":
    main()
