"""CLI: build a Problem from measured profiles, run policies, write C8 plans.

  python -m planner --policy all --profiles profiles/H profiles/M --workload w1 \
      --deadline 120 --target-rps 2.3 --out plans/

`--policy all` gives every policy the same NN, so one invocation = one comparable set.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import re
import sys

import yaml

from .loader import load_problem
from .plan import predict, to_c8
from .policies import POLICIES


def _pairs(items: list[str], cast=float) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected node=value, got {it!r}")
        out[k] = cast(v)
    return out


def _next_nn(out: str, date: str) -> int:
    used = [int(m.group(1)) for f in os.listdir(out)
            if (m := re.fullmatch(rf"[a-z-]+-{date}-(\d+)\.json", f))]
    return max(used, default=0) + 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m planner", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="all", help=f"one of {sorted(POLICIES)} or 'all'")
    ap.add_argument("--profiles", nargs="+", required=True, help="class dirs, e.g. profiles/H profiles/M")
    ap.add_argument("--inventory", default=os.environ.get("INVENTORY", "gpu-inventory.yaml"))
    ap.add_argument("--model", help="models.serving name (default: serving[0] of the inventory)")
    ap.add_argument("--precision", help="default: the model's inventory precision")
    ap.add_argument("--workload", help="default: the model's inventory workload")
    ap.add_argument("--runtime", help="default: the model's inventory runtime; filters C3 rows")
    ap.add_argument("--train-batch", type=int,
                    help="default: models.training[0].batch_size; filters C3 and C6 rows")
    ap.add_argument("--deadline", type=float, required=True, help="d_t, s after t0")
    ap.add_argument("--horizon", type=float, help="H (default 2 x deadline)")
    ap.add_argument("--target-rps", type=float, required=True, help="d-bar, extra capacity needed")
    ap.add_argument("--stat", default="median", help="median | max | pNN for p/b/w samples")
    ap.add_argument("--cache-state", nargs="+", default=["warm"],
                    help="'warm', 'cold', or node=warm|cold pairs")
    ap.add_argument("--time-factor", type=float, default=1.0, help="scale p, b, w together")
    ap.add_argument("--b-scale", type=float, default=1.0,
                    help="scale shared staging b only (synthetic coupling sensitivity)")
    ap.add_argument("--handover", type=float, default=0.0,
                    help="h, s between one unit's staging end and the next's start under the "
                         "executor's staging lock (0 = paper model)")
    ap.add_argument("--protect", nargs="*", default=[], help="node=s_lo (earliest legal stop)")
    ap.add_argument("--expiry", nargs="*", default=[], help="node=s_hi (latest stop)")
    ap.add_argument("--nodes", nargs="*", help="restrict candidates to these hostnames")
    ap.add_argument("--beam-width", type=int, default=32)
    ap.add_argument("--out", default="plans")
    a = ap.parse_args(argv)

    with open(a.inventory) as f:
        inv_doc = yaml.safe_load(f)
    serving = inv_doc["models"]["serving"]
    a.model = a.model or serving[0]["name"]
    m = next((x for x in serving if x["name"] == a.model), None)
    if m is None:
        ap.error(f"--model {a.model!r} is not in models.serving")
    a.precision = a.precision or m.get("precision", "fp32")
    a.workload = a.workload or m.get("workload", "w1")
    a.runtime = a.runtime or m.get("runtime", "transformers")
    if a.train_batch is None:
        a.train_batch = int(inv_doc["models"]["training"][0].get("batch_size", 4))

    names = sorted(POLICIES) if a.policy == "all" else [a.policy]
    if any(n not in POLICIES for n in names):
        ap.error(f"unknown policy {a.policy!r}")
    cs = a.cache_state[0] if a.cache_state in (["warm"], ["cold"]) else _pairs(a.cache_state, str)

    pr = load_problem(a.profiles, inventory=a.inventory, model=a.model, precision=a.precision,
                      workload=a.workload, demand=a.target_rps, deadline=a.deadline,
                      horizon=a.horizon, stat=a.stat, cache_state=cs, time_factor=a.time_factor,
                      protect=_pairs(a.protect), expiry=_pairs(a.expiry), nodes=a.nodes,
                      runtime=a.runtime, train_batch=a.train_batch)
    if a.handover:
        pr = dataclasses.replace(pr, handover=a.handover)
    if a.b_scale != 1.0:
        pr = dataclasses.replace(pr, candidates=tuple(
            dataclasses.replace(c, b=c.b * a.b_scale) for c in pr.candidates))
    if not pr.candidates:
        raise SystemExit("no candidates after loading profiles")

    inv = os.path.relpath(a.inventory) if os.path.abspath(a.inventory).startswith(os.getcwd()) else a.inventory
    inputs = {"profiles": a.profiles, "inventory": inv, "model": a.model,
              "precision": a.precision, "runtime": a.runtime, "train_batch": a.train_batch, "workload_id": a.workload, "deadline_s": a.deadline,
              "horizon_s": pr.horizon, "target_capacity_rps": a.target_rps, "stat": a.stat,
              "cache_state": cs, "time_factor": a.time_factor, "b_scale": a.b_scale,
              "handover_s": a.handover,
              "protect": _pairs(a.protect), "expiry": _pairs(a.expiry), "beam_width": a.beam_width,
              "loader": {k: pr.meta.get(k) for k in ("excluded", "fallbacks", "sources")}}

    os.makedirs(a.out, exist_ok=True)
    date = dt.date.today().strftime("%Y%m%d")
    nn = _next_nn(a.out, date)
    print(f"{'policy':<14}{'feasible':<10}{'order':<40}{'hit(ser/par)':<14}{'deficit%':>9}{'U%':>9}")
    for name in names:
        fn = POLICIES[name]
        plan = fn(pr, a.beam_width) if name in ("ragl", "ragl-blind") else fn(pr)
        pid = f"{name}-{date}-{nn:02d}"
        doc = to_c8(pr, plan, pid, inputs)
        with open(os.path.join(a.out, pid + ".json"), "w") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        ps, pp = doc["predicted"], doc["predicted_parallel_staging"]
        order = ",".join(n.rsplit("-", 1)[-1] for n in plan.staging_order)
        feas = "yes" if plan.feasible else f"no->{plan.fallback}"
        print(f"{name:<14}{feas:<10}{order:<40}{str(ps['capacity_hit'])[0]}/{str(pp['capacity_hit'])[0]:<12}"
              f"{ps['capacity_deficit_area']:>9.2f}{ps['retained_work_pct']:>9.2f}")
    print(f"wrote {len(names)} plan(s) to {a.out}/ (NN={nn:02d})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
