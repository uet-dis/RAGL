#!/usr/bin/env python3
"""live_batch.py — run a T10 spec (runs/<id>/spec.json) through live_run.py, resumably.

    python3 scripts/live_batch.py runs/p06/spec.json --out results/P0.6-revision/runs [--max-runs N]

Walks spec["order"] (randomized, interleaved policies). A (cell, plan_key, rep) that already
has a valid run is skipped, so the batch can be restarted at any point. Before each run:
every inventory node Ready, no ISVC in the namespace, no lease on the plan's nodes or the
load node. An infrastructure abort (executor failed before t0) is retried once; two aborts in
a row, or a node that is not Ready, stop the batch. Runs that got past t0 always count.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
CONTEXT, NAMESPACE = "serving-cluster", "ragl"


def kubectl(*args):
    return subprocess.run(["kubectl", f"--context={CONTEXT}", "--request-timeout=15s", *args],
                          capture_output=True, text=True)


def preflight(nodes):
    r = kubectl("get", "nodes", "-o", "json")
    if r.returncode != 0:
        return f"kubectl get nodes: {r.stderr.strip()}"
    for item in json.loads(r.stdout)["items"]:
        name = item["metadata"]["name"]
        ready = next((c["status"] for c in item["status"]["conditions"] if c["type"] == "Ready"), "?")
        if ready != "True":
            return f"node {name} not Ready"
        lease = item["metadata"].get("labels", {}).get("ragl.io/lease")
        if name in nodes and lease:
            return f"node {name} leased by {lease}"
        if name in nodes and item["spec"].get("unschedulable"):
            return f"node {name} cordoned"
    r = kubectl("get", "isvc", "-n", NAMESPACE, "-o", "name")
    if r.returncode != 0 or r.stdout.strip():
        return f"ISVCs still present: {r.stdout.strip() or r.stderr.strip()}"
    return None


def done_runs(out):
    done = set()
    for p in Path(out).glob("*/*/rep*-*/run.json"):
        run = json.loads(p.read_text())
        if run.get("valid") and (p.parent / "metrics.json").exists():
            done.add((run["cell"], run["plan_key"], run["rep"]))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--entries", type=int, nargs="*", help="only these spec entry indices")
    ap.add_argument("--max-rep", type=int, default=None,
                    help="only reps 1..N of each plan (e.g. 3 for a first complete table)")
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    done = done_runs(a.out)
    todo = [o for o in spec["order"]
            if (a.entries is None or o["entry"] in a.entries)
            and (a.max_rep is None or o["rep"] <= a.max_rep)
            and (spec["entries"][o["entry"]]["cell"], spec["entries"][o["entry"]]["plan_key"], o["rep"]) not in done]
    if a.max_runs is not None:
        todo = todo[:a.max_runs]
    print(f"{len(done)} valid runs already, {len(todo)} to go (~{len(todo) * 12} min)", flush=True)
    aborts = 0
    for k, o in enumerate(todo, 1):
        e = spec["entries"][o["entry"]]
        plan = json.loads((EXP / e["plan"]).read_text())
        nodes = [c["node"] for c in plan["candidates"]] + [e["load_node"]]
        for attempt in (1, 2):
            for _ in range(12):          # cleanup of the previous run may still be settling
                why = preflight(nodes)
                if why is None or "not Ready" in why:
                    break
                time.sleep(10)
            if why:
                print(f"STOP: preflight: {why}", flush=True)
                return 1
            print(f"[{k}/{len(todo)}] {e['cell']} {','.join(e['policies'])} rep {o['rep']} "
                  f"(attempt {attempt})", flush=True)
            rc = subprocess.run([sys.executable, str(EXP / "scripts" / "live_run.py"),
                                 "--plan", str(EXP / e["plan"]), "--cell", e["cell"],
                                 "--plan-key", e["plan_key"], "--policies", ",".join(e["policies"]),
                                 "--rep", str(o["rep"]), "--lambda", str(e["lambda_rps"]),
                                 "--load-node", e["load_node"], "--out", a.out], cwd=EXP).returncode
            if rc == 0:
                aborts = 0
                break
            aborts += 1
            print(f"run invalid (exit {rc}); aborts in a row: {aborts}", flush=True)
            if aborts >= 2:
                print("STOP: two invalid runs in a row", flush=True)
                return 1
    print("batch done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
