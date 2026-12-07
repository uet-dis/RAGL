#!/usr/bin/env python3
"""live_run.py — one T10 live run: execute a plan (T09) under the matched-SLO request load.

    python3 scripts/live_run.py --plan runs/p06/plans/X.json --cell HM-0.30 --plan-key K \\
        --policies ragl,serverlessllm --rep 1 --lambda 17.7 --load-node serving-worker-gpu-2 \\
        --out results/P0.6-revision/runs

1. Ships pool_loadgen.py + slo_loadgen.py to the load node (a GPU node outside the setting).
2. Starts the executor with --serve-until horizon and a known run id; waits for its t0 file.
3. Starts the load generator over ssh right after t0; it waits. PINGs over the same session
   give the RTT; GO is sent at t0 + d_t - RTT/2 on the operator clock (the executor's clock),
   so Poisson w2 arrivals (seed 1000 + rep) cover [d_t, H]. The load node's own clock is not
   used: GPU host clocks are seconds off and drift (smoke run 2026-10-20).
4. Looks up each recalled ISVC's ClusterIP as soon as the ISVC exists, then watches the node's
   C7 log (logs/<op_id>.jsonl). When warmup_complete appears (T_ready = f + w) it adds the
   replica to the router at once.
5. Writes RUN_DIR/{run.json, requests.jsonl, loadgen.err, executor.log, summary.json,
   metrics.json}. A run whose executor fails before t0 is invalid (infrastructure abort, to
   be repeated); after t0 every outcome counts, failures included.
"""
import argparse
import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parent.parent
LIB = EXP / "scripts" / "lib"
sys.path.insert(0, str(LIB))
import live_metrics  # noqa: E402

CONTEXT, NAMESPACE = "serving-cluster", "ragl"
REMOTE_DIR = "/tmp/ragl-live"
SERVE_GRACE_S = 35          # request timeout 30 s + margin: in-flight requests at H finish
T0_TIMEOUT_S = 1200         # steady state on every candidate (trainer start-up)


def sh_ssh(fn, node, *args, **kw):
    """Run a lib/ssh.sh function (node_ssh, node_ssh_stdin, node_scp) with argv passthrough."""
    cmd = ["bash", "-c", f'source "{LIB}/ssh.sh" && {fn} "$@"', "ssh", node, *args]
    return cmd if kw.get("argv_only") else subprocess.run(cmd, capture_output=True, text=True,
                                                         timeout=kw.get("timeout", 60))


def kubectl(*args):
    for attempt in range(3):
        r = subprocess.run(["kubectl", f"--context={CONTEXT}", "--request-timeout=15s", *args],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
        time.sleep(2)
    raise RuntimeError(f"kubectl {' '.join(args)}: {r.stderr.strip()}")


def svc_ip(isvc):
    return kubectl("get", "svc", "-n", NAMESPACE, "-l", f"serving.kserve.io/inferenceservice={isvc}",
                   "-o", "jsonpath={.items[0].spec.clusterIP}").strip()


def stages(log_path):
    """{stage: timestamp_ns} recorded so far in a C7 log."""
    out = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if "stage" in rec:
                out[rec["stage"]] = rec.get("timestamp_ns")
    return out


# kube-API transport failures on the operator → API path (Cloudflare tunnel, bug #34 class).
# A phase2 that *exited* with one of these failed for a reason outside the system under test.
INFRA_ERRORS = ("Cloudflare Tunnel error", "client rate limiter Wait returned an error",
                "Unable to connect to the server", "TLS handshake timeout", "i/o timeout")


def infra_failure(summary, logs_dir):
    """First recalled node whose phase2 exited non-zero with a kube-API transport error, or None."""
    for n, x in summary["nodes"].items():
        if not x.get("error"):
            continue
        p = logs_dir / f"{x['op_id']}.exec.log"
        text = p.read_text(errors="replace") if p.exists() else ""
        if any(e in text for e in INFRA_ERRORS) and "ERROR:" in text:
            return n
    return None


def handoff_failure(summary, logs_dir):
    """(node, last ERROR line) for the first recalled node whose phase2 failed, or None. A plan
    cannot make a handoff fail, so any failure is infrastructure (bug #42: a storage-initializer
    wait timed out although the pod had completed)."""
    for n, x in summary["nodes"].items():
        if not (x.get("recalled") and x.get("error")):
            continue
        p = logs_dir / f"{x['op_id']}.exec.log"
        errs = [l for l in (p.read_text(errors="replace").splitlines() if p.exists() else [])
                if l.startswith("ERROR:")]
        return n, (errs[-1] if errs else str(x["error"]))[:200]
    return None


def cold_image_pull(summary, logs_dir, min_s=30.0):
    """(node, image, seconds) for the first recalled node whose handoff pulled an image for
    longer than min_s, or None. The plans assume warm images (P0.2); a cold pull means the
    host evicted it (bug #41: kubelet image GC above 85 % disk) — infrastructure, not policy."""
    for n, x in summary["nodes"].items():
        if not x.get("recalled"):
            continue
        p = logs_dir / f"{x['op_id']}.jsonl"
        for line in (p.read_text().splitlines() if p.exists() else []):
            e = json.loads(line) if line.strip() else {}
            if e.get("stage") != "runtime_init_complete":
                continue
            for pull in e.get("metadata", {}).get("image_pulls", []):
                if pull.get("pulled_s", 0) > min_s:
                    return n, pull["image"], pull["pulled_s"]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--plan-key", required=True)
    ap.add_argument("--policies", required=True, help="comma list: every policy with this plan")
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--lambda", dest="lam", type=float, required=True, help="λ_d (rps) from d_t to H")
    ap.add_argument("--load-node", required=True)
    ap.add_argument("--workload", default=str(EXP / "workloads" / "w2.yaml"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    plan_path = Path(a.plan).resolve()
    plan = json.loads(plan_path.read_text())
    inp = plan["inputs"]
    d_t, H = float(inp["deadline_s"]), float(inp["horizon_s"])
    if a.load_node in plan["recall_set"] or a.load_node in [c["node"] for c in plan["candidates"]]:
        sys.exit(f"load node {a.load_node} is a candidate of the plan")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_dir = Path(a.out) / a.cell / a.plan_key / f"rep{a.rep}-{run_id}"
    run_dir.mkdir(parents=True)
    log_f = open(run_dir / "live_run.log", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    wl = yaml.safe_load(open(a.workload))
    wl.setdefault("arrival", {})["seed"] = 1000 + a.rep
    wl_b64 = base64.b64encode(json.dumps(wl).encode()).decode()
    run = {"run_id": run_id, "cell": a.cell, "plan_key": a.plan_key, "policies": a.policies.split(","),
           "rep": a.rep, "plan_path": str(plan_path), "plan_id": plan["plan_id"],
           "lambda_rps": a.lam, "load_node": a.load_node, "workload": wl,
           "deadline_s": d_t, "horizon_s": H, "valid": False, "replica_added": {}}

    def save():
        (run_dir / "run.json").write_text(json.dumps(run, indent=1) + "\n")

    save()
    log(f"run {run_dir}")
    r = sh_ssh("node_ssh", a.load_node, f"mkdir -p {REMOTE_DIR}")
    for f in ("pool_loadgen.py", "slo_loadgen.py"):
        r = sh_ssh("node_scp", a.load_node, str(LIB / f), f":{REMOTE_DIR}/{f}")
        if r.returncode != 0:
            run["invalid_reason"] = f"scp {f}: {r.stderr.strip()}"
            save()
            return 2

    ex_cmd = [sys.executable, "-m", "executor", str(plan_path), "--serve-until", "horizon",
              "--serve-grace", str(SERVE_GRACE_S), "--run-id", run_id]
    log(" ".join(ex_cmd))
    ex = subprocess.Popen(ex_cmd, cwd=EXP, stdout=open(run_dir / "executor.log", "w"),
                          stderr=subprocess.STDOUT)
    lg = None

    def stop(signum, frame):
        log(f"signal {signum}: stopping executor (it cleans up) and load generator")
        if lg and lg.poll() is None:
            lg.terminate()
        if ex.poll() is None:
            ex.send_signal(signal.SIGTERM)
            ex.wait(timeout=180)
        sys.exit(130)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    ex_dir = EXP / "results" / "executor" / plan["plan_id"] / run_id
    end = time.time() + T0_TIMEOUT_S
    while not (ex_dir / "t0").exists():
        if ex.poll() is not None or time.time() > end:
            if ex.poll() is None:
                ex.send_signal(signal.SIGTERM)
                ex.wait(timeout=180)
            run["invalid_reason"] = f"executor ended before t0 (exit {ex.returncode})"
            save()
            log(run["invalid_reason"])
            return 2
        time.sleep(0.5)
    t0 = float((ex_dir / "t0").read_text())
    run.update(t0_epoch=t0, valid=True)
    save()
    log(f"t0 {t0:.3f}")

    # low priority on cores 8-11: the master load node also runs the control plane (12 cores)
    lg_cmd = sh_ssh("node_ssh_stdin", a.load_node, "nice", "-n", "10", "taskset", "-c", "8-11",
                    "python3", f"{REMOTE_DIR}/pool_loadgen.py",
                    wl_b64, str(a.lam), str(H - d_t), argv_only=True)
    lg = subprocess.Popen(lg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          stdout=open(run_dir / "requests.jsonl", "w"))
    pongs, wlock = {}, threading.Lock()

    def read_err():
        with open(run_dir / "loadgen.err", "w") as f:
            for line in lg.stderr:
                f.write(line)
                f.flush()
                if line.startswith("event ") and '"pong"' in line:
                    pongs[json.loads(line[6:])["n"]] = time.time()

    threading.Thread(target=read_err, daemon=True).start()

    def send(line):
        with wlock:
            lg.stdin.write(line + "\n")
            lg.stdin.flush()

    rtts = []
    for i in range(5):
        sent = time.time()
        send(f"PING {i}")
        while str(i) not in pongs and time.time() - sent < 30 and lg.poll() is None:
            time.sleep(0.005)
        if str(i) in pongs:
            rtts.append(pongs[str(i)] - sent)
    if not rtts:
        run.update(valid=False, invalid_reason="load generator answered no PING")
        save()
        lg.terminate()
        ex.send_signal(signal.SIGTERM)
        ex.wait(timeout=180)
        return 2
    rtt = min(rtts)
    go_at = t0 + d_t - rtt / 2

    def go():
        while time.time() < go_at - 0.05:
            time.sleep(0.02)
        while time.time() < go_at:
            pass
        send("GO")
        run["go_sent_s"] = round(time.time() - t0, 4)

    threading.Thread(target=go, daemon=True).start()
    run.update(control_rtt_s=round(rtt, 4), control_rtts_s=[round(x, 4) for x in rtts])
    save()
    log(f"control RTT {rtt * 1000:.0f} ms (min of {len(rtts)}); GO at t0+{go_at - t0:.3f}s")

    pending, urls = {}, {}
    for n in plan["recall_set"]:
        short = n.replace("serving-worker-", "")
        pending[n] = (EXP / "logs" / f"{plan['plan_id']}-{run_id}__{short}.jsonl",
                      f"ragl-{plan['model_per_node'][n]}-{plan['policy']}-{short}")
    while pending and ex.poll() is None and lg.poll() is None:
        for n, (path, isvc) in list(pending.items()):
            st = stages(path)
            if n not in urls and "isvc_applied" in st:
                try:   # the Service exists from ISVC apply on: resolve it before warm-up ends
                    ip = svc_ip(isvc)
                    if ip:
                        urls[n] = f"http://{ip}:80"
                except RuntimeError as e:
                    log(f"{isvc}: {e} (retrying)")
            ts = st.get("warmup_complete")
            if ts is None:
                continue
            if n not in urls:
                continue
            send(f"ADD {isvc} {urls[n]}")
            now = time.time()
            run["replica_added"][n] = {"isvc": isvc, "url": urls[n],
                                       "warmup_complete_s": round(ts / 1e9 - t0, 3),
                                       "added_s": round(now - t0, 3)}
            save()
            log(f"{n} ready at t0+{ts / 1e9 - t0:.1f}s, routed from t0+{now - t0:.1f}s")
            del pending[n]
        time.sleep(0.2)

    lg_rc = lg.wait(timeout=max(60, t0 + H + SERVE_GRACE_S + 120 - time.time()))
    ex_rc = ex.wait()
    run.update(loadgen_exit=lg_rc, executor_exit=ex_rc, never_ready=sorted(pending))
    if lg_rc != 0:
        run.update(valid=False, invalid_reason=f"load generator exit {lg_rc} (see loadgen.err)")
    if (ex_dir / "summary.json").exists():
        shutil.copy(ex_dir / "summary.json", run_dir / "summary.json")
        bad = infra_failure(json.loads((ex_dir / "summary.json").read_text()), EXP / "logs")
        if bad:
            run.update(valid=False, invalid_reason=f"infra: kube API unreachable from the operator "
                                                    f"({bad} phase2 exited; see its exec log)")
        failed = handoff_failure(json.loads((ex_dir / "summary.json").read_text()), EXP / "logs")
        if failed and run.get("valid", True):
            run.update(valid=False, invalid_reason=f"infra: {failed[0]} handoff failed: {failed[1]}")
        cold = cold_image_pull(json.loads((ex_dir / "summary.json").read_text()), EXP / "logs")
        if cold and run.get("valid", True):
            run.update(valid=False, invalid_reason=f"infra: {cold[0]} pulled {cold[1]} for "
                                                    f"{cold[2]:.0f} s (image evicted, bug #41)")
    else:
        run.update(valid=False, invalid_reason="no executor summary.json")
    save()
    log(f"executor exit {ex_rc}, load generator exit {lg_rc}")
    if run["valid"]:
        m = live_metrics.run_metrics(str(run_dir))
        log(f"SLO {m['slo_attainment']} fail {m['fail_rate']} tts {m['time_to_slo_s']} "
            f"deficit {m['capacity_deficit_area']} U {m['retained_work_pct']} missed {m['deadline_missed_by_s']}")
    return 0 if run["valid"] else 2


if __name__ == "__main__":
    sys.exit(main())
