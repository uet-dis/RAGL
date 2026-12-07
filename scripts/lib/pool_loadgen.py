#!/usr/bin/env python3
"""pool_loadgen.py — open-loop w2 load against a changing pool of serving replicas (T10).

The matched-SLO protocol (docs/tasks/T10-live-policy-runs.md): requests arrive as one Poisson
stream from d_t to H; each is routed to the Ready replica with the fewest outstanding requests
(ties: the one sent fewer requests so far). A request that arrives while no replica is Ready
fails at once (result "no_replica") and stays in the denominator. No retries.

Runs ON a GPU node outside the setting (ClusterIPs are not reachable from the operator
machine, bug #13), next to slo_loadgen.py, whose request code it reuses. Stdlib only.

    python3 pool_loadgen.py WORKLOAD_B64 LAMBDA_RPS DURATION_S

Control comes on stdin from the operator-side driver (live_run.py), so every time is on the
operator's clock and this host's clock (seconds off, drifting) never matters:

    PING <n>              answered at once with an "event pong" line (driver measures RTT)
    GO                    arrival 0 is now (the driver sends it at t0 + d_t - RTT/2)
    ADD <name> <url>      name = ISVC name = vLLM served model name
    DEL <name>

One JSONL row per request on stdout (failures included), then exit. Router events
(ADD/DEL with the local epoch) go to stderr as JSON lines prefixed "event ".
"""
import base64
import json
import os
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slo_loadgen import build_requests, one_request  # noqa: E402


class Router:
    """Least-outstanding-requests over the replicas currently in the pool."""

    def __init__(self):
        self.lock = threading.Lock()
        self.replicas = {}            # name -> parsed url
        self.outstanding = {}         # name -> in-flight count
        self.sent = {}                # name -> requests routed so far

    def add(self, name, url):
        with self.lock:
            self.replicas[name] = urllib.parse.urlparse(url)
            self.outstanding.setdefault(name, 0)
            self.sent.setdefault(name, 0)

    def remove(self, name):
        with self.lock:
            self.replicas.pop(name, None)

    def acquire(self):
        """(name, url) of the chosen replica, or None if the pool is empty."""
        with self.lock:
            if not self.replicas:
                return None
            name = min(self.replicas, key=lambda n: (self.outstanding[n], self.sent[n], n))
            self.outstanding[name] += 1
            self.sent[name] += 1
            return name, self.replicas[name]

    def release(self, name):
        with self.lock:
            self.outstanding[name] -= 1


def read_control(router, stream, log, go):
    for line in stream:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "PING" and len(parts) == 2:
            log({"event": "pong", "n": parts[1]})
            continue
        if parts[0] == "GO":
            go.set()
            continue
        if parts[0] == "ADD" and len(parts) == 3:
            router.add(parts[1], parts[2])
        elif parts[0] == "DEL" and len(parts) == 2:
            router.remove(parts[1])
        else:
            log({"event": "bad_control", "line": line.strip()})
            continue
        log({"event": parts[0], "name": parts[1], "epoch": time.time()})


def main():
    workload = json.loads(base64.b64decode(sys.argv[1]))
    lam, duration = float(sys.argv[2]), float(sys.argv[3])
    timeout_s = workload["slo"]["request_timeout_s"]
    reqs = build_requests(workload, lam, duration)
    router = Router()
    out_lock = threading.Lock()

    def log(ev):
        with out_lock:
            print("event " + json.dumps(ev), file=sys.stderr, flush=True)

    go = threading.Event()
    threading.Thread(target=read_control, args=(router, sys.stdin, log, go), daemon=True).start()
    log({"event": "waiting", "requests": len(reqs), "lambda_rps": lam})
    go.wait()
    start = time.perf_counter_ns()
    log({"event": "start", "epoch": time.time()})
    rows, threads = [], []

    def fire(i, arrival_s, text):
        t0 = start + int(arrival_s * 1e9)
        pick = router.acquire()
        if pick is None:
            row = {"result": "no_replica", "status": 0, "ttft_ms": None, "itl_ms": [],
                   "n_tokens": 0, "replica": None, "send_lag_ms": (time.perf_counter_ns() - t0) / 1e6}
        else:
            name, url = pick
            try:
                row = one_request(url, dict(workload, served_model=name), text, t0, timeout_s)
            finally:
                router.release(name)
            row["replica"] = name
        row.update(id=i, arrival_s=round(arrival_s, 4), prompt_words=len(text.split()))
        with out_lock:
            rows.append(row)

    for i, (arrival_s, text) in enumerate(reqs):
        wait = (start + int(arrival_s * 1e9) - time.perf_counter_ns()) / 1e9
        if wait > 0:
            time.sleep(wait)
        th = threading.Thread(target=fire, args=(i, arrival_s, text), daemon=True)
        th.start()
        threads.append(th)
    for th in threads:
        th.join(timeout_s + 5)

    with out_lock:
        done = {r["id"] for r in rows}
        for i, (arrival_s, text) in enumerate(reqs):
            if i not in done:   # stuck past its own timeout: a timeout, not a missing row
                rows.append({"id": i, "arrival_s": round(arrival_s, 4), "result": "timeout",
                             "status": 0, "ttft_ms": None, "itl_ms": [], "n_tokens": 0,
                             "replica": None, "prompt_words": len(text.split())})
        for r in sorted(rows, key=lambda r: r["id"]):
            print(json.dumps(r))
    log({"event": "end", "sent": dict(router.sent)})


if __name__ == "__main__":
    main()
