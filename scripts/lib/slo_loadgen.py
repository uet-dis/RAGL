#!/usr/bin/env python3
"""slo_loadgen.py — open-loop Poisson streaming load for phase3-slo.sh.

Two request APIs, chosen by the workload's `api` field:
  - (absent)             app.py POST /generate_stream, NDJSON one line per token (w1).
  - openai-completions   vLLM POST /v1/completions, stream=true, SSE one chunk per token
                         (w2, P0.4 revision). The served model name comes in the workload
                         JSON as `served_model` (phase3-slo.sh sets it to the ISVC name).

Runs ON the GPU node (phase3-slo.sh pipes it through node_ssh_stdin), because the ISVC's
ClusterIP is not reachable from the operator machine (bug #13). Stdlib only: the GPU hosts
have python3 but no pip packages.

    python3 - URL WORKLOAD_B64 LAMBDA_RPS             # one probe, JSONL per request on stdout
    python3 - URL WORKLOAD_B64 0 --warmup N           # N sequential requests, all must succeed

WORKLOAD_B64 = base64 of the workload descriptor as JSON (survives the remote shell).

Open loop: request k is sent at its scheduled Poisson arrival time whether or not earlier
requests have returned, so server overload shows up as queueing instead of the client
slowing down (coordinated omission). TTFT is measured from the *scheduled* time, so a late
sender thread cannot hide delay either. Every request produces one row, failures included.
"""
import base64
import http.client
import json
import random
import sys
import threading
import time
import urllib.parse

# Fixed vocabulary for prompts. Changing it changes every workload: don't.
VOCAB = (
    "the of and to in is that for it as was with be by on not he this are or his from at "
    "which but have an they you were had her all she there would their we him been has when "
    "who will more no if out so said what up its about into than them can only other new "
    "some could time these two may then do first any my now such like our over man me even "
    "most made after also did many before must through back years where much your way well "
    "down should because each just those people how too little state good very make world "
    "still own see men work long get here between both life being under never day same "
    "another know while last might us great old year off come since against go came right "
    "used take three system model training readiness capacity request latency token cluster"
).split()


def build_requests(workload, lam, duration):
    """Deterministic (arrival_s, words) list. Prompts depend only on the seed, arrival times
    on (seed, λ): every λ probe replays the same prompt sequence at a different rate."""
    seed = workload["seed"]
    # arrival.seed (phase3-slo.sh --arrival-seed) changes the arrival times, not the prompts
    arrival_seed = workload.get("arrival", {}).get("seed", seed)
    prompt_rng = random.Random(f"{seed}-prompts")
    arrival_rng = random.Random(f"{arrival_seed}-arrivals-{lam:.4f}")
    mix = workload["prompt"]["mix"]
    lengths, weights = [m["words"] for m in mix], [m["weight"] for m in mix]
    out, t = [], 0.0
    while True:
        t += arrival_rng.expovariate(lam)
        if t >= duration:
            return out
        n = prompt_rng.choices(lengths, weights)[0]
        out.append((t, " ".join(prompt_rng.choice(VOCAB) for _ in range(n))))


def request_body(workload, text):
    """(path, JSON body) for one streaming request in the workload's API."""
    out = workload["output"]
    if workload.get("api") == "openai-completions":
        return "/v1/completions", json.dumps({
            "model": workload["served_model"], "prompt": text,
            "max_tokens": out["max_new_tokens"], "temperature": 0,
            # min_new_tokens == max_new_tokens → fixed length: don't stop at EOS
            "ignore_eos": out.get("min_new_tokens", 0) >= out["max_new_tokens"],
            "stream": True, "stream_options": {"include_usage": True}})
    return "/generate_stream", json.dumps({"text": text, "max_new_tokens": out["max_new_tokens"],
                                           "min_new_tokens": out.get("min_new_tokens", 0)})


def parse_line(api, line):
    """One stream line → ("token"|"done"|"error"|"skip", payload)."""
    if api != "openai-completions":
        msg = json.loads(line)
        if "error" in msg:
            return "error", str(msg["error"])
        if msg.get("done"):
            return "done", {"prompt_tokens": msg.get("prompt_tokens"),
                            "queue_ms": msg.get("queue_ms")}
        return ("token", None) if "token" in msg else ("skip", None)
    line = line.strip()
    if not line.startswith(b"data:"):
        return "skip", None                      # SSE blank separators / comments
    data = line[5:].strip()
    if data == b"[DONE]":
        return "done", {}
    msg = json.loads(data)
    if "error" in msg:
        return "error", json.dumps(msg["error"])
    if msg.get("choices"):
        return "token", None
    if msg.get("usage"):                         # final usage chunk (include_usage)
        u = msg["usage"]
        return "usage", {"prompt_tokens": u.get("prompt_tokens"),
                         "completion_tokens": u.get("completion_tokens")}
    return "skip", None


def one_request(url, workload, text, t0_ns, timeout_s):
    """POST one streaming request. Returns a row dict; times relative to t0_ns (scheduled).
    e2e_ms = scheduled arrival → end of stream (successful requests only)."""
    api = workload.get("api")
    path, body = request_body(workload, text)
    row = {"result": "timeout", "status": 0, "ttft_ms": None, "itl_ms": [], "n_tokens": 0}
    sent_ns = time.perf_counter_ns()
    row["send_lag_ms"] = (sent_ns - t0_ns) / 1e6
    deadline = t0_ns + int(timeout_s * 1e9)
    conn = None
    try:
        conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout_s)
        conn.request("POST", path, body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        row["status"] = resp.status
        if resp.status != 200:
            row["result"] = {429: "rejection", 503: "unavailable"}.get(
                resp.status, f"error_{resp.status}")
            resp.read()
            return row
        last = None
        while True:
            line = resp.readline()
            now = time.perf_counter_ns()
            if now > deadline:
                row["result"] = "timeout"
                return row
            if not line:
                row["result"] = "truncated"   # stream closed without a done line
                return row
            kind, payload = parse_line(api, line)
            if kind == "error":
                row["result"] = "server_error"
                row["error"] = payload[:200]
                return row
            if kind == "usage":
                row.update(payload)
                continue
            if kind == "done":
                row.update(result="success", e2e_ms=round((now - t0_ns) / 1e6, 3),
                           **{k: v for k, v in payload.items() if v is not None})
                return row
            if kind == "token":
                if last is None:
                    row["ttft_ms"] = (now - t0_ns) / 1e6
                else:
                    row["itl_ms"].append(round((now - last) / 1e6, 3))
                last = now
                row["n_tokens"] += 1
    except (TimeoutError, OSError):
        row["result"] = "timeout" if time.perf_counter_ns() >= deadline else "conn_error"
        return row
    except Exception as exc:  # noqa: BLE001 — any client-side failure is still a row
        row["result"] = "client_error"
        row["error"] = repr(exc)[:200]
        return row
    finally:
        if conn is not None:
            conn.close()


def main():
    url = urllib.parse.urlparse(sys.argv[1])
    workload = json.loads(base64.b64decode(sys.argv[2]))
    lam = float(sys.argv[3])
    timeout_s = workload["slo"]["request_timeout_s"]

    if "--warmup" in sys.argv:
        n = int(sys.argv[sys.argv.index("--warmup") + 1])
        for i in range(n):
            row = one_request(url, workload, "the model is warming up", time.perf_counter_ns(),
                              timeout_s)
            if row["result"] != "success":
                print(f"warm-up request {i} failed: {row}", file=sys.stderr)
                sys.exit(1)
        return

    duration = workload["sweep"]["duration_s"]
    reqs = build_requests(workload, lam, duration)
    rows, lock, threads = [], threading.Lock(), []
    start = time.perf_counter_ns() + 200_000_000   # 200 ms to get the scheduler going

    def fire(i, arrival_s, text):
        t0 = start + int(arrival_s * 1e9)
        row = one_request(url, workload, text, t0, timeout_s)
        row.update(id=i, arrival_s=round(arrival_s, 4), prompt_words=len(text.split()))
        with lock:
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

    with lock:
        done = {r["id"] for r in rows}
        # A thread still stuck past its own timeout is a timeout, not a missing row.
        for i, (arrival_s, text) in enumerate(reqs):
            if i not in done:
                rows.append({"id": i, "arrival_s": round(arrival_s, 4), "result": "timeout",
                             "status": 0, "ttft_ms": None, "itl_ms": [], "n_tokens": 0,
                             "prompt_words": len(text.split())})
        for r in sorted(rows, key=lambda r: r["id"]):
            print(json.dumps(r))


if __name__ == "__main__":
    main()
