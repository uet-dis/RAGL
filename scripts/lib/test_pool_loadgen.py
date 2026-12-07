"""pool_loadgen.py against two fake vLLM SSE servers on localhost (no cluster)."""
import base64
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pool_loadgen import Router  # noqa: E402

WORKLOAD = {
    "seed": 7, "api": "openai-completions",
    "prompt": {"mix": [{"words": 4, "weight": 1.0}]},
    "output": {"max_new_tokens": 3, "min_new_tokens": 3},
    "slo": {"request_timeout_s": 5},
}


def fake_server(delay_s=0.0):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body["model"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(3):
                time.sleep(delay_s)
                self.wfile.write(b'data: {"choices": [{"text": "x"}]}\n\n')
                self.wfile.flush()
            self.wfile.write(b'data: {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", seen


def run_loadgen(control, lam=40.0, duration=1.5, lead=0.3):
    """control: list of (seconds after arrival 0, line); GO is sent at 0. Returns (rows, events)."""
    wl = base64.b64encode(json.dumps(WORKLOAD).encode()).decode()
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "pool_loadgen.py"), wl, str(lam),
                          str(duration)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(lead)
    p.stdin.write("PING 1\nGO\n")
    p.stdin.flush()
    start = time.time()
    for at, line in control:
        time.sleep(max(0.0, start + at - time.time()))
        p.stdin.write(line + "\n")
        p.stdin.flush()
    out, err = p.communicate(timeout=30)
    assert p.returncode == 0, err
    rows = [json.loads(l) for l in out.splitlines()]
    events = [json.loads(l[6:]) for l in err.splitlines() if l.startswith("event ")]
    return rows, events


def test_router_least_outstanding_then_fewest_sent():
    r = Router()
    assert r.acquire() is None
    r.add("a", "http://x:1")
    r.add("b", "http://y:1")
    first = r.acquire()[0]
    second = r.acquire()[0]
    assert {first, second} == {"a", "b"}          # one in flight each
    r.release(first)
    assert r.acquire()[0] == first                # fewer outstanding wins
    r.remove("a")
    r.remove("b")
    assert r.acquire() is None


def test_no_replica_before_add_and_routing_after():
    s1, u1, seen1 = fake_server()
    s2, u2, seen2 = fake_server()
    try:
        rows, events = run_loadgen([(0.5, f"ADD rep-a {u1}"), (0.5, f"ADD rep-b {u2}")])
    finally:
        s1.shutdown(), s2.shutdown()
    assert rows and [r["id"] for r in rows] == list(range(len(rows)))
    early = [r for r in rows if r["arrival_s"] < 0.45]
    late = [r for r in rows if r["arrival_s"] > 0.6]
    assert early and all(r["result"] == "no_replica" and r["replica"] is None for r in early)
    assert late and all(r["result"] == "success" and r["n_tokens"] == 3 for r in late)
    assert {r["replica"] for r in late} == {"rep-a", "rep-b"}
    # the served model name sent to each replica is its own name
    assert set(seen1) == {"rep-a"} and set(seen2) == {"rep-b"}
    kinds = [e["event"] for e in events]
    assert kinds[:3] == ["waiting", "pong", "start"]
    assert kinds.count("ADD") == 2 and kinds[-1] == "end"


def test_del_removes_replica():
    s1, u1, _ = fake_server()
    try:
        rows, _ = run_loadgen([(0.0, f"ADD a {u1}"), (0.8, "DEL a")], duration=1.5, lead=0.2)
    finally:
        s1.shutdown()
    assert any(r["result"] == "success" for r in rows if r["arrival_s"] < 0.7)
    assert all(r["result"] == "no_replica" for r in rows if r["arrival_s"] > 0.9)


def test_bad_control_line_is_logged_not_fatal():
    rows, events = run_loadgen([(0.0, "HELLO")], duration=0.5, lead=0.1)
    assert all(r["result"] == "no_replica" for r in rows)
    assert any(e["event"] == "bad_control" for e in events)
