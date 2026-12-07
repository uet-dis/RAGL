#!/usr/bin/env python3
"""slo_stats.py — SLO verdict per λ probe and the λ sweep for phase3-slo.sh (CONTRACTS.md C5).

    slo_stats.py workload-json WORKLOAD_YAML              # descriptor as one JSON line
    slo_stats.py probe WORKLOAD_YAML PROBE_JSONL LAMBDA   # one summary JSON line
    slo_stats.py next WORKLOAD_YAML SWEEP_JSONL           # next λ, or "done <mu>"
    slo_stats.py fmt WORKLOAD_YAML SUMMARY_JSON           # one human-readable line

SLO pass at λ (workload slo block):
  - TTFT p95 <= ttft_p95_ms, with every failed request counted as +inf. So a fail rate
    above 5 % fails the SLO by itself: failures stay in the denominator (main.tex:352).
  - ITL p95 <= itl_p95_ms, pooled over all token gaps of successful requests.
Requests that arrive during arrival.warmup_s are excluded from both.

Also reported (todo.md #4, P0.4 revision): end-to-end latency p50/p95/p99 (scheduled arrival →
end of stream, failures = +inf), rejection rate (HTTP 429), error rate (every other failure),
and token_count_mismatch = successful requests whose streamed chunk count differs from the
server's usage.completion_tokens (then ITL gaps would span more than one token).

Percentiles are nearest-rank: p-th value = sorted[ceil(p/100 * n) - 1].
"""
import json
import math
import sys

import yaml


def load_workload(path):
    with open(path) as f:
        return yaml.safe_load(f)


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    return s[max(math.ceil(p / 100 * len(s)) - 1, 0)]


def summarize(workload, rows, lam):
    slo, warm = workload["slo"], workload["arrival"].get("warmup_s", 0)
    rows = [r for r in rows if r["arrival_s"] >= warm]
    n = len(rows)
    ok = [r for r in rows if r["result"] == "success"]
    ttft = [r["ttft_ms"] if r["result"] == "success" else math.inf for r in rows]
    itl = [g for r in ok for g in r["itl_ms"]]
    e2e = [r["e2e_ms"] if r["result"] == "success" and r.get("e2e_ms") is not None
           else math.inf for r in rows]
    n_rej = sum(r["result"] == "rejection" for r in rows)
    duration = workload["sweep"]["duration_s"] - warm
    out = {
        "lambda_rps": lam,
        "n_requests": n,
        "n_success": len(ok),
        "fail_rate": round(1 - len(ok) / n, 4) if n else None,
        "fail_kinds": {k: sum(r["result"] == k for r in rows)
                       for k in sorted({r["result"] for r in rows} - {"success"})},
        "ttft_p50_ms": pct(ttft, 50), "ttft_p95_ms": pct(ttft, 95), "ttft_p99_ms": pct(ttft, 99),
        "itl_p50_ms": pct(itl, 50), "itl_p95_ms": pct(itl, 95), "itl_p99_ms": pct(itl, 99),
        "e2e_p50_ms": pct(e2e, 50), "e2e_p95_ms": pct(e2e, 95), "e2e_p99_ms": pct(e2e, 99),
        "rejection_rate": round(n_rej / n, 4) if n else None,
        "error_rate": round((n - len(ok) - n_rej) / n, 4) if n else None,
        "token_count_mismatch": sum(1 for r in ok if r.get("completion_tokens") is not None
                                    and r["completion_tokens"] != r["n_tokens"]),
        "offered_rps": round(n / duration, 3) if duration > 0 else None,
        "goodput_rps": round(len(ok) / duration, 3) if duration > 0 else None,
        "send_lag_p99_ms": pct([r.get("send_lag_ms", 0) for r in rows], 99),
        "prompt_tokens_mean": (round(sum(r["prompt_tokens"] for r in ok) / len(ok), 1)
                               if ok and all(r.get("prompt_tokens") for r in ok) else None),
    }
    out["slo_pass"] = bool(
        n and out["ttft_p95_ms"] <= slo["ttft_p95_ms"]
        and out["itl_p95_ms"] is not None and out["itl_p95_ms"] <= slo["itl_p95_ms"])
    # inf is not JSON; report it as null and let slo_pass carry the verdict
    for k, v in out.items():
        if isinstance(v, float) and math.isinf(v):
            out[k] = None
    return out


def next_lambda(workload, history):
    """history: probe summaries in run order. Returns (next λ, None) or (None, μ).
    Grow λ by `growth` until the first miss (or shrink until the first pass), then bisect
    the [pass, miss] bracket to `resolution`. Assumes misses are monotone in λ."""
    sw = workload["sweep"]
    if not history:
        return sw["lambda_start_rps"], None
    passed = [h["lambda_rps"] for h in history if h["slo_pass"]]
    failed = [h["lambda_rps"] for h in history if not h["slo_pass"]]
    lo = max(passed) if passed else None
    hi = min((f for f in failed if lo is None or f > lo), default=None)
    if len(history) >= sw["max_probes"]:
        return None, lo or 0.0
    if lo is None:                       # nothing passes yet: shrink
        lam = round(hi / sw["growth"], 3)
        if lam < sw["lambda_min_rps"]:
            return None, 0.0
        return lam, None
    if hi is None:                       # nothing fails yet: grow
        return round(lo * sw["growth"], 3), None
    if (hi - lo) / lo <= sw["resolution"]:
        return None, lo
    return round((lo + hi) / 2, 3), None


def fmt(s):
    f = lambda v: "inf" if v is None else f"{v:.0f}"
    return (f"    n={s['n_requests']} fail={s['fail_rate']:.1%} "
            f"ttft p50/p95={f(s['ttft_p50_ms'])}/{f(s['ttft_p95_ms'])} ms "
            f"itl p50/p95={f(s['itl_p50_ms'])}/{f(s['itl_p95_ms'])} ms "
            f"e2e p95/p99={f(s.get('e2e_p95_ms'))}/{f(s.get('e2e_p99_ms'))} ms "
            f"goodput={s['goodput_rps']} rps -> {'PASS' if s['slo_pass'] else 'MISS'}")


def main():
    cmd = sys.argv[1]
    workload = load_workload(sys.argv[2])
    if cmd == "workload-json":
        print(json.dumps(workload))
    elif cmd == "probe":
        with open(sys.argv[3]) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        print(json.dumps(summarize(workload, rows, float(sys.argv[4]))))
    elif cmd == "next":
        try:
            with open(sys.argv[3]) as f:
                history = [json.loads(line) for line in f if line.strip()]
        except FileNotFoundError:
            history = []
        lam, mu = next_lambda(workload, history)
        print(f"done {mu}" if lam is None else lam)
    elif cmd == "fmt":
        print(fmt(json.loads(sys.argv[3])))
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
