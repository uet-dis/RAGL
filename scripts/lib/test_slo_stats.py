#!/usr/bin/env python3
"""Unit tests for slo_stats.py and slo_loadgen.build_requests.
Run: python3 scripts/lib/test_slo_stats.py"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import slo_loadgen as lg
import slo_stats as ss

W1 = ss.load_workload(Path(__file__).parents[2] / "workloads" / "w1.yaml")
W2 = ss.load_workload(Path(__file__).parents[2] / "workloads" / "w2.yaml")


def ok(arrival, ttft, gaps=(20.0,) * 63):
    return {"arrival_s": arrival, "result": "success", "ttft_ms": ttft, "itl_ms": list(gaps),
            "n_tokens": len(gaps) + 1, "prompt_tokens": 40}


def bad(arrival, kind="timeout"):
    return {"arrival_s": arrival, "result": kind, "ttft_ms": None, "itl_ms": [], "n_tokens": 0}


class Summarize(unittest.TestCase):
    def test_all_fast_passes(self):
        s = ss.summarize(W1, [ok(10 + i * 0.1, 50.0) for i in range(100)], 2.0)
        self.assertTrue(s["slo_pass"])
        self.assertEqual(s["fail_rate"], 0)
        self.assertEqual(s["ttft_p95_ms"], 50.0)

    def test_failures_enter_ttft_as_inf(self):
        # 94 fast + 6 timeouts: 6 % failures > 5 % → p95 lands on a failure → miss,
        # even though every successful request was fast.
        rows = [ok(10 + i * 0.1, 50.0) for i in range(94)] + [bad(20 + i) for i in range(6)]
        s = ss.summarize(W1, rows, 2.0)
        self.assertFalse(s["slo_pass"])
        self.assertIsNone(s["ttft_p95_ms"])
        self.assertEqual(s["fail_kinds"], {"timeout": 6})

    def test_five_percent_failures_still_pass(self):
        rows = [ok(10 + i * 0.1, 50.0) for i in range(95)] + [bad(20 + i) for i in range(5)]
        self.assertTrue(ss.summarize(W1, rows, 2.0)["slo_pass"])

    def test_itl_miss(self):
        rows = [ok(10 + i * 0.1, 50.0, gaps=[150.0] * 63) for i in range(50)]
        s = ss.summarize(W1, rows, 1.0)
        self.assertFalse(s["slo_pass"])
        self.assertEqual(s["itl_p95_ms"], 150.0)

    def test_warmup_excluded(self):
        rows = [bad(1.0)] * 10 + [ok(10 + i * 0.1, 50.0) for i in range(20)]
        s = ss.summarize(W1, rows, 1.0)
        self.assertEqual(s["n_requests"], 20)
        self.assertTrue(s["slo_pass"])

    def test_json_safe(self):
        s = ss.summarize(W1, [bad(10.0)], 1.0)
        json.dumps(s, allow_nan=False)


class Sweep(unittest.TestCase):
    def h(self, *pairs):
        return [{"lambda_rps": l, "slo_pass": p} for l, p in pairs]

    def test_start(self):
        self.assertEqual(ss.next_lambda(W1, []), (1.0, None))

    def test_grow_then_bisect_then_done(self):
        self.assertEqual(ss.next_lambda(W1, self.h((1, True), (2, True))), (4.0, None))
        self.assertEqual(ss.next_lambda(W1, self.h((1, True), (2, True), (4, False))), (3.0, None))
        hist = self.h((1, True), (2, True), (4, False), (3, True), (3.5, False), (3.25, False),
                      (3.125, True))
        self.assertEqual(ss.next_lambda(W1, hist), (None, 3.125))   # (3.25-3.125)/3.125 = 4 %

    def test_shrink_when_start_fails(self):
        self.assertEqual(ss.next_lambda(W1, self.h((1, False))), (0.5, None))

    def test_zero_capacity(self):
        hist = self.h((1, False), (0.5, False), (0.25, False), (0.125, False))
        self.assertEqual(ss.next_lambda(W1, hist), (None, 0.0))

    def test_max_probes(self):
        hist = self.h(*[(1 + i * 0.001, i % 2 == 0) for i in range(W1["sweep"]["max_probes"])])
        lam, mu = ss.next_lambda(W1, hist)
        self.assertIsNone(lam)
        self.assertGreater(mu, 0)


class Requests(unittest.TestCase):
    def test_deterministic_and_prompts_shared_across_lambda(self):
        a = lg.build_requests(W1, 2.0, 60)
        self.assertEqual(a, lg.build_requests(W1, 2.0, 60))
        b = lg.build_requests(W1, 4.0, 60)
        n = min(len(a), len(b))
        self.assertEqual([t for _, t in a[:n]], [t for _, t in b[:n]])
        self.assertNotEqual([s for s, _ in a[:n]], [s for s, _ in b[:n]])

    def test_rate_and_mix(self):
        reqs = lg.build_requests(W1, 50.0, 60)
        self.assertAlmostEqual(len(reqs) / 60, 50.0, delta=3.0)
        lengths = {len(t.split()) for _, t in reqs}
        self.assertEqual(lengths, {32, 128, 384})


    def test_arrival_seed_changes_arrivals_not_prompts(self):
        a = lg.build_requests(W2, 4.0, 60)
        w = dict(W2, arrival=dict(W2["arrival"], seed=2))
        b = lg.build_requests(w, 4.0, 60)
        n = min(len(a), len(b))
        self.assertEqual([t for _, t in a[:n]], [t for _, t in b[:n]])
        self.assertNotEqual([s for s, _ in a[:n]], [s for s, _ in b[:n]])

    def test_w1_arrivals_unchanged_by_seed_option(self):
        # arrival.seed absent → same arrival stream as before the option existed
        w = dict(W1, arrival=dict(W1["arrival"], seed=W1["seed"]))
        self.assertEqual(lg.build_requests(W1, 2.0, 60), lg.build_requests(w, 2.0, 60))


class OpenAI(unittest.TestCase):
    def test_body(self):
        path, body = lg.request_body(dict(W2, served_model="m"), "hi")
        b = json.loads(body)
        self.assertEqual(path, "/v1/completions")
        self.assertEqual((b["model"], b["max_tokens"], b["ignore_eos"], b["stream"]),
                         ("m", 64, True, True))

    def test_parse_sse(self):
        api = "openai-completions"
        self.assertEqual(lg.parse_line(api, b"\n"), ("skip", None))
        self.assertEqual(lg.parse_line(api, b'data: {"choices": [{"text": "a"}]}\n'),
                         ("token", None))
        self.assertEqual(lg.parse_line(api, b'data: {"choices": [], "usage": '
                                            b'{"prompt_tokens": 9, "completion_tokens": 64}}\n'),
                         ("usage", {"prompt_tokens": 9, "completion_tokens": 64}))
        self.assertEqual(lg.parse_line(api, b"data: [DONE]\n"), ("done", {}))
        self.assertEqual(lg.parse_line(api, b'data: {"error": {"message": "x"}}\n')[0], "error")


class Extra(unittest.TestCase):
    def test_e2e_rejection_mismatch(self):
        rows = [dict(ok(10 + i * 0.1, 50.0), e2e_ms=1000.0 + i, completion_tokens=64)
                for i in range(97)]
        rows[0]["completion_tokens"] = 63
        rows += [bad(20.0, "rejection"), bad(21.0, "rejection"), bad(22.0)]
        s = ss.summarize(W2, rows, 2.0)
        self.assertEqual(s["rejection_rate"], 0.02)
        self.assertEqual(s["error_rate"], 0.01)
        self.assertEqual(s["e2e_p50_ms"], 1049.0)
        self.assertIsNone(s["e2e_p99_ms"])      # 3 % failures → p99 is +inf
        self.assertEqual(s["token_count_mismatch"], 1)
        json.dumps(s, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
