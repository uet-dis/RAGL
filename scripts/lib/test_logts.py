#!/usr/bin/env python3
"""Unit tests for logts.py. Run: python3 scripts/lib/test_logts.py"""
import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import logts


def run(argv, text):
    out = io.StringIO()
    old, sys.stdout = sys.stdout, out
    try:
        rc = logts.main(["logts.py", *argv], io.StringIO(text))
    finally:
        sys.stdout = old
    return rc, out.getvalue().strip()


K8S = (
    "2026-10-06T14:56:20.123456789Z Initializing, args: src_uri [s3://ragl-models/distilgpt2]\n"
    "2026-10-06T14:56:21.5Z Copying contents of s3://ragl-models/distilgpt2\n"
    "2026-10-06T14:56:32.000000001Z Successfully copied s3://ragl-models/distilgpt2 to /mnt/models\n"
)
BASE = 1791298580 * 10**9  # 2026-10-06T14:56:20Z


class TestRfc3339(unittest.TestCase):
    def test_nanoseconds_kept(self):
        self.assertEqual(logts.rfc3339_ns(K8S.splitlines()[0])[0], BASE + 123456789)

    def test_short_fraction_padded(self):
        self.assertEqual(logts.rfc3339_ns("2026-10-06T14:56:21.5Z x")[0], BASE + 1_500_000_000)

    def test_offset_normalised_to_utc(self):
        self.assertEqual(logts.rfc3339_ns("2026-10-06T21:56:20.000000000+07:00 x")[0], BASE)

    def test_untimestamped_line_rejected(self):
        self.assertIsNone(logts.rfc3339_ns("plain line"))


class TestCommands(unittest.TestCase):
    def test_first_last(self):
        self.assertEqual(run(["first"], K8S), (0, str(BASE + 123456789)))
        self.assertEqual(run(["last"], K8S), (0, str(BASE + 12 * 10**9 + 1)))

    def test_match(self):
        self.assertEqual(run(["match", "Copying"], K8S), (0, str(BASE + 1_500_000_000)))

    def test_no_match_exits_1(self):
        self.assertEqual(run(["match", "nope"], K8S), (1, ""))
        self.assertEqual(run(["first"], ""), (1, ""))

    def test_trainer_events(self):
        logs = "\n".join([
            "Some HF warning",
            json.dumps({"event": "start", "ts_ns": 1}),
            "{'loss': 0.69}",
            json.dumps({"step": 20, "samples_per_sec": 80.1, "ts_ns": 5}),
            json.dumps({"event": "quiesce", "at_step": 31, "sigterm_ns": 7, "ts_ns": 8}),
            json.dumps({"event": "checkpoint", "bytes": 803000000, "resumable": True, "ts_ns": 9}),
        ])
        self.assertEqual(run(["trainer", "step"], logs), (0, "5"))
        self.assertEqual(run(["trainer", "quiesce"], logs), (0, "8"))
        self.assertEqual(run(["trainer-field", "quiesce", "sigterm_ns"], logs), (0, "7"))
        self.assertEqual(run(["trainer-field", "checkpoint", "bytes"], logs), (0, "803000000"))
        self.assertEqual(run(["trainer-field", "checkpoint", "resumable"], logs), (0, "true"))
        self.assertEqual(run(["trainer", "checkpoint_start"], logs), (1, ""))

    def test_pulls(self):
        events = {"items": [
            {"reason": "Pulling", "message": 'Pulling image "a:1"'},
            {"reason": "Pulled", "message": 'Successfully pulled image "a:1" in 41.2s (41.2s including waiting). Image size: 1 bytes.'},
            {"reason": "Pulled", "message": 'Successfully pulled image "b:2" in 812ms (812ms including waiting)'},
            {"reason": "Pulled", "message": 'Container image "c:3" already present on machine'},
            {"reason": "Pulled", "message": 'Successfully pulled image "d:4" in 2m26.666s (2m26.666s including waiting)'},
            {"reason": "Scheduled", "message": "x"},
        ]}
        rc, out = run(["pulls"], json.dumps(events))
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out), [
            {"image": "a:1", "pulled_s": 41.2},
            {"image": "b:2", "pulled_s": 0.812},
            {"image": "c:3", "cached": True},
            {"image": "d:4", "pulled_s": 146.666},
        ])


if __name__ == "__main__":
    unittest.main(verbosity=1)
