#!/usr/bin/env python3
"""Unit tests for stage_overlap.py. Run: python3 scripts/lib/test_stage_overlap.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stage_overlap as so

S = 1_000_000_000


def row(node, recall, start, end):
    return {"node": node, "concurrency": "2", "t_recall_signal_ns": str(int(recall * S)),
            "t_model_staging_start_ns": str(int(start * S)),
            "t_model_staging_complete_ns": str(int(end * S)),
            "b_i_ms": str((end - start) * 1e3), "persist_ms": "1000"}


class Models(unittest.TestCase):
    # fig:timeline: two replicas both arrive at 20 s with 15 s staging.
    JOBS = [("g1", 20.0, 15.0), ("g2", 20.0, 15.0)]

    def test_serial_matches_fig_timeline(self):
        self.assertEqual(so.predict_serial(self.JOBS), {"g1": 35.0, "g2": 50.0})

    def test_parallel(self):
        self.assertEqual(so.predict_parallel(self.JOBS), {"g1": 35.0, "g2": 35.0})

    def test_shared_simultaneous(self):
        self.assertEqual(so.predict_shared(self.JOBS), {"g1": 50.0, "g2": 50.0})

    def test_shared_staggered(self):
        # g1 alone 0–2 (2 of 4 s done), shared 2–6, g1 done at 6; g2 alone 6–8.
        f = so.predict_shared([("g1", 0.0, 4.0), ("g2", 2.0, 4.0)])
        self.assertAlmostEqual(f["g1"], 6.0)
        self.assertAlmostEqual(f["g2"], 8.0)

    def test_shared_idle_gap(self):
        f = so.predict_shared([("g1", 0.0, 1.0), ("g2", 5.0, 1.0)])
        self.assertEqual(f, {"g1": 1.0, "g2": 6.0})


class Overlap(unittest.TestCase):
    def test_disjoint_nested_half(self):
        self.assertEqual(so.overlap_fraction([(0, 4), (4, 8)]), 0.0)
        self.assertEqual(so.overlap_fraction([(0, 4), (0, 4)]), 1.0)
        self.assertEqual(so.overlap_fraction([(0, 4), (2, 6)]), 0.5)


class Analyse(unittest.TestCase):
    def test_queue_trace_votes_serial(self):
        rep = [row("a", 0, 20, 24.4), row("b", 0.3, 20.5, 28.8)]
        r = so.analyse(rep, {"a": 4.4, "b": 4.4})
        self.assertEqual(min(r["mae"], key=r["mae"].get), "serial")
        self.assertAlmostEqual(r["recall_spread"], 0.3)

    def test_group_reps_by_recall_gap(self):
        rows = [row("a", 0, 1, 2), row("b", 1, 2, 3), row("a", 300, 301, 302), row("b", 301, 302, 303)]
        self.assertEqual([len(g) for g in so.group_reps(rows)], [2, 2])


if __name__ == "__main__":
    unittest.main()
