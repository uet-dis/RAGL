#!/usr/bin/env python3
"""Tests for phase4_summary.py on synthetic trainer logs (no GPU, stdlib only)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import phase4_summary as ps

S = 1_000_000_000  # ns per second
T0 = 1_000 * S


def j(**kw):
    return json.dumps(kw)


def train_log(steps, *, interval=1, sps=100.0, ckpt_every=0, ckpt_s=0.5, tail=(), eval_acc=None,
              from_step=0, t_start=T0, eval_every=0, eval_s=2.0):
    """Synthetic trainer log: 0.04 s per step, periodic checkpoints every ckpt_every steps,
    a mid-run eval (accuracy = step / 1000) of eval_s seconds every eval_every steps."""
    t = t_start + 5 * S
    lines = ["Some HF warning line", j(event="start", ts_ns=t_start + 2 * S),
             j(event="train_begin", from_step=from_step, ts_ns=t_start + 4 * S)]
    for step in range(from_step + 1, steps + 1):
        t += int(0.04 * S)
        if step == from_step + 1:
            lines.append(j(event="first_step", at_step=step, ts_ns=t))
        if (step - from_step) % interval == 0:
            lines.append(j(step=step, epoch=0.1, samples_per_sec=sps, ts_ns=t))
        if ckpt_every and step % ckpt_every == 0:
            lines.append(j(event="periodic_ckpt_start", at_step=step, ts_ns=t))
            t += int(ckpt_s * S)
            lines.append(j(event="periodic_ckpt", at_step=step, dur_s=ckpt_s, ts_ns=t))
        if eval_every and step % eval_every == 0:
            t += int(eval_s * S)
            lines.append(j(event="eval_curve", at_step=step, accuracy=step / 1000, dur_s=eval_s,
                           ts_ns=t))
    lines += [l(t) for l in tail]
    if eval_acc is not None:
        lines.append(j(event="eval", at_step=steps, n=2000, accuracy=eval_acc, ts_ns=t + S))
    return "\n".join(lines) + "\n", t


def final_ckpt(step, reason):
    return [lambda t: j(event="checkpoint_start", step=step, ts_ns=t + S // 10),
            lambda t: j(event="checkpoint", step=step, epoch=0.1, path="/checkpoints/final",
                        bytes=1, resumable=True, reason=reason, ts_ns=t + S)]


def args(cond, **kw):
    base = dict(op_id="op", node="serving-worker-gpu-2", gpu_class="H", model="distilbert",
                condition=cond, seed=1, batch_size=4, max_steps=100, ckpt_every=20,
                interrupt_at=50, start_ns=T0, signal_ns=0, resume_start_ns=0)
    base.update(kw)
    return SimpleNamespace(**base)


class TestParse(unittest.TestCase):
    def test_last_step_ignores_events_and_noise(self):
        log, _ = train_log(37)
        self.assertEqual(ps.last_step(log.splitlines()), 37)
        self.assertEqual(ps.last_step(["garbage", j(event="quiesce", at_step=9)]), 0)


class TestRuns(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_all_training(self):
        log, _ = train_log(100, interval=20, ckpt_every=20,
                           tail=final_ckpt(100, "completed"), eval_acc=0.8)
        (self.d / "train.log").write_text(log)
        r = ps.summarize_run(self.d, args("all-training"))
        self.assertEqual(r["issues"], [])
        self.assertEqual(r["accuracy"], 0.8)
        self.assertAlmostEqual(r["train"]["to_first_step_s"], 5.04, places=2)
        self.assertEqual(r["train"]["periodic_ckpt_s"], [0.5] * 5)
        self.assertEqual(r["train"]["samples_per_s"], 100.0)
        # 99 steps x 4 samples over 99 x 0.04 s + 4 checkpoints x 0.5 s (the 5th is after
        # the last step line) -> below the 100 samples/s of the pure-compute windows.
        self.assertAlmostEqual(r["train"]["samples_per_s_effective"],
                               99 * 4 / (99 * 0.04 + 4 * 0.5), places=2)

    def test_all_training_short_flags_issue(self):
        log, _ = train_log(60, interval=20, tail=final_ckpt(60, "completed"))
        (self.d / "train.log").write_text(log)
        self.assertTrue(ps.summarize_run(self.d, args("all-training"))["issues"])

    def test_interrupt_term(self):
        quiesce = lambda t: j(event="quiesce", at_step=52, sigterm_ns=t - S // 50, ts_ns=t)
        log, _ = train_log(52, ckpt_every=20, tail=[quiesce] + final_ckpt(52, "sigterm"))
        (self.d / "train.log").write_text(log)
        rs = T0 + 100 * S
        rlog, _ = train_log(100, ckpt_every=20, from_step=52, t_start=rs,
                            tail=final_ckpt(100, "completed"), eval_acc=0.81)
        (self.d / "resume.log").write_text(rlog)
        r = ps.summarize_run(self.d, args("interrupt-term", resume_start_ns=rs))
        self.assertEqual(r["issues"], [])
        self.assertEqual(r["stop_step"], 52)
        self.assertEqual(r["lost_work_steps"], 0)
        self.assertAlmostEqual(r["train"]["recall_ckpt_s"], 1.02, places=2)
        self.assertAlmostEqual(r["train"]["quiesce_s"], 0.02, places=2)
        self.assertAlmostEqual(r["restart_overhead_s"], 5.04, places=2)
        self.assertEqual(r["accuracy"], 0.81)

    def test_interrupt_kill_loses_steps_since_periodic(self):
        log, _ = train_log(57, ckpt_every=20)          # killed after step 57, last ckpt 40
        (self.d / "train.log").write_text(log)
        rs = T0 + 100 * S
        rlog, _ = train_log(100, ckpt_every=20, from_step=40, t_start=rs,
                            tail=final_ckpt(100, "completed"), eval_acc=0.79)
        (self.d / "resume.log").write_text(rlog)
        r = ps.summarize_run(self.d, args("interrupt-kill", resume_start_ns=rs))
        self.assertEqual(r["issues"], [])
        self.assertEqual(r["stop_step"], 57)
        self.assertEqual(r["lost_work_steps"], 17)

    def test_kill_resumed_from_wrong_checkpoint_is_flagged(self):
        log, _ = train_log(57, ckpt_every=20)
        (self.d / "train.log").write_text(log)
        rlog, _ = train_log(100, from_step=20, tail=final_ckpt(100, "completed"))
        (self.d / "resume.log").write_text(rlog)
        r = ps.summarize_run(self.d, args("interrupt-kill", resume_start_ns=T0))
        self.assertTrue(any("periodic" in i for i in r["issues"]))


class TestCurve(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_uninterrupted_curve_excludes_eval_time(self):
        log, _ = train_log(100, eval_every=50, tail=final_ckpt(100, "completed"), eval_acc=0.9)
        (self.d / "train.log").write_text(log)
        r = ps.summarize_run(self.d, args("all-training", ckpt_every=0))
        # step 50: 5 s start-up + 50 x 0.04 s; eval time not counted
        self.assertEqual([(p["step"], p["accuracy"]) for p in r["curve"]], [(50, 0.05), (100, 0.1)])
        self.assertAlmostEqual(r["curve"][0]["t_train_s"], 7.0, places=2)
        self.assertAlmostEqual(r["curve"][1]["t_train_s"], 9.0, places=2)

    def test_final_point_when_last_step_not_logged_and_effective_rate_excludes_evals(self):
        log, _ = train_log(100, interval=30, eval_every=40, tail=final_ckpt(100, "completed"),
                           eval_acc=0.9)
        (self.d / "train.log").write_text(log)
        r = ps.summarize_run(self.d, args("all-training", ckpt_every=0))
        self.assertEqual(r["curve"][-1]["step"], 100)
        self.assertEqual(r["curve"][-1]["accuracy"], 0.9)
        self.assertAlmostEqual(r["curve"][-1]["t_train_s"], 9.1, places=2)  # + 0.1 s to ckpt start
        # steps 1..90 logged: 89 steps x 4 over 89 x 0.04 s, the step-40 and -80 evals removed
        self.assertAlmostEqual(r["train"]["samples_per_s_effective"], 100.0, places=1)

    def test_resume_leg_adds_leg1_time_not_the_gap(self):
        quiesce = lambda t: j(event="quiesce", at_step=60, sigterm_ns=t - S // 50, ts_ns=t)
        log, _ = train_log(60, eval_every=50, tail=[quiesce] + final_ckpt(60, "sigterm"))
        (self.d / "train.log").write_text(log)
        rs = T0 + 500 * S                                  # long idle gap before resume
        rlog, _ = train_log(100, from_step=60, t_start=rs, eval_every=50,
                            tail=final_ckpt(100, "completed"), eval_acc=0.9)
        (self.d / "resume.log").write_text(rlog)
        r = ps.summarize_run(self.d, args("interrupt-term", ckpt_every=0, resume_start_ns=rs))
        leg1 = 5 + 60 * 0.04 + 1.0                         # start-up + steps + recall checkpoint
        step100 = [p for p in r["curve"] if p["step"] == 100][0]
        self.assertAlmostEqual(step100["t_train_s"], leg1 + 5 + 40 * 0.04, places=2)

    def test_time_to_target_pairs_with_same_seed(self):
        mk = lambda cond, seed, curve: {"gpu_class": "H", "batch_size": 32, "condition": cond,
                                        "seed": seed, "issues": [], "op_id": cond, "curve": curve}
        runs = [mk("all-training", 1, [{"step": 50, "accuracy": 0.8, "t_train_s": 10.0},
                                       {"step": 100, "accuracy": 0.86, "t_train_s": 20.0}]),
                mk("interrupt-term", 1, [{"step": 50, "accuracy": 0.79, "t_train_s": 10.0},
                                         {"step": 100, "accuracy": 0.87, "t_train_s": 36.0}])]
        rows = ps.time_to_target(runs, [0.85, 0.9])
        term = [x for x in rows if x["condition"] == "interrupt-term"]
        self.assertEqual(term[0]["t_train_s"], 36.0)
        self.assertEqual(term[0]["delta_s"], 16.0)
        self.assertEqual(term[1]["t_train_s"], "")        # 0.9 never reached


class TestSummarize(unittest.TestCase):
    def run_(self, cond, seed, acc, **kw):
        r = {"model": "m", "gpu_class": "H", "batch_size": 4, "ckpt_every": 20, "node": "n1",
             "condition": cond, "seed": seed, "accuracy": acc, "issues": [],
             "train": {"samples_per_s": 100.0, "samples_per_s_effective": 90.0,
                       "periodic_ckpt_s": [0.5, 0.7]}}
        if cond != "all-training":
            r["resume"] = {}
            r["restart_overhead_s"] = 10.0
        r.update(kw)
        return r

    def test_row(self):
        runs = [self.run_("all-training", s, a) for s, a in ((1, 0.80), (2, 0.82), (3, 0.84))]
        runs += [self.run_("interrupt-term", 1, 0.81,
                           train={"samples_per_s": 1, "periodic_ckpt_s": [9.0], "recall_ckpt_s": 1.2}),
                 self.run_("interrupt-kill", 2, 0.80, lost_work_steps=10),
                 self.run_("interrupt-kill", 3, 0.84, lost_work_steps=20),
                 self.run_("all-training", 4, 0.1, issues=["bad"])]
        [row] = ps.summarize(runs)
        self.assertEqual(row["samples_per_s"], 100.0)
        self.assertEqual(row["ckpt_overhead_s"], 0.6)    # reference runs only
        self.assertEqual(row["recall_ckpt_s"], 1.2)
        self.assertEqual(row["lost_work_steps_mean"], 15)
        self.assertEqual(row["lost_work_steps_max"], 20)
        self.assertAlmostEqual(row["lost_work_s_mean"], 0.6)   # 15 steps x 4 / 100
        self.assertAlmostEqual(row["acc_uninterrupted"], 0.82)
        self.assertEqual(row["n_resumed"], 3)
        # paired deltas: 0.81-0.80, 0.80-0.82, 0.84-0.84
        self.assertAlmostEqual(row["acc_delta_paired_mean"], (0.01 - 0.02 + 0) / 3, places=4)
        self.assertEqual(row["n_runs"], 6)
        self.assertEqual(set(row), set(ps.C6_HEADER))


if __name__ == "__main__":
    unittest.main(verbosity=1)
