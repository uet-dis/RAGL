#!/usr/bin/env python3
"""
Unit tests for SIGTERM handling in train.py.
Runs without GPU or HuggingFace downloads — patches the heavy imports.
"""
import importlib
import json
import os
import signal
import sys
import tempfile
import time
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# ── Stub out heavy dependencies so we can import train.py without them ────────

def _make_stub_module(name):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod

for mod_name in ["torch", "datasets", "transformers",
                 "transformers.trainer_callback"]:
    if mod_name not in sys.modules:
        _make_stub_module(mod_name)

torch_mod = sys.modules["torch"]
torch_mod.cuda = MagicMock()
torch_mod.cuda.is_available = MagicMock(return_value=False)

ds_mod = sys.modules["datasets"]
ds_mod.load_dataset = MagicMock()

tf_mod = sys.modules["transformers"]
tf_mod.AutoTokenizer = MagicMock()
tf_mod.AutoModelForSequenceClassification = MagicMock()
tf_mod.Trainer = MagicMock()
tf_mod.TrainerCallback = object   # base class — must be real enough to subclass
tf_mod.TrainingArguments = MagicMock()

# Now import the module under test
sys.path.insert(0, str(Path(__file__).parent))
import train as t


class TestSigtermFlag(unittest.TestCase):
    def setUp(self):
        t._shutdown_requested = False
        t._sigterm_ns = None

    def test_first_sigterm_time_is_kept(self):
        t._sigterm_handler(signal.SIGTERM, None)
        first = t._sigterm_ns
        self.assertIsNotNone(first)
        time.sleep(0.001)
        t._sigterm_handler(signal.SIGTERM, None)
        self.assertEqual(t._sigterm_ns, first)

    def test_flag_false_by_default(self):
        self.assertFalse(t._shutdown_requested)

    def test_sigterm_sets_flag(self):
        t._sigterm_handler(signal.SIGTERM, None)
        self.assertTrue(t._shutdown_requested)

    def test_second_sigterm_leaves_flag_true(self):
        t._sigterm_handler(signal.SIGTERM, None)
        t._sigterm_handler(signal.SIGTERM, None)
        self.assertTrue(t._shutdown_requested)


class TestCheckpointLock(unittest.TestCase):
    """Verify that a SIGTERM during a simulated checkpoint write cannot interrupt it."""

    def test_lock_blocks_concurrent_write(self):
        results = []

        def slow_write():
            with t._checkpoint_lock:
                time.sleep(0.05)   # simulate file I/O
                results.append("write_done")

        def concurrent_signal():
            time.sleep(0.01)       # fire while write is in progress
            t._sigterm_handler(signal.SIGTERM, None)
            results.append("signal_sent")

        writer = threading.Thread(target=slow_write)
        signaller = threading.Thread(target=concurrent_signal)

        writer.start()
        signaller.start()
        writer.join()
        signaller.join()

        # write_done must appear before any effect of the signal
        self.assertEqual(results[0], "signal_sent")   # signal fired mid-write
        self.assertEqual(results[1], "write_done")    # write completed anyway
        self.assertTrue(t._shutdown_requested)


class TestLogOutput(unittest.TestCase):
    def test_log_emits_valid_json(self, capsys=None):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            t.log({"event": "start", "model": "test"})
        parsed = json.loads(buf.getvalue().strip())
        self.assertEqual(parsed["event"], "start")
        self.assertEqual(parsed["model"], "test")
        self.assertIsInstance(parsed["ts_ns"], int)


class TestRaglCallback(unittest.TestCase):
    def setUp(self):
        # TestCheckpointLock fires the handler and leaves the flag set.
        t._shutdown_requested = False
        t._sigterm_ns = None
    def _make_state(self, step, epoch=1.0):
        state = MagicMock()
        state.global_step = step
        state.epoch = epoch
        return state

    def _make_control(self):
        control = MagicMock()
        control.should_training_stop = False
        return control

    def test_logs_at_interval(self):
        import io
        from contextlib import redirect_stdout
        cb = t.RaglCallback(batch_size=8, log_interval=5)
        cb._first_step_logged = True
        cb._step_start = time.monotonic() - 1.0  # pretend 1s elapsed
        state = self._make_state(step=5)
        control = self._make_control()
        buf = io.StringIO()
        with redirect_stdout(buf):
            cb.on_step_end(None, state, control)
        out = buf.getvalue().strip()
        self.assertTrue(out, "expected a log line")
        parsed = json.loads(out)
        self.assertEqual(parsed["step"], 5)
        self.assertIn("samples_per_sec", parsed)

    def test_sets_stop_on_shutdown(self):
        t._shutdown_requested = True
        cb = t.RaglCallback(batch_size=8, log_interval=100)
        state = self._make_state(step=1)
        control = self._make_control()
        cb.on_step_end(None, state, control)
        self.assertTrue(control.should_training_stop)
        t._shutdown_requested = False   # reset

    def test_quiesce_logged_once_with_sigterm_time(self):
        import io
        from contextlib import redirect_stdout
        t._shutdown_requested = True
        t._sigterm_ns = 123
        cb = t.RaglCallback(batch_size=8, log_interval=100)
        buf = io.StringIO()
        with redirect_stdout(buf):
            cb.on_step_end(None, self._make_state(step=7), self._make_control())
            cb.on_step_end(None, self._make_state(step=8), self._make_control())
        events = [json.loads(l) for l in buf.getvalue().splitlines()]
        quiesce = [e for e in events if e.get("event") == "quiesce"]
        self.assertEqual(len(quiesce), 1)
        self.assertEqual(quiesce[0]["at_step"], 7)
        self.assertEqual(quiesce[0]["sigterm_ns"], 123)
        self.assertNotIn("step", quiesce[0])
        t._shutdown_requested = False
        t._sigterm_ns = None

    def test_train_begin_reports_resumed_step(self):
        import io
        from contextlib import redirect_stdout
        cb = t.RaglCallback(batch_size=8, log_interval=10)
        buf = io.StringIO()
        with redirect_stdout(buf):
            cb.on_train_begin(None, self._make_state(step=40), self._make_control())
        self.assertEqual(json.loads(buf.getvalue())["from_step"], 40)
        self.assertEqual(cb._last_step, 40)


class TestPeriodicCheckpoint(unittest.TestCase):
    def setUp(self):
        t._shutdown_requested = False
        t._sigterm_ns = None

    def _run(self, cb, steps):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            for step in steps:
                state = MagicMock(); state.global_step = step; state.epoch = 0.1
                control = MagicMock(); control.should_training_stop = False
                cb.on_step_end(None, state, control)
        return [json.loads(l) for l in buf.getvalue().splitlines()]

    def test_saves_every_k_steps(self):
        saved = []
        cb = t.RaglCallback(8, 1000, ckpt_every=3, save_periodic=saved.append)
        events = self._run(cb, range(1, 10))
        self.assertEqual(saved, [3, 6, 9])
        done = [e for e in events if e.get("event") == "periodic_ckpt"]
        self.assertEqual([e["at_step"] for e in done], [3, 6, 9])
        self.assertTrue(all(e["dur_s"] >= 0 and "step" not in e for e in done))

    def test_throughput_window_restarts_after_checkpoint(self):
        import io
        from contextlib import redirect_stdout
        cb = t.RaglCallback(8, 10, ckpt_every=10, save_periodic=lambda s: None)
        cb._first_step_logged = True
        self._run(cb, [10])                     # log + checkpoint at step 10
        self.assertEqual(cb._last_step, 10)
        cb._step_start = time.monotonic() - 1.0
        events = self._run(cb, [20])
        sps = [e for e in events if "samples_per_sec" in e][0]["samples_per_sec"]
        self.assertAlmostEqual(sps, 80, delta=5)   # 10 steps x 8 samples over ~1 s

    def test_off_by_default(self):
        cb = t.RaglCallback(8, 1000)
        events = self._run(cb, range(1, 10))
        self.assertFalse([e for e in events if "periodic" in str(e.get("event"))])

    def test_no_periodic_save_after_sigterm(self):
        # The SIGTERM path writes final/; a periodic write here would only delay the exit.
        saved = []
        t._shutdown_requested = True
        cb = t.RaglCallback(8, 1000, ckpt_every=3, save_periodic=saved.append)
        self._run(cb, [3])
        self.assertEqual(saved, [])
        t._shutdown_requested = False

    def test_first_step_logged_once(self):
        cb = t.RaglCallback(8, 1000)
        events = self._run(cb, [41, 42, 43])
        first = [e for e in events if e.get("event") == "first_step"]
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["at_step"], 41)

    def test_swap_keeps_one_complete_dir(self):
        def fake_save(trainer, tokenizer, path):
            (path / "trainer_state.json").write_text(json.dumps({"step": trainer.step}))
            return True
        real = t.save_resumable
        t.save_resumable = fake_save
        try:
            with tempfile.TemporaryDirectory() as d:
                tr = MagicMock()
                save = t.save_periodic(tr, MagicMock(), Path(d))
                for step in (10, 20):
                    tr.step = step
                    save(step)
                self.assertEqual(sorted(os.listdir(d)), ["periodic"])
                state = json.loads((Path(d) / "periodic" / "trainer_state.json").read_text())
                self.assertEqual(state["step"], 20)
        finally:
            t.save_resumable = real


class TestEvalCurve(unittest.TestCase):
    def setUp(self):
        t._shutdown_requested = False

    def _run(self, cb, steps):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            for step in steps:
                state = MagicMock(); state.global_step = step; state.epoch = 0.1
                control = MagicMock(); control.should_training_stop = False
                cb.on_step_end(None, state, control)
        return [json.loads(l) for l in buf.getvalue().splitlines()]

    def test_evaluates_every_n_steps(self):
        accs = iter([0.6, 0.7, 0.8])
        cb = t.RaglCallback(8, 1000, eval_every=4, eval_fn=lambda: next(accs))
        events = [e for e in self._run(cb, range(1, 13)) if e.get("event") == "eval_curve"]
        self.assertEqual([(e["at_step"], e["accuracy"]) for e in events],
                         [(4, 0.6), (8, 0.7), (12, 0.8)])
        self.assertTrue(all(e["dur_s"] >= 0 and "step" not in e for e in events))

    def test_eval_time_excluded_from_throughput(self):
        cb = t.RaglCallback(8, 10, eval_every=10, eval_fn=lambda: time.sleep(0.3) or 0.5)
        cb._first_step_logged = True
        self._run(cb, [10])
        self.assertEqual(cb._last_step, 10)
        self.assertLess(time.monotonic() - cb._step_start, 0.1)

    def test_off_by_default_and_after_sigterm(self):
        calls = []
        cb = t.RaglCallback(8, 1000)
        self._run(cb, range(1, 9))
        cb = t.RaglCallback(8, 1000, eval_every=2, eval_fn=lambda: calls.append(1) or 0.5)
        t._shutdown_requested = True
        self._run(cb, [2, 4])
        t._shutdown_requested = False
        self.assertEqual(calls, [])

    def test_rng_preserving_restores_state(self):
        state = {"cpu": "A"}
        torch_mod.get_rng_state = MagicMock(side_effect=lambda: state["cpu"])
        torch_mod.set_rng_state = MagicMock(side_effect=lambda s: state.update(cpu=s))
        import random
        random.seed(1)
        expect = random.random()
        random.seed(1)

        def noisy():
            state["cpu"] = "B"
            random.random()
            return 0.9
        self.assertEqual(t.rng_preserving(noisy)(), 0.9)
        self.assertEqual(state["cpu"], "A")
        self.assertEqual(random.random(), expect)


class TestEvaluate(unittest.TestCase):
    class _Arr(list):
        """Just enough of numpy's ndarray for evaluate(); the operator shell has no numpy."""
        def argmax(self, axis):
            return type(self)(row.index(max(row)) for row in self)
        def __eq__(self, other):
            return type(self)(a == b for a, b in zip(self, other))
        def mean(self):
            return sum(self) / len(self)

    def test_accuracy_on_fixed_subset(self):
        A = self._Arr
        split = MagicMock()
        split.__len__.return_value = 100
        subset = split.shuffle.return_value.select.return_value
        tr = MagicMock()
        tr.predict.return_value = MagicMock(
            predictions=A([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]]),
            label_ids=A([0, 1, 1, 1]))
        self.assertAlmostEqual(t.evaluate(tr, split, 4), 0.75)
        split.shuffle.assert_called_once_with(seed=0)
        split.shuffle.return_value.select.assert_called_once_with(range(4))
        tr.predict.assert_called_once_with(subset)


class TestSaveResumable(unittest.TestCase):
    def _trainer(self, with_optimizer):
        tr = MagicMock()
        tr.optimizer = MagicMock() if with_optimizer else None
        tr.lr_scheduler = MagicMock() if with_optimizer else None
        return tr

    def test_full_checkpoint_writes_optimizer_and_scheduler(self):
        saved = []
        t.torch.save = lambda obj, path: saved.append(Path(path).name)
        with tempfile.TemporaryDirectory() as d:
            tr = self._trainer(True)
            self.assertTrue(t.save_resumable(tr, MagicMock(), Path(d)))
            tr.save_model.assert_called_once_with(d)
            tr.state.save_to_json.assert_called_once_with(str(Path(d) / "trainer_state.json"))
            tr._save_rng_state.assert_called_once_with(d)
        self.assertEqual(sorted(saved), ["optimizer.pt", "scheduler.pt"])

    def test_no_optimizer_means_not_resumable(self):
        saved = []
        t.torch.save = lambda obj, path: saved.append(path)
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(t.save_resumable(self._trainer(False), MagicMock(), Path(d)))
        self.assertEqual(saved, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
