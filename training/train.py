#!/usr/bin/env python3
"""
RAGL training script — fine-tunes distilbert-base-uncased on IMDb.
SIGTERM triggers a clean checkpoint write then graceful exit (exit 0).

Signal safety: the handler only sets a flag (and records when it fired). The checkpoint
write happens inside _checkpoint_lock so a second signal during the write cannot corrupt
the file — the write finishes before the process exits.

Every JSON log line carries ts_ns (wall clock, time.time_ns()) so the handoff scripts can
split the recall path into quiescence (SIGTERM -> training loop stopped) and checkpoint
write (stopped -> files on disk) from the trainer's own clock instead of operator polls.

The checkpoint is resumable: model + tokenizer + optimizer.pt + scheduler.pt +
trainer_state.json, the file names Trainer.train(resume_from_checkpoint=...) expects.
--resume-from loads one and continues from its global_step (todo.md #3 recoverability).

Phase 4 (todo.md #7) additions, all off by default so the pass-2 trainer is unchanged:
--ckpt-every K writes the same resumable checkpoint to periodic/ every K steps (via a temp
dir + rename, so a SIGKILL mid-write leaves the previous one intact). It bounds lost work
when the SIGTERM path cannot checkpoint. --eval-samples N reports accuracy on a fixed IMDb
test subset after a run that completes its step budget.

P0.7 revision (time to target accuracy): --eval-every N scores the same fixed subset every N
steps during training and logs `eval_curve` events, so time-to-accuracy can be read off one run
(across the recall for interrupted runs). The torch/python RNG state is saved and restored
around each eval, so evaluating does not change the training run's randomness, and eval time
is excluded from the throughput window like checkpoint time.
"""
import argparse
import json
import os
import random
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

_checkpoint_lock = threading.Lock()
_shutdown_requested = False
_sigterm_ns = None


def _sigterm_handler(signum, frame):
    global _shutdown_requested, _sigterm_ns
    if _sigterm_ns is None:
        _sigterm_ns = time.time_ns()
    _shutdown_requested = True


signal.signal(signal.SIGTERM, _sigterm_handler)


def log(record: dict):
    print(json.dumps({**record, "ts_ns": time.time_ns()}), flush=True)


class RaglCallback(TrainerCallback):
    def __init__(self, batch_size: int, log_interval: int, ckpt_every: int = 0,
                 save_periodic=None, eval_every: int = 0, eval_fn=None):
        self._batch_size = batch_size
        self._log_interval = log_interval
        self._ckpt_every = ckpt_every
        self._save_periodic = save_periodic   # callable(step); set when ckpt_every > 0
        self._eval_every = eval_every
        self._eval_fn = eval_fn               # callable() -> accuracy; set when eval_every > 0
        self._last_step = 0
        self._step_start = time.monotonic()
        self._quiesce_logged = False
        self._first_step_logged = False

    def on_train_begin(self, args, state, control, **kwargs):
        # global_step is already restored from trainer_state.json here when resuming.
        self._last_step = state.global_step
        self._step_start = time.monotonic()
        log({"event": "train_begin", "from_step": state.global_step})

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if not self._first_step_logged:
            # End of restart overhead: the first optimizer step of this process.
            log({"event": "first_step", "at_step": step})
            self._first_step_logged = True
        if step - self._last_step >= self._log_interval:
            elapsed = time.monotonic() - self._step_start
            steps_done = step - self._last_step
            sps = round((steps_done * self._batch_size) / elapsed, 2)
            log({"step": step, "epoch": round(state.epoch or 0, 3), "samples_per_sec": sps})
            self._last_step = step
            self._step_start = time.monotonic()

        if _shutdown_requested:
            control.should_training_stop = True
            if not self._quiesce_logged:
                # "at_step", not "step": phase4's collector dedups rows on the step key.
                log({"event": "quiesce", "at_step": step, "sigterm_ns": _sigterm_ns})
                self._quiesce_logged = True
        elif self._ckpt_every and step % self._ckpt_every == 0 and self._save_periodic:
            t0 = time.monotonic()
            log({"event": "periodic_ckpt_start", "at_step": step})
            self._save_periodic(step)
            log({"event": "periodic_ckpt", "at_step": step,
                 "dur_s": round(time.monotonic() - t0, 4)})
            # Checkpoint time belongs to no throughput window: restart the window here, or
            # the next samples_per_sec would count pre-checkpoint steps over post-checkpoint time.
            self._last_step = step
            self._step_start = time.monotonic()
        if (not _shutdown_requested and self._eval_every and self._eval_fn
                and step % self._eval_every == 0):
            t0 = time.monotonic()
            acc = self._eval_fn()
            log({"event": "eval_curve", "at_step": step, "accuracy": round(acc, 5),
                 "dur_s": round(time.monotonic() - t0, 4)})
            self._last_step = step          # eval time is not training time either
            self._step_start = time.monotonic()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            log({"event": "loss", "at_step": state.global_step, "loss": logs["loss"]})


def save_resumable(trainer, tokenizer, path: Path) -> bool:
    """Write a checkpoint Trainer can resume from. Returns False if only weights could be
    saved (SIGTERM before the optimizer existed, i.e. before the first training step)."""
    trainer.save_model(str(path))
    tokenizer.save_pretrained(str(path))
    resumable = trainer.optimizer is not None and trainer.lr_scheduler is not None
    if resumable:
        torch.save(trainer.optimizer.state_dict(), path / "optimizer.pt")
        torch.save(trainer.lr_scheduler.state_dict(), path / "scheduler.pt")
        # rng_state.pth: Trainer restores it on resume (private API, transformers pinned).
        trainer._save_rng_state(str(path))
    trainer.state.save_to_json(str(path / "trainer_state.json"))
    return resumable


def save_periodic(trainer, tokenizer, checkpoint_dir: Path):
    """Return save(step): write periodic/ via periodic.tmp/ + rename, under the lock."""
    def save(step):
        with _checkpoint_lock:
            tmp, cur, old = (checkpoint_dir / n for n in ("periodic.tmp", "periodic", "periodic.old"))
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            save_resumable(trainer, tokenizer, tmp)
            shutil.rmtree(old, ignore_errors=True)
            if cur.exists():
                cur.rename(old)
            tmp.rename(cur)
            shutil.rmtree(old, ignore_errors=True)
    return save


def evaluate(trainer, test_split, n: int) -> float:
    """Accuracy on the first n rows of the test split after a seed-0 shuffle. The subset is
    fixed (independent of --seed) so every run is scored on the same examples."""
    subset = test_split.shuffle(seed=0).select(range(min(n, len(test_split))))
    out = trainer.predict(subset)
    return float((out.predictions.argmax(-1) == out.label_ids).mean())


def rng_preserving(fn):
    """Run fn() with the torch (CPU + CUDA) and python RNG states restored afterwards: building
    the eval DataLoader draws a seed from the global torch generator, which would otherwise
    shift the training run's dropout masks and shuffling."""
    def wrapped():
        cpu, py = torch.get_rng_state(), random.getstate()
        cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            return fn()
        finally:
            torch.set_rng_state(cpu)
            random.setstate(py)
            if cuda is not None:
                torch.cuda.set_rng_state_all(cuda)
    return wrapped


def main():
    parser = argparse.ArgumentParser(description="RAGL training job")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--dataset", default="imdb")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--resume-from", default=None,
                        help="checkpoint dir written by a previous run (final/ or periodic/)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-every", type=int, default=0,
                        help="write a resumable checkpoint to periodic/ every K steps (0 = off)")
    parser.add_argument("--eval-samples", type=int, default=0,
                        help="after a completed run, report accuracy on N test rows (0 = off)")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="also score the --eval-samples subset every N steps (0 = off)")
    args = parser.parse_args()
    if args.eval_every and not args.eval_samples:
        parser.error("--eval-every needs --eval-samples")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    log({"event": "start", "model": args.model_name, "dataset": args.dataset,
         "max_steps": args.max_steps, "batch_size": args.batch_size,
         "resume_from": args.resume_from, "seed": args.seed, "ckpt_every": args.ckpt_every,
         "eval_every": args.eval_every})

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    dataset = load_dataset(args.dataset)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128, padding="max_length")

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        seed=args.seed,
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=args.log_interval,
        report_to="none",
        dataloader_num_workers=0,
        no_cuda=not torch.cuda.is_available(),
    )

    callback = RaglCallback(args.batch_size, args.log_interval, args.ckpt_every)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        callbacks=[callback],
    )
    if args.ckpt_every:
        callback._save_periodic = save_periodic(trainer, tokenizer, checkpoint_dir)
    if args.eval_every:
        callback._eval_every = args.eval_every

        def eval_mid_run():
            acc = evaluate(trainer, tokenized["test"], args.eval_samples)
            trainer.model.train()   # predict() leaves the model in eval mode (dropout off)
            return acc
        callback._eval_fn = rng_preserving(eval_mid_run)

    try:
        trainer.train(resume_from_checkpoint=args.resume_from)
    finally:
        # _checkpoint_lock blocks a second SIGTERM from corrupting the write.
        with _checkpoint_lock:
            ckpt_path = checkpoint_dir / "final"
            ckpt_path.mkdir(parents=True, exist_ok=True)
            log({"event": "checkpoint_start", "step": trainer.state.global_step})
            resumable = save_resumable(trainer, tokenizer, ckpt_path)
            size = sum(p.stat().st_size for p in ckpt_path.rglob("*") if p.is_file())
            log({
                "event": "checkpoint",
                "step": trainer.state.global_step,
                "epoch": round(trainer.state.epoch or 0, 3),
                "path": str(ckpt_path),
                "bytes": size,
                "resumable": resumable,
                "reason": "sigterm" if _shutdown_requested else "completed",
            })

    if args.eval_samples and not _shutdown_requested:
        acc = evaluate(trainer, tokenized["test"], args.eval_samples)
        log({"event": "eval", "at_step": trainer.state.global_step,
             "n": min(args.eval_samples, len(tokenized["test"])), "accuracy": round(acc, 5)})

    sys.exit(0)


if __name__ == "__main__":
    main()
