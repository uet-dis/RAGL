#!/usr/bin/env python3
"""
phase4_summary.py — turn ragl-train JSON logs into T06 numbers (todo.md #7).

  last-step                    stdin: trainer log tail -> highest logged step (0 if none)
  run RUN_DIR --op-id ...      train.log [+ resume.log] -> one JSON summary line on stdout
  summarize RUNS_JSONL CSV     all run summaries of one class -> C6 profiles/<class>/training.csv
  ttt RUNS_JSONL CSV --targets A [B ...]
                               per run and target accuracy: training time to first reach it
                               (P0.7 revision, runs made with train.py --eval-every)

Training clock (the `t_train_s` of each accuracy-curve point): time this job held the GPU
until the model reached that state. Leg 1 counts from `docker run` (start-up included) to
its last log line (recall checkpoint written, or the SIGKILL); the resume leg counts from its
own `docker run`, so restart and recomputed lost work are in, the idle gap between legs (the
GPU was lent out) is not. Mid-run eval time is subtracted: it is measurement, not training.

All trainer timestamps are the trainer's ts_ns (host clock inside the container). The
*_start_ns arguments come from `date +%s%N` on the same host, so differences need no offset.
Stdlib only: runs in the operator nix shell.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

C6_HEADER = [
    "model", "gpu_class", "batch_size", "ckpt_interval_steps",
    "samples_per_s", "samples_per_s_effective", "ckpt_overhead_s", "recall_ckpt_s",
    "restart_overhead_s", "lost_work_steps_mean", "lost_work_steps_max", "lost_work_s_mean",
    "acc_uninterrupted", "acc_uninterrupted_sd", "n_uninterrupted",
    "acc_after_resume", "acc_after_resume_sd", "n_resumed",
    "acc_delta_paired_mean", "acc_delta_paired_sd", "n_runs", "nodes",
]


def parse_log(lines):
    """JSON trainer lines only; HF warnings and tracebacks are skipped."""
    out = []
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def last_step(lines) -> int:
    return max((int(r["step"]) for r in parse_log(lines)
                if "step" in r and "samples_per_sec" in r), default=0)


def first(recs, event):
    return next((r for r in recs if r.get("event") == event), None)


def leg_stats(recs, start_ns, batch):
    """Numbers from one container's log. start_ns = node clock just before `docker run`."""
    steps = [r for r in recs if "samples_per_sec" in r]
    fs, tb, st = first(recs, "first_step"), first(recs, "train_begin"), first(recs, "start")
    s = {
        "from_step": tb["from_step"] if tb else None,
        "last_logged_step": steps[-1]["step"] if steps else None,
        "periodic_ckpt_s": [r["dur_s"] for r in recs if r.get("event") == "periodic_ckpt"],
        "periodic_ckpt_steps": [r["at_step"] for r in recs if r.get("event") == "periodic_ckpt"],
    }
    if start_ns and fs:
        s["to_first_step_s"] = (fs["ts_ns"] - start_ns) / 1e9
        s["to_process_start_s"] = (st["ts_ns"] - start_ns) / 1e9 if st else None
        s["to_train_begin_s"] = (tb["ts_ns"] - start_ns) / 1e9 if tb else None
    # Steady state: drop the first window (CUDA/cuDNN warm-up lands in it).
    steady = [r["samples_per_sec"] for r in steps[1:]]
    s["samples_per_s"] = statistics.median(steady) if steady else None
    if fs and len(steps) >= 2:
        dt = (steps[-1]["ts_ns"] - fs["ts_ns"]) / 1e9
        # Mid-run evals (--eval-every) are measurement, not training: take their time out.
        dt -= sum(r["dur_s"] for r in recs if r.get("event") == "eval_curve"
                  and fs["ts_ns"] < r["ts_ns"] <= steps[-1]["ts_ns"])
        # Wall rate incl. periodic checkpoints and logging: what training actually delivers.
        s["samples_per_s_effective"] = (steps[-1]["step"] - fs["at_step"]) * batch / dt if dt > 0 else None
    ck = first(recs, "checkpoint")
    s["final_step"] = ck["step"] if ck else None
    s["final_reason"] = ck["reason"] if ck else None
    ev = first(recs, "eval")
    s["accuracy"] = ev["accuracy"] if ev else None
    s["eval_n"] = ev["n"] if ev else None
    s["eval_curve"] = [[r["at_step"], r["accuracy"], r["ts_ns"], r["dur_s"]]
                       for r in recs if r.get("event") == "eval_curve"]
    s["last_ts_ns"] = max((r["ts_ns"] for r in recs if "ts_ns" in r), default=None)
    q, cs = first(recs, "quiesce"), first(recs, "checkpoint_start")
    if ev and cs and cs.get("step") == ev["at_step"]:
        # The final eval scores the state after the last step, whose line may not be logged
        # (log interval): place it at the final checkpoint's start, right after that step.
        s["final_eval_point"] = [ev["at_step"], ev["accuracy"], cs["ts_ns"]]
    if q and ck and q.get("sigterm_ns"):
        s["quiesce_s"] = (q["ts_ns"] - q["sigterm_ns"]) / 1e9
        s["ckpt_write_s"] = (ck["ts_ns"] - cs["ts_ns"]) / 1e9 if cs else None
        # SIGTERM -> resumable checkpoint on local disk: the recall's checkpoint downtime.
        s["recall_ckpt_s"] = (ck["ts_ns"] - q["sigterm_ns"]) / 1e9
        s["stop_step"] = ck["step"]
    return s


def leg_curve(leg, start_ns, offset_s):
    """Curve points of one leg on the training clock, and the leg's training time."""
    pts, evals_s = [], 0.0
    for step, acc, ts, dur in leg["eval_curve"]:
        evals_s += dur              # ts is logged after the eval: its own time comes off too
        pts.append({"step": step, "accuracy": acc,
                    "t_train_s": round(offset_s + (ts - start_ns) / 1e9 - evals_s, 3)})
    fe = leg.get("final_eval_point")
    if fe and not any(p["step"] == fe[0] for p in pts):
        pts.append({"step": fe[0], "accuracy": fe[1],
                    "t_train_s": round(offset_s + (fe[2] - start_ns) / 1e9 - evals_s, 3)})
    end = leg.get("last_ts_ns")
    dur_s = (end - start_ns) / 1e9 - evals_s if end else None
    return pts, dur_s


def summarize_run(run_dir: Path, a) -> dict:
    train = parse_log((run_dir / "train.log").read_text().splitlines())
    rlog = run_dir / "resume.log"
    resume = parse_log(rlog.read_text().splitlines()) if rlog.exists() else None
    out = {k: getattr(a, k) for k in ("op_id", "node", "gpu_class", "model", "condition", "seed",
                                      "batch_size", "max_steps", "ckpt_every", "interrupt_at")}
    out["run_dir"] = str(run_dir)
    out["train"] = leg_stats(train, a.start_ns, a.batch_size)
    issues = []
    if a.condition == "all-training":
        out["accuracy"] = out["train"]["accuracy"]
        if out["train"]["final_step"] != a.max_steps:
            issues.append(f"stopped at {out['train']['final_step']}, budget {a.max_steps}")
    else:
        if a.condition == "interrupt-kill":
            # Every logged step completed (one flushed line per step), so this is where the
            # process died; work after the last periodic checkpoint is gone.
            out["stop_step"] = out["train"]["last_logged_step"]
        else:
            out["stop_step"] = out["train"].get("stop_step")
        if resume is not None:
            out["resume"] = leg_stats(resume, a.resume_start_ns, a.batch_size)
            out["restart_overhead_s"] = out["resume"].get("to_first_step_s")
            out["accuracy"] = out["resume"]["accuracy"]
            frm = out["resume"]["from_step"]
            if frm is not None and out["stop_step"] is not None:
                out["lost_work_steps"] = out["stop_step"] - frm
            if a.condition == "interrupt-kill":
                saved = out["train"]["periodic_ckpt_steps"]
                if not saved or frm != saved[-1]:
                    issues.append(f"resumed from {frm}, last periodic checkpoint {saved[-1:] or None}")
            if out["resume"]["final_step"] != a.max_steps:
                issues.append(f"resume stopped at {out['resume']['final_step']}, budget {a.max_steps}")
    if a.start_ns and (out["train"]["eval_curve"] or out["train"].get("final_eval_point")
                       or (out.get("resume") or {}).get("eval_curve")):
        curve, leg1_s = leg_curve(out["train"], a.start_ns, 0.0)
        if out.get("resume") and a.resume_start_ns and leg1_s is not None:
            curve += leg_curve(out["resume"], a.resume_start_ns, leg1_s)[0]
        out["curve"] = curve
    out["issues"] = issues
    return out


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else ""


def _mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "", ""
    return round(statistics.mean(xs), 5), (round(statistics.stdev(xs), 5) if len(xs) > 1 else "")


def summarize(runs):
    """One C6 row per (model, class, batch, ckpt interval). Runs with issues are excluded."""
    groups = {}
    for r in runs:
        if r.get("issues"):
            continue
        key = (r["model"], r["gpu_class"], r["batch_size"], r["ckpt_every"])
        groups.setdefault(key, []).append(r)
    rows = []
    for (model, cls, batch, k), rs in sorted(groups.items()):
        ref = [r for r in rs if r["condition"] == "all-training"]
        intr = [r for r in rs if r["condition"].startswith("interrupt") and "resume" in r]
        term = [r for r in rs if r["condition"] == "interrupt-term"]
        kill = [r for r in intr if r["condition"] == "interrupt-kill"]
        sps = _med([r["train"]["samples_per_s"] for r in ref])
        lost = [r["lost_work_steps"] for r in kill if r.get("lost_work_steps") is not None]
        acc_u = {r["seed"]: r["accuracy"] for r in ref if r.get("accuracy") is not None}
        acc_r = [r["accuracy"] for r in intr if r.get("accuracy") is not None]
        deltas = [r["accuracy"] - acc_u[r["seed"]] for r in intr
                  if r.get("accuracy") is not None and r["seed"] in acc_u]
        mu, sdu = _mean_sd(list(acc_u.values()))
        mr, sdr = _mean_sd(acc_r)
        md, sdd = _mean_sd(deltas)
        lost_mean = round(statistics.mean(lost), 2) if lost else ""
        rows.append({
            "model": model, "gpu_class": cls, "batch_size": batch, "ckpt_interval_steps": k,
            "samples_per_s": sps,
            "samples_per_s_effective": _med([r["train"].get("samples_per_s_effective") for r in ref]),
            "ckpt_overhead_s": _med([d for r in ref for d in r["train"]["periodic_ckpt_s"]]),
            "recall_ckpt_s": _med([r["train"].get("recall_ckpt_s") for r in term]),
            "restart_overhead_s": _med([r.get("restart_overhead_s") for r in intr]),
            "lost_work_steps_mean": lost_mean,
            "lost_work_steps_max": max(lost) if lost else "",
            "lost_work_s_mean": round(lost_mean * batch / sps, 3) if lost and sps else "",
            "acc_uninterrupted": mu, "acc_uninterrupted_sd": sdu, "n_uninterrupted": len(acc_u),
            "acc_after_resume": mr, "acc_after_resume_sd": sdr, "n_resumed": len(acc_r),
            "acc_delta_paired_mean": md, "acc_delta_paired_sd": sdd,
            "n_runs": len(rs), "nodes": " ".join(sorted({r["node"] for r in rs})),
        })
    return rows


TTT_HEADER = ["gpu_class", "batch_size", "condition", "seed", "target", "step_reached",
              "t_train_s", "t_uninterrupted_s", "delta_s", "op_id"]


def time_to_target(runs, targets):
    """One row per (run with a curve, target): first curve point with accuracy >= target.
    delta_s = t_train_s - the same-seed all-training run's (blank when either never reached)."""
    ok = [r for r in runs if r.get("curve") and not r.get("issues")]

    def reach(r, tgt):
        return next(((p["step"], p["t_train_s"]) for p in r["curve"] if p["accuracy"] >= tgt),
                    (None, None))
    ref = {(r["gpu_class"], r["batch_size"], r["seed"]): r for r in ok
           if r["condition"] == "all-training"}
    rows = []
    for r in sorted(ok, key=lambda r: (r["gpu_class"], r["batch_size"], r["condition"], r["seed"])):
        u = ref.get((r["gpu_class"], r["batch_size"], r["seed"]))
        for tgt in targets:
            step, ts = reach(r, tgt)
            tu = reach(u, tgt)[1] if u else None
            rows.append({"gpu_class": r["gpu_class"], "batch_size": r["batch_size"],
                         "condition": r["condition"], "seed": r["seed"], "target": tgt,
                         "step_reached": step if step is not None else "",
                         "t_train_s": ts if ts is not None else "",
                         "t_uninterrupted_s": tu if tu is not None else "",
                         "delta_s": round(ts - tu, 3) if ts is not None and tu is not None else "",
                         "op_id": r["op_id"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("last-step")
    r = sub.add_parser("run")
    r.add_argument("run_dir", type=Path)
    for f in ("op-id", "node", "gpu-class", "model", "condition"):
        r.add_argument(f"--{f}", required=True)
    for f in ("seed", "batch-size", "max-steps", "ckpt-every", "interrupt-at",
              "start-ns", "signal-ns", "resume-start-ns"):
        r.add_argument(f"--{f}", type=int, default=0)
    s = sub.add_parser("summarize")
    s.add_argument("runs_jsonl", type=Path)
    s.add_argument("csv_out", type=Path)
    tt = sub.add_parser("ttt")
    tt.add_argument("runs_jsonl", type=Path)
    tt.add_argument("csv_out", type=Path)
    tt.add_argument("--targets", type=float, nargs="+", required=True)
    a = ap.parse_args()

    if a.cmd == "last-step":
        print(last_step(sys.stdin))
    elif a.cmd == "run":
        out = summarize_run(a.run_dir, a)
        out["signal_ns"] = a.signal_ns or None
        print(json.dumps(out))
        for i in out["issues"]:
            print(f"WARNING: {i}", file=sys.stderr)
    elif a.cmd == "ttt":
        runs = [json.loads(l) for l in a.runs_jsonl.read_text().splitlines() if l.strip()]
        rows = time_to_target(runs, a.targets)
        a.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TTT_HEADER)
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} row(s) -> {a.csv_out}")
    else:
        runs = [json.loads(l) for l in a.runs_jsonl.read_text().splitlines() if l.strip()]
        rows = summarize(runs)
        a.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=C6_HEADER)
            w.writeheader()
            w.writerows(rows)
        skipped = sum(1 for r in runs if r.get("issues"))
        print(f"{len(rows)} row(s) from {len(runs) - skipped} run(s) "
              f"({skipped} skipped for issues) -> {a.csv_out}")


if __name__ == "__main__":
    main()
