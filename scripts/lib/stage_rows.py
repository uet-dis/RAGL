#!/usr/bin/env python3
"""stage_rows.py — turn phase2-handoff.sh --timing-only JSON into readiness-stage CSV rows.

  stage_rows.py header                       print the CSV header
  stage_rows.py row JSON RUN CACHE NODE CONC  print one CSV row (+ a one-line summary on stderr)
  stage_rows.py summary CSV                  median / p95 / p99 per duration column

Duration columns, in ms. The first ten are todo.md #2's stages; p/b/w map them onto the
paper's model (main.tex: private prepare, shared serial staging, private warm-up):
  quiesce        recall_signal          -> quiesced
  ckpt_write     quiesced               -> checkpoint_complete
  persist        persist_start          -> checkpoint_persisted
  cleanup_fence  checkpoint_persisted   -> cuda_fenced         (container stop + CUDA fence)
  handoff        cuda_fenced            -> ownership_transferred
  sched_image    isvc_applied           -> model_staging_start (scheduling + init image pull)
  model_pull     model_staging_start    -> model_staging_complete
  runtime_init   model_staging_complete -> runtime_init_complete (serving image pull + load)
  readiness      runtime_init_complete  -> readiness_probe_passed
  warmup         warmup_start           -> warmup_complete
  p_i            recall_signal          -> model_staging_start  (everything before the shared pull)
  b_i            = model_pull           (the only stage that contends on the shared S3 store)
  w_i            model_staging_complete -> warmup_complete
  total          recall_signal          -> warmup_complete
"""
import csv
import json
import statistics
import sys

SPANS = [
    ("quiesce", "recall_signal", "quiesced"),
    ("ckpt_write", "quiesced", "checkpoint_complete"),
    ("persist", "persist_start", "checkpoint_persisted"),
    ("cleanup_fence", "checkpoint_persisted", "cuda_fenced"),
    ("handoff", "cuda_fenced", "ownership_transferred"),
    ("sched_image", "isvc_applied", "model_staging_start"),
    ("model_pull", "model_staging_start", "model_staging_complete"),
    ("runtime_init", "model_staging_complete", "runtime_init_complete"),
    ("readiness", "runtime_init_complete", "readiness_probe_passed"),
    ("warmup", "warmup_start", "warmup_complete"),
    ("p_i", "recall_signal", "model_staging_start"),
    ("b_i", "model_staging_start", "model_staging_complete"),
    ("w_i", "model_staging_complete", "warmup_complete"),
    ("total", "recall_signal", "warmup_complete"),
]
STAGES = [
    "recall_signal", "quiesced", "checkpoint_complete", "persist_start",
    "checkpoint_persisted", "source_stopped", "cuda_fenced", "ownership_transferred",
    "isvc_applied", "model_staging_start", "model_staging_complete", "runtime_init_start",
    "runtime_init_complete", "readiness_probe_passed", "warmup_start", "warmup_complete",
]
HEAD = ["run", "cache_state", "node", "concurrency", "epoch", "checkpoint_bytes",
        "clock_rtt_ms", "serving_image_cached"]
# C3 v2 (2026-10-20): the setup the row was measured under, from the handoff's _meta. p/b/w
# depend on it (P0.1 revision: vLLM + qwen25-3b + batch 32 vs. transformers + distilgpt2 + 4),
# so the planner filters on these and refuses rows without them.
SETUP = ["model", "runtime", "train_batch"]
COLUMNS = HEAD + [f"{n}_ms" for n, _, _ in SPANS] + [f"t_{s}_ns" for s in STAGES] + SETUP


def row(t, run, cache, node, conc):
    meta = t.get("_meta", {})
    missing = [s for s in STAGES if not t.get(s)]
    if missing:
        raise SystemExit(f"timing JSON missing stages: {missing}")
    pulls = meta.get("image_pulls", [])
    # The serving image is any pull that isn't the storage-initializer (ragl-serving or vLLM).
    serving = [p for p in pulls if "storage-initializer" not in p.get("image", "")]
    out = {
        "run": run, "cache_state": cache, "node": node, "concurrency": conc,
        "epoch": meta.get("epoch", ""), "checkpoint_bytes": meta.get("checkpoint_bytes", ""),
        "clock_rtt_ms": f"{meta['clock_rtt_ns'] / 1e6:.1f}" if "clock_rtt_ns" in meta else "",
        # Blank when no serving-image pull event was captured: cached state unknown, not false.
        "serving_image_cached": str(bool(serving[0].get("cached"))).lower() if serving else "",
    }
    for name, a, b in SPANS:
        out[f"{name}_ms"] = f"{(t[b] - t[a]) / 1e6:.1f}"
    for s in STAGES:
        out[f"t_{s}_ns"] = t[s]
    for k in SETUP:
        out[k] = meta.get(k, "")
    return out


def main(argv):
    w = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    if argv[1] == "header":
        w.writeheader()
    elif argv[1] == "row":
        r = row(json.loads(argv[2]), *argv[3:7])
        w.writerow(r)
        print("    " + "  ".join(f"{k}={r[k + '_ms']}" for k in ("p_i", "b_i", "w_i", "total")),
              file=sys.stderr)
    elif argv[1] == "summary":
        with open(argv[2]) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            print("  No timing data collected.")
            return
        print(f"  {'stage (ms)':<16} {'cache':<6} {'n':>3} {'median':>9} {'p95':>9} {'p99':>9}")
        for name, _, _ in SPANS:
            for cache in sorted({r["cache_state"] for r in rows}):
                vals = sorted(float(r[f"{name}_ms"]) for r in rows if r["cache_state"] == cache)
                n = len(vals)
                p95 = vals[min(int(n * 0.95), n - 1)]
                p99 = vals[min(int(n * 0.99), n - 1)]
                print(f"  {name:<16} {cache:<6} {n:>3} {statistics.median(vals):>9.1f}"
                      f" {p95:>9.1f} {p99:>9.1f}")


if __name__ == "__main__":
    main(sys.argv)
