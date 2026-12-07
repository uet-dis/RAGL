#!/usr/bin/env python3
"""stage_overlap.py — does concurrent model staging serialize? (todo.md #2, main.tex eq:forward)

  stage_overlap.py LABEL CSV [CSV ...] [--solo CSV ...]

CSVs are pass 2c rows (C3 header) from one node set, e.g. H/concurrency-3 + M/concurrency-3.
Solo baselines default to <profiles>/<class>/readiness-stages.csv next to each CSV (warm rows,
concurrency 1). Rows of one rep are grouped by recall time (all recalls of a rep share a barrier).

Per rep, with a_i = model_staging_start, f_i = model_staging_complete (operator clock) and
b_i^solo = that node's median warm solo pull, the measured f_i are compared with three models:
  serial    eq:forward: one pull at a time, FIFO by a_i:  f = max(a, f_prev) + b_solo
  parallel  no contention:                                f = a + b_solo
  shared    one link split fairly between active pulls (processor sharing)
Reported: overlap = (sum of windows − union) / (sum − longest), 0 = disjoint, 1 = nested;
stretch = b_i / b_i^solo; MAE of predicted vs measured f_i per model; verdict = lowest MAE.
"""
import csv
import os
import statistics
import sys

REP_GAP_NS = 60e9  # recalls of one rep land within seconds; reps are minutes apart


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def solo_medians(paths):
    out = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        by = {}
        for r in load(p):
            if r["cache_state"] == "warm" and r["concurrency"] == "1":
                by.setdefault(r["node"], []).append(float(r["b_i_ms"]))
        out.update({n: statistics.median(v) / 1e3 for n, v in by.items()})
    return out


def group_reps(rows):
    rows = sorted(rows, key=lambda r: int(r["t_recall_signal_ns"]))
    reps, cur = [], []
    for r in rows:
        if cur and int(r["t_recall_signal_ns"]) - int(cur[-1]["t_recall_signal_ns"]) > REP_GAP_NS:
            reps.append(cur)
            cur = []
        cur.append(r)
    return reps + [cur] if cur else reps


def predict_serial(jobs):
    f_prev, out = float("-inf"), {}
    for n, a, b in sorted(jobs, key=lambda j: j[1]):
        f_prev = max(a, f_prev) + b
        out[n] = f_prev
    return out


def predict_parallel(jobs):
    return {n: a + b for n, a, b in jobs}


def predict_shared(jobs):
    # Event-driven processor sharing: active pulls each progress at 1/k of solo speed.
    left = {n: b for n, _, b in jobs}
    arrivals = sorted((a, n) for n, a, _ in jobs)
    t, active, out, i = arrivals[0][0], set(), {}, 0
    while len(out) < len(jobs):
        while i < len(arrivals) and arrivals[i][0] <= t + 1e-12:
            active.add(arrivals[i][1])
            i += 1
        if not active:
            t = arrivals[i][0]
            continue
        k = len(active)
        t_done = t + min(left[n] for n in active) * k
        t_next = arrivals[i][0] if i < len(arrivals) else float("inf")
        t_end = min(t_done, t_next)
        for n in active:
            left[n] -= (t_end - t) / k
        t = t_end
        for n in [n for n in active if left[n] <= 1e-9]:
            active.discard(n)
            out[n] = t
    return out


def overlap_fraction(windows):
    lens = [e - s for s, e in windows]
    total, longest = sum(lens), max(lens)
    union, end = 0.0, float("-inf")
    for s, e in sorted(windows):
        if s > end:
            union += e - s
            end = e
        elif e > end:
            union += e - end
            end = e
    return (total - union) / (total - longest) if total > longest else 0.0


MODELS = {"serial": predict_serial, "parallel": predict_parallel, "shared": predict_shared}


def analyse(rep, solo):
    t0 = min(int(r["t_recall_signal_ns"]) for r in rep)
    sec = lambda r, k: (int(r[f"t_{k}_ns"]) - t0) / 1e9
    jobs = [(r["node"], sec(r, "model_staging_start"), solo[r["node"]]) for r in rep]
    meas = {r["node"]: sec(r, "model_staging_complete") for r in rep}
    mae = {}
    for m, fn in MODELS.items():
        pred = fn(jobs)
        mae[m] = statistics.mean(abs(pred[n] - meas[n]) for n in meas)
    recalls = [sec(r, "recall_signal") for r in rep]
    return {
        "recall_spread": max(recalls) - min(recalls),
        "arrival_spread": max(j[1] for j in jobs) - min(j[1] for j in jobs),
        "overlap": overlap_fraction([(sec(r, "model_staging_start"), meas[r["node"]]) for r in rep]),
        "b": [float(r["b_i_ms"]) / 1e3 for r in rep],
        "stretch": [float(r["b_i_ms"]) / 1e3 / solo[r["node"]] for r in rep],
        "persist": [float(r["persist_ms"]) / 1e3 for r in rep],
        "mae": mae,
    }


def main(argv):
    args, solo_paths = argv[1:], []
    if "--solo" in args:
        k = args.index("--solo")
        args, solo_paths = args[:k], args[k + 1:]
    label, paths = args[0], args[1:]
    if not solo_paths:
        solo_paths = [os.path.join(os.path.dirname(os.path.dirname(p)), "readiness-stages.csv")
                      for p in paths]
    solo = solo_medians(solo_paths)
    rows = [r for p in paths if os.path.exists(p) for r in load(p)]
    if not rows:
        print(f"  {label}: no rows")
        return
    n = int(rows[0]["concurrency"])
    reps = [rep for rep in group_reps(rows) if len(rep) == n]
    missing = sorted({r["node"] for r in rows} - set(solo))
    if missing:
        raise SystemExit(f"no warm solo baseline for {missing}")
    res = [analyse(rep, solo) for rep in reps]
    med = statistics.median
    flat = lambda k: [x for r in res for x in r[k]]
    mae = {m: med([r["mae"][m] for r in res]) for m in MODELS}
    verdict = min(mae, key=mae.get)
    votes = {m: sum(min(r["mae"], key=r["mae"].get) == m for r in res) for m in MODELS}
    print(f"\n  {label}: N={n}, {len(res)} complete reps "
          f"({len(group_reps(rows)) - len(res)} incomplete dropped)")
    print("  solo b_i (s): " + ", ".join(f"{k.split('-worker-')[-1]}={v:.2f}"
                                         for k, v in sorted(solo.items()) if k in {r['node'] for r in rows}))
    print("  | N | reps | recall spread | pull-start spread | b_i median | stretch median |"
          " overlap median | persist median | MAE serial / parallel / shared | verdict (rep votes) |")
    print("  |---|---|---|---|---|---|---|---|---|---|")
    print(f"  | {n} | {len(res)} | {med([r['recall_spread'] for r in res]):.2f} s"
          f" | {med([r['arrival_spread'] for r in res]):.2f} s | {med(flat('b')):.2f} s"
          f" | {med(flat('stretch')):.2f}× | {med([r['overlap'] for r in res]):.2f}"
          f" | {med(flat('persist')):.2f} s"
          f" | {mae['serial']:.2f} / {mae['parallel']:.2f} / {mae['shared']:.2f} s"
          f" | {verdict} ({', '.join(f'{m} {v}' for m, v in votes.items())}) |")


if __name__ == "__main__":
    main(sys.argv)
