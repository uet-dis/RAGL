#!/usr/bin/env bash
# phase5-ablation.sh — baseline comparison + heterogeneous ablation gate
#
# Reads completed results from phases 3 and 4, consolidates them into a
# baseline-comparison CSV, and prints a summary table. The heterogeneous
# ablation section is gated behind --hetero-check: it exits 1 if fewer than
# 2 GPU classes are in the inventory (add a second class + re-run phases 1-4).
#
# Usage:
#   ./phase5-ablation.sh [--hetero-check] [--dry-run]
#
# Outputs (gitignored):
#   results/ablations/baseline-comparison_<timestamp>.csv
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INVENTORY="${INVENTORY:-${SCRIPT_DIR}/../gpu-inventory.yaml}"
RESULTS_DIR="${SCRIPT_DIR}/../results"
source "${SCRIPT_DIR}/lib/inventory.sh"

HETERO_CHECK=false
DRY_RUN=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hetero-check) HETERO_CHECK=true ;;
    --dry-run)      DRY_RUN=true ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
  shift
done

mkdir -p "${RESULTS_DIR}/ablations"

TIMESTAMP=$(date +%Y%m%dT%H%M%S)
OUT="${RESULTS_DIR}/ablations/baseline-comparison_${TIMESTAMP}.csv"
SLO_MS=$(inv_slo_target_ms)
GPU_CLASS_COUNT=$(inv_gpu_class_count)

# ── Gate: heterogeneous ablation ──────────────────────────────────────────────
if $HETERO_CHECK; then
  if (( GPU_CLASS_COUNT < 2 )); then
    echo "GATE: heterogeneous ablation requires >= 2 GPU classes in gpu-inventory.yaml."
    echo "Current: ${GPU_CLASS_COUNT} class(es)."
    echo "Next step: add a second GPU class (e.g. class_id: M, RTX 2080 Ti on gpu-3) and re-run phases 1-4."
    exit 1
  fi
  echo "Gate passed: ${GPU_CLASS_COUNT} GPU classes found — heterogeneous ablation unlocked."
fi

# ── Dry-run ───────────────────────────────────────────────────────────────────
if $DRY_RUN; then
  echo "=== Phase 5 Ablation: dry-run ==="
  echo "SLO target : ${SLO_MS} ms"
  echo "GPU classes: ${GPU_CLASS_COUNT}"
  echo ""
  echo "DRY: would consolidate:"
  for policy in ragl capfirst; do
    count=$(ls "${RESULTS_DIR}/slo/${policy}_"*.csv 2>/dev/null | wc -l || echo 0)
    echo "  SLO results    policy=${policy}: ${count} file(s)"
  done
  for cond in all-training ragl capfirst; do
    count=$(ls "${RESULTS_DIR}/training/${cond}_"*.csv 2>/dev/null | wc -l || echo 0)
    echo "  Training results condition=${cond}: ${count} file(s)"
  done
  echo "DRY: would write ${OUT}"
  echo ""
  if (( GPU_CLASS_COUNT >= 2 )); then
    echo "Heterogeneous ablation: UNLOCKED (${GPU_CLASS_COUNT} classes)"
  else
    echo "Heterogeneous ablation: LOCKED (need >= 2 classes)"
    echo "  Planned: add class_id: M (RTX 2080 Ti on gpu-3, 11GB VRAM) to gpu-inventory.yaml"
  fi
  exit 0
fi

# ── Consolidate results ────────────────────────────────────────────────────────
echo "=== Phase 5: Baseline Comparison ==="
echo "SLO target : ${SLO_MS} ms"
echo ""

python3 - \
  "$RESULTS_DIR" "$SLO_MS" "$OUT" \
  <<'PYEOF'
import csv, glob, os, statistics, sys

results_dir = sys.argv[1]
slo_ms      = float(sys.argv[2])
out_path    = sys.argv[3]

rows = []

# ── SLO results per policy ────────────────────────────────────────────────────
for policy in ["ragl", "capfirst"]:
    files = sorted(glob.glob(os.path.join(results_dir, "slo", f"{policy}_*.csv")))
    if not files:
        print(f"  WARNING: no SLO results for policy={policy} — skipping")
        continue

    all_latencies = []
    total = success = rejection = 0
    for fpath in files:
        with open(fpath) as f:
            for r in csv.DictReader(f):
                total += 1
                all_latencies.append(float(r["latency_ms"]))
                if r["result"] == "success":   success += 1
                if r["result"] == "rejection": rejection += 1

    if not all_latencies:
        continue

    all_latencies.sort()
    n = len(all_latencies)
    p50 = statistics.median(all_latencies)
    p95 = all_latencies[min(int(n * 0.95), n - 1)]
    p99 = all_latencies[min(int(n * 0.99), n - 1)]

    rows.append({
        "policy_or_condition": policy,
        "metric":              "slo_p95_ms",
        "value":               f"{p95:.1f}",
        "slo_pass":            str(p95 <= slo_ms),
        "n":                   str(total),
        "extra":               f"p50={p50:.1f} p99={p99:.1f} success={success/total*100:.1f}%",
    })

# ── Training throughput per condition ─────────────────────────────────────────
for cond in ["all-training", "ragl", "capfirst"]:
    files = sorted(glob.glob(os.path.join(results_dir, "training", f"{cond}_*.csv")))
    if not files:
        print(f"  WARNING: no training results for condition={cond} — skipping")
        continue

    # Aggregate across all runs
    all_sps = []
    for fpath in files:
        with open(fpath) as f:
            for r in csv.DictReader(f):
                if r.get("samples_per_sec"):
                    try:
                        all_sps.append(float(r["samples_per_sec"]))
                    except ValueError:
                        pass

    if not all_sps:
        continue

    all_sps.sort()
    n = len(all_sps)
    p50 = statistics.median(all_sps)
    p95 = all_sps[min(int(n * 0.95), n - 1)]

    rows.append({
        "policy_or_condition": cond,
        "metric":              "training_samples_per_sec_median",
        "value":               f"{p50:.1f}",
        "slo_pass":            "n/a",
        "n":                   str(n),
        "extra":               f"p95={p95:.1f}",
    })

if not rows:
    print("No results found. Run phases 3 and 4 first.")
    sys.exit(1)

# Write CSV
fields = ["policy_or_condition", "metric", "value", "slo_pass", "n", "extra"]
with open(out_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

# Print table
print(f"{'Policy/Condition':<20} {'Metric':<36} {'Value':>10} {'SLO Pass':>10}")
print("-" * 80)
for r in rows:
    print(f"{r['policy_or_condition']:<20} {r['metric']:<36} {r['value']:>10} {r['slo_pass']:>10}")
    if r["extra"]:
        print(f"{'':20} {r['extra']}")
print()
print(f"Written: {out_path}")
PYEOF

echo ""

# ── Heterogeneous ablation ────────────────────────────────────────────────────
if (( GPU_CLASS_COUNT >= 2 )); then
  echo "=== Heterogeneous Ablation (UNLOCKED: ${GPU_CLASS_COUNT} classes) ==="
  echo ""
  echo "Comparing RAGL planner on homogeneous vs heterogeneous GPU sets:"
  echo "  Metrics: retained_work_pct, capacity_deficit, readiness_latency_ms"
  echo ""

  # Read profiles per class and compute cross-class b_i spread
  python3 - "$RESULTS_DIR" <<'PYEOF'
import csv, glob, os, statistics, sys

results_dir = sys.argv[1]
profiles_dir = os.path.join(os.path.dirname(results_dir), "profiles")

classes = {}
for class_dir in sorted(glob.glob(os.path.join(profiles_dir, "*"))):
    cls = os.path.basename(class_dir)
    csv_path = os.path.join(class_dir, "readiness-stages.csv")
    if not os.path.exists(csv_path):
        continue
    with open(csv_path) as f:
        rows = [r for r in csv.DictReader(f) if r.get("b_i_ms")]
    if rows:
        b_vals = [float(r["b_i_ms"]) for r in rows]
        classes[cls] = {
            "b_i_median": statistics.median(b_vals),
            "b_i_p95":    sorted(b_vals)[min(int(len(b_vals)*0.95), len(b_vals)-1)],
            "n":          len(b_vals),
        }

if len(classes) < 2:
    print("  Need readiness-stages.csv for >= 2 classes to run heterogeneous analysis.")
    print("  Run phase1-profile.sh --pass 2 for each GPU class first.")
    sys.exit(0)

print(f"  {'Class':<8} {'b_i median (ms)':>16} {'b_i p95 (ms)':>14} {'n':>5}")
print("  " + "-" * 48)
for cls, v in sorted(classes.items()):
    print(f"  {cls:<8} {v['b_i_median']:>16.1f} {v['b_i_p95']:>14.1f} {v['n']:>5}")

b_medians = [v["b_i_median"] for v in classes.values()]
spread_pct = (max(b_medians) - min(b_medians)) / max(b_medians) * 100
print(f"\n  b_i spread across classes: {spread_pct:.1f}%")
print("  (Higher spread → larger RAGL advantage over homogeneous-only ordering)")
PYEOF

else
  echo "=== Heterogeneous Ablation (LOCKED: need >= 2 GPU classes) ==="
  echo ""
  echo "Current inventory has ${GPU_CLASS_COUNT} class(es)."
  echo "To unlock: add a second GPU class to gpu-inventory.yaml, e.g.:"
  echo ""
  echo "  gpu_classes:"
  echo "    - class_id: M"
  echo "      model: \"RTX 2080 Ti\""
  echo "      vram_gb: 11"
  echo "      tdp_w: 250"
  echo "      cuda_compute: \"7.5\""
  echo ""
  echo "Then re-run: phase1-profile.sh, phase2-handoff.sh, phase3-slo.sh,"
  echo "             phase4-training.sh, and finally this script with --hetero-check."
fi
