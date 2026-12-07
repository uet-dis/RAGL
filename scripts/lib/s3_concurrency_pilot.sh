#!/usr/bin/env bash
# s3_concurrency_pilot.sh — operator side (todo.md P0.2 revision, pilot A).
# Downloads the 3.97 GB qwen25-3b shard from SeaweedFS to memory (no disk writes) from 1, 2 or
# 3 nodes at once. Each node waits until a shared wall-clock start time, so starts align to
# clock skew rather than SSH setup time. Tests the paper's "one serial staging server".
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$SCRIPT_DIR/lib/ssh.sh"
OUT="$1"; REPS="${REPS:-2}"; mkdir -p "$OUT"
OBJ=qwen25-3b/model-00001-of-00002.safetensors
for n in serving-worker-gpu-1 serving-worker-gpu-2 serving-worker-gpu-3; do
  node_scp $n "$SCRIPT_DIR/lib/s3bench.py" :ragl-s3bench.py
  node_ssh $n "date +%s.%N" | awk -v n=$n -v l=$(date +%s.%N) '{printf "clock %s skew_vs_operator=%.3f s\n", n, $1-l}' >> "$OUT/clocks.txt"
done
run_set() {  # run_set <label> <node...>
  local label=$1; shift
  for r in $(seq 1 $REPS); do
    local start=$(( $(date +%s) + 8 ))
    for n in "$@"; do
      node_ssh $n "while [ \$(date +%s) -lt $start ]; do sleep 0.05; done; docker run --rm --network host -v \$HOME/ragl-s3bench.py:/s3bench.py --entrypoint python ragl-train:latest /s3bench.py down ragl-models $OBJ 1" \
        | sed "s/^/{\"set\":\"$label\",\"rep\":$r,\"node\":\"$n\",\"res\":/; s/\$/}/" >> "$OUT/runs.jsonl" &
    done
    wait
    sleep 3
  done
}
run_set solo-gpu1 serving-worker-gpu-1
run_set solo-gpu2 serving-worker-gpu-2
run_set solo-gpu3 serving-worker-gpu-3
run_set pair-gpu1-gpu2 serving-worker-gpu-1 serving-worker-gpu-2
run_set pair-gpu1-gpu3 serving-worker-gpu-1 serving-worker-gpu-3
run_set all3 serving-worker-gpu-1 serving-worker-gpu-2 serving-worker-gpu-3
