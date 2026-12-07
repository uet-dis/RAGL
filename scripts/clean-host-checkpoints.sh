#!/usr/bin/env bash
# clean-host-checkpoints.sh — delete leftover trainer checkpoints in /tmp/ragl-checkpoints/ on
# every inventory GPU node (bug #41: phase2 never removed them; gpu-1's disk crossed the
# kubelet's 85 % image-GC threshold and the vLLM image was evicted between runs).
#
#   bash scripts/clean-host-checkpoints.sh        # from RAGL/experiment/
#
# Refuses to run while anything may still use a checkpoint: a ragl.io/lease on any node, an
# ISVC in namespace ragl, or a live_run.py / live_batch.py / phase2-handoff.sh on this machine.
# Touches nothing outside /tmp/ragl-checkpoints/. Files are root-owned (written by the trainer
# container), so they are removed from a ragl-train container, as phase2's EXIT trap does.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source scripts/lib/ssh.sh
source scripts/lib/kc.sh

leases=$(kc get nodes -o jsonpath='{range .items[*]}{.metadata.name}={.metadata.labels.ragl\.io/lease}{"\n"}{end}' \
         | grep -v '=$' || true)
[[ -z "$leases" ]] || { echo "refusing: node leases held: ${leases}" >&2; exit 1; }
isvcs=$(kc get isvc -n ragl -o name)
[[ -z "$isvcs" ]] || { echo "refusing: ISVCs present in ragl: ${isvcs}" >&2; exit 1; }
if pgrep -f '^[^ ]*python[0-9.]* scripts/live_(run|batch)\.py' >/dev/null \
   || pgrep -f '^bash [^ ]*phase2-handoff\.sh' >/dev/null; then
  echo "refusing: a live run / batch / handoff is running on this machine" >&2; exit 1
fi

for n in $(python3 -c 'import yaml; print(" ".join(x["hostname"] for x in yaml.safe_load(open("gpu-inventory.yaml"))["nodes"]))'); do
  echo "== ${n}"
  node_ssh "$n" 'set -e
    d=/tmp/ragl-checkpoints
    [ -d "$d" ] || { echo "  no $d"; exit 0; }
    echo "  before: $(ls "$d" | wc -l) dirs, $(du -sh "$d" | cut -f1); disk $(df -h / | awk "NR==2{print \$5}")"
    docker run --rm -v "$d":/c --entrypoint sh ragl-train:latest -c "rm -rf /c/* /c/.[!.]*"
    echo "  after:  $(ls "$d" | wc -l) dirs; disk $(df -h / | awk "NR==2{print \$5}")"' 2>&1 | grep -v gssapi || true
done
