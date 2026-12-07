#!/usr/bin/env bash
# phase0-setup.sh — verify all prerequisites before running any experiment phase.
# Usage: ./phase0-setup.sh [--dry-run]
#
# Exits 0 only when every check passes. Safe to re-run; does not modify state.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INVENTORY="${INVENTORY:-${SCRIPT_DIR}/../gpu-inventory.yaml}"
source "${SCRIPT_DIR}/lib/inventory.sh"
source "${SCRIPT_DIR}/lib/minio.sh"

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

SSH_CONNECT_TIMEOUT="${SSH_CONNECT_TIMEOUT:-5}"
source "${SCRIPT_DIR}/lib/ssh.sh"

pass=0; fail=0; skip=0

_ssh() { node_ssh "$@" 2>/dev/null; }

check() {
  local name="$1"; shift
  if $DRY_RUN; then
    echo "DRY-RUN: $name"; skip=$((skip + 1)); return
  fi
  if eval "$@" >/dev/null 2>&1; then
    echo "PASS: $name"; pass=$((pass + 1))
  else
    echo "FAIL: $name"; fail=$((fail + 1))
  fi
}

check_output() {
  local name="$1" cmd="$2" expected="$3"
  if $DRY_RUN; then
    echo "DRY-RUN: $name (expect: $expected)"; skip=$((skip + 1)); return
  fi
  local actual
  actual=$(eval "$cmd" 2>/dev/null || true)
  if [[ "$actual" == *"$expected"* ]]; then
    echo "PASS: $name"; pass=$((pass + 1))
  else
    echo "FAIL: $name (got: ${actual:-(empty)})"; fail=$((fail + 1))
  fi
}

NAMESPACE=$(inv_namespace)

echo "=== Phase 0: Prerequisites Check ==="
echo "Inventory : $INVENTORY"
echo "Namespace : $NAMESPACE"
echo ""

# ── 1. Cluster connectivity ───────────────────────────────────────────────────
echo "-- Cluster --"
check "kubectl cluster reachable" \
  "kubectl --context=serving-cluster cluster-info"

check "namespace $NAMESPACE exists" \
  "kubectl --context=serving-cluster get namespace '$NAMESPACE'"

check "kserve namespace exists" \
  "kubectl --context=serving-cluster get namespace kserve"

check "KServe controller running" \
  "kubectl --context=serving-cluster get deploy -n kserve kserve-controller-manager \
     -o jsonpath='{.status.readyReplicas}' | grep -q '[1-9]'"

check "poc-transformers-runtime ClusterServingRuntime present" \
  "kubectl --context=serving-cluster get clusterservingruntime poc-transformers-runtime"

# ── 2. GPU nodes ─────────────────────────────────────────────────────────────
echo ""
echo "-- GPU nodes --"
while IFS='|' read -r hostname gpu_class gpu_id; do
  check "node $hostname Ready" \
    "kubectl --context=serving-cluster get node '$hostname' \
       -o jsonpath='{.status.conditions[?(@.type==\"Ready\")].status}' | grep -qx True"

  check "node $hostname not cordoned" \
    "kubectl --context=serving-cluster get node '$hostname' \
       -o jsonpath='{.spec.unschedulable}' | { read -r u || true; [ \"\$u\" != true ]; }"

  check "node $hostname: nvidia.com/gpu allocatable" \
    "kubectl --context=serving-cluster get node '$hostname' \
       -o jsonpath='{.status.allocatable.nvidia\\.com/gpu}' | grep -qE '[0-9]'"
done < <(inv_nodes)

# ── 3. SSH access to GPU nodes ───────────────────────────────────────────────
echo ""
echo "-- SSH access --"
while IFS='|' read -r hostname gpu_class gpu_id; do
  if ! node_has_ssh "$hostname"; then
    echo "SKIP: no ssh block in inventory for $hostname"; skip=$((skip + 1)); continue
  fi
  check "SSH to $hostname" \
    "_ssh '$hostname' 'echo ok'"
done < <(inv_nodes)

# ── 4. Docker on GPU nodes ───────────────────────────────────────────────────
echo ""
echo "-- Docker --"
while IFS='|' read -r hostname gpu_class gpu_id; do
  node_has_ssh "$hostname" || continue

  check "docker installed on $hostname" \
    "_ssh '$hostname' 'docker --version'"

  check "nvidia container runtime on $hostname" \
    "_ssh '$hostname' 'docker info 2>&1 | grep -q nvidia'"

  check "ragl-train:latest image on $hostname" \
    "_ssh '$hostname' 'docker image inspect ragl-train:latest'"
done < <(inv_nodes)

# ── 5. NVIDIA on GPU nodes ───────────────────────────────────────────────────
echo ""
echo "-- NVIDIA --"
while IFS='|' read -r hostname gpu_class gpu_id; do
  node_has_ssh "$hostname" || continue

  check "nvidia-smi works on $hostname" \
    "_ssh '$hostname' 'nvidia-smi -L'"

  check "GPU $gpu_id free on $hostname (no active CUDA procs)" \
    "_ssh '$hostname' \
      \"nvidia-smi -i $gpu_id --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | grep -q '^0$'\""

  # HAMi reservations don't show up as host processes: a pod holding a GPU slot can sit idle.
  check "GPU on $hostname not reserved by any pod (HAMi slots)" \
    "kubectl --context=serving-cluster get pods -A --field-selector spec.nodeName=$hostname \
       -o json | jq -e '[.items[] | select(.status.phase==\"Running\" or .status.phase==\"Pending\")
         | .spec.containers[] | select(.resources.limits[\"nvidia.com/gpu\"] != null)] | length == 0' >/dev/null"
done < <(inv_nodes)

# ── 6. NTP clock sync ────────────────────────────────────────────────────────
echo ""
echo "-- Clock sync (cross-host timestamp accuracy) --"
while IFS='|' read -r hostname gpu_class gpu_id; do
  node_has_ssh "$hostname" || continue

  check "NTP synced on $hostname" \
    "_ssh '$hostname' 'chronyc tracking 2>/dev/null | grep -q \"System time\"'"

  # Print skew for human review (not a pass/fail gate)
  if ! $DRY_RUN; then
    skew=$(_ssh "$hostname" \
      "chronyc tracking 2>/dev/null | grep 'System time' | awk '{print \$4, \$5}'" 2>/dev/null || echo "unknown")
    echo "      clock skew on $hostname: $skew"
  fi
done < <(inv_nodes)

# ── 7. MinIO ─────────────────────────────────────────────────────────────────
echo ""
echo "-- MinIO --"
MINIO_EP=$(inv_model_store_endpoint)
MODEL_BUCKET=$(inv_model_store_bucket)
CKPT_BUCKET=$(inv_checkpoint_bucket)

check "S3 store pod running" \
  "kubectl --context=serving-cluster get pod -n minio -l app=minio \
     -o jsonpath='{.items[0].status.phase}' | grep -q Running"

# The in-cluster endpoint doesn't resolve from the operator machine; go through a port-forward.
$DRY_RUN || minio_port_forward_start || true
MINIO_LOCAL_EP="${MINIO_LOCAL_EP:-127.0.0.1:${MINIO_LOCAL_PORT}}"

check "S3 API reachable ($MINIO_EP via $MINIO_LOCAL_EP)" \
  "curl -sf --max-time 5 'http://${MINIO_LOCAL_EP}/healthz'"

for bucket in "$MODEL_BUCKET" "$CKPT_BUCKET"; do
  check "bucket $bucket exists" \
    "python3 -c \"
import os; from minio import Minio
c = Minio('$MINIO_LOCAL_EP', access_key=os.environ.get('MINIO_ACCESS_KEY','minioadmin'),
          secret_key=os.environ.get('MINIO_SECRET_KEY','minioadmin'), secure=False)
assert c.bucket_exists('$bucket')
\""
done

# ── 8. KServe S3 credentials in experiment namespace ─────────────────────────
echo ""
echo "-- KServe S3 credentials --"
check "ragl-minio-s3-secret in namespace $NAMESPACE" \
  "kubectl --context=serving-cluster get secret ragl-minio-s3-secret -n '$NAMESPACE'"

check "ragl-s3-sa ServiceAccount in namespace $NAMESPACE" \
  "kubectl --context=serving-cluster get serviceaccount ragl-s3-sa -n '$NAMESPACE'"

# ── 9. Local tooling ─────────────────────────────────────────────────────────
echo ""
echo "-- Local tools --"
check "python3 available" "python3 --version"
check "python3 yaml module" "python3 -c 'import yaml'"
check "python3 minio module" "python3 -c 'from minio import Minio'"
check "kubectl available" "kubectl version --client"
check "envsubst available" "envsubst --version"
check "curl available" "curl --version"

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "=============================="
if $DRY_RUN; then
  echo "Dry-run: ${skip} checks listed, 0 executed"
  echo "Run without --dry-run to execute checks"
else
  echo "Results: ${pass} passed, ${fail} failed, ${skip} skipped"
  if [[ $fail -gt 0 ]]; then
    echo "Fix the FAIL items above before running experiment phases."
    exit 1
  fi
  echo "All checks passed. Ready to run Phase 1."
fi
