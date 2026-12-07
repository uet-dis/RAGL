#!/usr/bin/env bash
# fence_quarantine_test.sh — negative test of the CUDA fence (P0.3 revision, todo.md #3 bullet 3)
#
#   scripts/lib/fence_quarantine_test.sh NODE [GPU_ID] [FENCE_TIMEOUT_S]
#
# Starts a foreign CUDA process on the GPU (a container that is not the training lease's
# trainer, standing in for a leftover user process), then runs one phase2 handoff. The trainer
# is recalled and removed as usual, but the foreign context survives, so the fence must never
# turn clean. Passes only if all of these hold afterwards:
#   - phase2 exits 3 (quarantine), not 0 and not a generic failure
#   - the op log has a `quarantined` event naming the foreign container, and no isvc_applied
#   - the node is still cordoned, with ragl.experiment/owner=quarantined
#   - no InferenceService for the op exists
# Then it cleans up: removes the foreign container, deletes the kept checkpoint, uncordons.
set -euo pipefail

NODE="${1:?usage: fence_quarantine_test.sh NODE [GPU_ID] [FENCE_TIMEOUT_S]}"
GPU_ID="${2:-0}"; FENCE_TIMEOUT="${3:-20}"
LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS="${LIB}/.."
LOGS_DIR="${LOGS_DIR:-${SCRIPTS}/../logs}"
source "${LIB}/ssh.sh"
kc() { kubectl --context=serving-cluster "$@"; }

OP="fence-neg-$(date +%s)"
ROGUE="ragl-rogue-${OP}"
ISVC="ragl-${OP}"
fail=0
check() { if eval "$2"; then echo "PASS  $1"; else echo "FAIL  $1"; fail=1; fi; }

echo "== ${OP}: foreign CUDA context ${ROGUE} on ${NODE} gpu ${GPU_ID}"
node_ssh "$NODE" "docker run -d --name ${ROGUE} --gpus device=${GPU_ID} --entrypoint python \
  ragl-train:latest -c 'import torch, time; x = torch.ones(1, device=\"cuda\"); print(\"rogue up\", flush=True); time.sleep(3600)'" >/dev/null
until node_ssh "$NODE" "docker logs ${ROGUE} 2>&1 | grep -q 'rogue up'"; do sleep 1; done

set +e
"${SCRIPTS}/phase2-handoff.sh" --node "$NODE" --op-id "$OP" --gpu-id "$GPU_ID" \
  --isvc-name "$ISVC" --fence-timeout "$FENCE_TIMEOUT" --train-batch 32
rc=$?
set -e

LOG="${LOGS_DIR}/${OP}.jsonl"
echo "== checks (phase2 exit ${rc}, log ${LOG})"
check "phase2 exit code is 3 (quarantine)" '[[ $rc == 3 ]]'
check "quarantined event names ${ROGUE}" \
  "grep '\"stage\": \"quarantined\"' '$LOG' | grep -q '${ROGUE}'"
check "no isvc_applied event" "! grep -q '\"stage\": \"isvc_applied\"' '$LOG'"
check "node still cordoned" \
  "[[ \$(kc get node $NODE -o jsonpath='{.spec.unschedulable}') == true ]]"
check "node owner annotation = quarantined" \
  "[[ \$(kc get node $NODE -o jsonpath='{.metadata.annotations.ragl\.experiment/owner}') == quarantined ]]"
check "no InferenceService ${ISVC}" "! kc get isvc -n ragl '$ISVC' >/dev/null 2>&1"

echo "== cleanup (manual operator release)"
node_ssh "$NODE" "docker rm -f ${ROGUE} >/dev/null" || true
EP="$(kc -n minio get svc minio -o jsonpath='{.spec.clusterIP}'):9000"
node_ssh "$NODE" "docker run --rm --network host -e MINIO_ENDPOINT=http://${EP} \
  -e MINIO_ACCESS_KEY=\${MINIO_ACCESS_KEY:-minioadmin} -e MINIO_SECRET_KEY=\${MINIO_SECRET_KEY:-minioadmin} \
  --entrypoint bash ragl-train:latest /app/delete_checkpoint.sh ragl-checkpoints ${OP}" >/dev/null \
  || echo "warning: could not delete checkpoint ragl-checkpoints/${OP}"
kc uncordon "$NODE"
exit $fail
