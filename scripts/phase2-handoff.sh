#!/usr/bin/env bash
# phase2-handoff.sh — one real Docker→KServe GPU handoff, timed stage by stage (todo.md #2, #3)
#
# Usage:
#   ./phase2-handoff.sh --node HOSTNAME --op-id ID --gpu-id N
#       [--isvc-name NAME] [--verify-resume] [--timing-only] [--recall-barrier DIR] [--dry-run]
#       [--runtime transformers|vllm] [--model NAME] [--train-batch N] [--fence-timeout S]
#
# --isvc-name:     InferenceService to create (default ragl-<model>). Concurrent handoffs on
#                  different nodes need distinct names.
# --verify-resume: after the timed window, prove the persisted checkpoint is recoverable:
#                  download it from S3 into a CPU-only container on the node, resume training
#                  for 5 steps, and check it continued from the saved step (todo.md #3).
# --timing-only:   print a single JSON object on stdout: {stage: timestamp_ns, ..., "_meta": {...}}.
#                  Used by phase1-profile.sh pass 2. Human logs go to stderr either way.
# --recall-barrier: at steady state, touch DIR/<node>.ready and hold the recall until DIR/go
#                  exists. Lets phase1-profile.sh pass 2c recall N nodes at the same instant;
#                  without it each recall waits on its own trainer start-up and pulls drift apart.
# --stage-after FILE: wait for FILE to exist before applying the ISVC (gates the shared model
#                  pull in staging-order — T09 executor, eq:forward's serial b_i).
# --stage-done FILE: touch FILE once storage-initializer (the S3 model pull) completes, so the
#                  next node in staging order can be gated on it.
# --keep-checkpoint: skip deleting this op's S3 checkpoint prefix on exit (bug #27 default fix
#                  is to delete; use this to inspect a checkpoint after the run).
# --runtime:       serving runtime (default: the model's `runtime` in the inventory).
#                  vllm = k8s/ragl-vllm-runtime.yaml + isvc-ragl-vllm-template.yaml, warm-up via
#                  /v1/completions (P0.1 revision: serving = vLLM + qwen25-3b fp16).
#                  transformers = ragl-transformers-runtime + /infer (old setup, distilgpt2).
# --model:         serving model name from the inventory (default: models.serving[0]).
# --train-batch:   trainer batch size (default: models.training[0].batch_size = 32 since the
#                  P0.1 revision; the old pass 2 / T06 numbers used 4). Also used by --verify-resume.
# --fence-timeout: seconds the CUDA fence may stay dirty before the unit is quarantined
#                  (default 60).
#
# Quarantine (main.tex fig:ownership, "timeout is never evidence of device release"): if the
# fence still sees a compute process when --fence-timeout runs out, the node is claimed by
# owner=quarantined (epoch bump), left cordoned, no ISVC is applied, a `quarantined` event
# records the foreign PIDs and their containers, and the script exits 3. Releasing a
# quarantined node is a manual operator step (kill the process, uncordon).
#
# Emits every STAGE_* event in lib/events.sh to $LOGS_DIR/<op_id>.jsonl. Exits non-zero if any
# step fails; the caller deletes the ISVC (the EXIT trap only uncordons + removes the trainer).
#
# Timestamps come from where each stage actually happens, not from operator-side polls:
#   trainer JSON log (ts_ns)          quiesced, checkpoint_complete
#   GPU host `date +%s%N`             recall_signal, persist_*, source_stopped, cuda_fenced,
#                                     warmup_*
#   kubectl logs --timestamps         model_staging_*, runtime_init_complete
#   pod status startedAt (1s res.)    runtime_init_start
#   operator clock (1s polls)         ownership_transferred, isvc_applied, readiness_probe_passed
# Node-clock values are shifted onto the operator clock by the offset measured at start
# (min-RTT of 5 ssh round trips), so all events in one log share a time base.
#
# Ownership epoch (todo.md #3): the node carries annotations ragl.experiment/owner and
# ragl.experiment/ownership-epoch. Each owner change bumps the epoch with a compare-and-swap on
# the node's resourceVersion, so two concurrent writers can't both claim the same epoch.
# Events before the transfer carry the training epoch E, events after it carry E+1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INVENTORY="${INVENTORY:-${SCRIPT_DIR}/../gpu-inventory.yaml}"
LOGS_DIR="${LOGS_DIR:-${SCRIPT_DIR}/../logs}"
source "${SCRIPT_DIR}/lib/inventory.sh"
source "${SCRIPT_DIR}/lib/events.sh"
LOGTS="python3 ${SCRIPT_DIR}/lib/logts.py"

NODE=""; OP_ID=""; GPU_ID="0"; ISVC=""; BARRIER=""; DRY_RUN=false; TIMING_ONLY=false; VERIFY_RESUME=false
STAGE_AFTER=""; STAGE_DONE=""; KEEP_CHECKPOINT=false
RUNTIME=""; MODEL=""; TRAIN_BATCH=""; FENCE_TIMEOUT=60
while [[ $# -gt 0 ]]; do
  case "$1" in
    --node)          NODE="$2";   shift ;;
    --op-id)         OP_ID="$2";  shift ;;
    --gpu-id)        GPU_ID="$2"; shift ;;
    --isvc-name)     ISVC="$2";   shift ;;
    --verify-resume) VERIFY_RESUME=true ;;
    --dry-run)       DRY_RUN=true ;;
    --timing-only)   TIMING_ONLY=true ;;
    --recall-barrier) BARRIER="$2"; shift ;;
    --stage-after)   STAGE_AFTER="$2"; shift ;;
    --stage-done)    STAGE_DONE="$2";  shift ;;
    --keep-checkpoint) KEEP_CHECKPOINT=true ;;
    --runtime)       RUNTIME="$2"; shift ;;
    --model)         MODEL="$2"; shift ;;
    --train-batch)   TRAIN_BATCH="$2"; shift ;;
    --fence-timeout) FENCE_TIMEOUT="$2"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
  shift
done

[[ -z "$NODE"  ]] && { echo "ERROR: --node required"   >&2; exit 1; }
[[ -z "$OP_ID" ]] && { echo "ERROR: --op-id required"  >&2; exit 1; }

[[ -z "$MODEL" ]] && MODEL=$(inv_serving_model_name)
[[ -z "$RUNTIME" ]] && RUNTIME=$(inv_serving_model_runtime "$MODEL")
[[ -z "$TRAIN_BATCH" ]] && TRAIN_BATCH=$(inv_training_batch_size)
NAMESPACE=$(inv_namespace)
[[ -z "$ISVC" ]] && ISVC="ragl-${MODEL}"
case "$RUNTIME" in
  transformers)
    ISVC_TEMPLATE="isvc-ragl-template.yaml"; LOADED_RE='model-server:loaded '
    WARMUP_PATH="/infer"; WARMUP_BODY='{"text": "the model is warming up"}'; WARMUP_KEY='"result"' ;;
  vllm)
    # uvicorn prints this once the engine is built and the API server is listening.
    ISVC_TEMPLATE="isvc-ragl-vllm-template.yaml"; LOADED_RE='Application startup complete'
    WARMUP_PATH="/v1/completions"
    WARMUP_BODY="{\"model\": \"${ISVC}\", \"prompt\": \"the model is warming up\", \"max_tokens\": 16}"
    WARMUP_KEY='"choices"' ;;
  *) echo "ERROR: --runtime must be transformers or vllm" >&2; exit 1 ;;
esac

# Human log goes to stderr so --timing-only stdout stays clean JSON
hlog() { $TIMING_ONLY || echo "[$(date -u +%H:%M:%S)] $*" >&2; }
die()  { echo "ERROR: $*" >&2; exit 1; }

if $DRY_RUN; then
  cat >&2 <<EOF
DRY RUN — handoff ${OP_ID} on ${NODE} gpu=${GPU_ID}, ISVC ${NAMESPACE}/${ISVC}
  runtime ${RUNTIME}, model ${MODEL}, trainer batch ${TRAIN_BATCH}
  0  cordon ${NODE}; claim owner=training (epoch E)
  1  docker run ragl-train on gpu ${GPU_ID}; wait for first throughput log line
  2  SIGTERM                                       -> recall_signal
  3  wait for trainer quiesce + resumable checkpoint -> quiesced, checkpoint_complete
     upload to S3 bucket $(inv_checkpoint_bucket)/${OP_ID}   -> persist_start, checkpoint_persisted
  4  docker stop/rm; nvidia-smi fence               -> source_stopped, cuda_fenced
     (dirty after ${FENCE_TIMEOUT}s -> owner=quarantined, stay cordoned, exit 3)
  5  claim owner=serving (epoch E+1); uncordon      -> ownership_transferred
$([[ -n "$STAGE_AFTER" ]] && echo "     wait for staging gate: ${STAGE_AFTER}")
  6  apply ISVC pinned to ${NODE}                    -> isvc_applied
     storage-initializer logs                       -> model_staging_start/complete
$([[ -n "$STAGE_DONE" ]] && echo "     touch staging-done gate: ${STAGE_DONE}")
     kserve-container start + "${LOADED_RE}" log line -> runtime_init_start/complete
  7  ISVC Ready                                     -> readiness_probe_passed
  8  $(inv_warmup_count) warm-up ${WARMUP_PATH} requests, all must succeed -> warmup_start/complete
$($VERIFY_RESUME && echo "  9  resume from S3 checkpoint on CPU, +5 steps")
EOF
  exit 0
fi

# ── SSH: one multiplexed connection per node ─────────────────────────────────
# ControlMaster keeps one TCP+auth session open, so each _ssh costs one RTT instead of a
# full handshake. That matters for the clock-offset measurement and the 1s polls below.
NODE_SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=/tmp/ragl-ssh-%r@%h:%p" -o ControlPersist=60)
source "${SCRIPT_DIR}/lib/ssh.sh"
node_has_ssh "$NODE" || die "no ssh block in inventory for ${NODE}"

_ssh() { node_ssh "$NODE" "$@"; }
source "${SCRIPT_DIR}/lib/kc.sh"   # kc: kubectl with request timeout + transport retry (bug #34)

CKPT_BUCKET=$(inv_checkpoint_bucket)
MODEL_BUCKET=$(inv_model_store_bucket)
# inv_model_store_endpoint() is the in-cluster DNS name, which only resolves inside the pod
# network. Uploads run from the GPU host's Docker network, so they need the ClusterIP.
MINIO_EP="$(kc -n minio get svc minio -o jsonpath='{.spec.clusterIP}'):9000"
FENCE_POLL=$(inv_fence_poll_interval)
FENCE_STABLE=$(inv_fence_stable_polls)
WARMUP_COUNT=$(inv_warmup_count)
STEADY_TIMEOUT="${STEADY_TIMEOUT:-600}"
CONTAINER="ragl-train-${OP_ID}"
CKPT_HOST_DIR="/tmp/ragl-checkpoints/${OP_ID}"
# Persistent HF cache on the host: the trainer downloads IMDb + distilbert once, not every
# rep. Doesn't touch p_i (recall is only sent at steady state), it just saves wall time.
HF_CACHE_HOST="\$HOME/ragl-hf-cache"
MINIO_ENV="-e MINIO_ENDPOINT='http://${MINIO_EP}' \
  -e MINIO_ACCESS_KEY=\${MINIO_ACCESS_KEY:-minioadmin} \
  -e MINIO_SECRET_KEY=\${MINIO_SECRET_KEY:-minioadmin}"

mkdir -p "$LOGS_DIR"
# The delete script is mounted from the repo, not taken from the image: images built before
# the Dockerfile change (gpu-2/gpu-3) don't contain it, and their checkpoints would pile up.
DELETE_CKPT_HOST="/tmp/ragl-delete_checkpoint.sh"
node_scp "$NODE" "${SCRIPT_DIR}/../training/delete_checkpoint.sh" ":${DELETE_CKPT_HOST}" >/dev/null \
  || die "could not copy delete_checkpoint.sh to ${NODE}"

# ── Clock offset: node − operator ────────────────────────────────────────────
CLOCK_OFFSET_NS=0; CLOCK_RTT_NS=999999999999
_ssh true  # open the control connection so the samples below measure one RTT each
for _ in 1 2 3 4 5; do
  t0=$(date +%s%N); n=$(_ssh 'date +%s%N'); t1=$(date +%s%N)
  if (( t1 - t0 < CLOCK_RTT_NS )); then
    CLOCK_RTT_NS=$(( t1 - t0 )); CLOCK_OFFSET_NS=$(( n - (t0 + t1) / 2 ))
  fi
done
hlog "clock: node−operator offset $(( CLOCK_OFFSET_NS / 1000000 ))ms (rtt $(( CLOCK_RTT_NS / 1000000 ))ms)"
to_op() { echo $(( $1 - CLOCK_OFFSET_NS )); }
# Node-clock events are placed on the operator clock to within half the min RTT (the offset
# sample's worst case); operator-polled events (ownership_transferred, isvc_applied,
# readiness_probe_passed) add up to 1 s of poll granularity on top.
CLOCK_ERR_NS=$(( CLOCK_RTT_NS / 2 ))

# ── Identity: GPU UUID + model digest (main.tex l.253/l.533; outside the timed window) ──
GPU_UUID=$(_ssh "nvidia-smi -i ${GPU_ID} --query-gpu=uuid --format=csv,noheader" | tr -d ' ')
[[ "$GPU_UUID" == GPU-* ]] || die "could not read the UUID of gpu ${GPU_ID} on ${NODE}"
# S3 has no content hash for multipart objects, so the model digest is sha256 over the sorted
# "key size etag" listing of the prefix the storage-initializer pulls: it changes if any file
# is replaced, added or removed.
MODEL_DIGEST=$(_ssh "docker run --rm --network host ${MINIO_ENV} --entrypoint python ragl-train:latest -c \"
import hashlib, os
from minio import Minio
c = Minio(os.environ['MINIO_ENDPOINT'].split('//')[-1], access_key=os.environ['MINIO_ACCESS_KEY'],
          secret_key=os.environ['MINIO_SECRET_KEY'], secure=False)
rows = sorted(f'{o.object_name} {o.size} {o.etag}' for o in c.list_objects('${MODEL_BUCKET}', prefix='${MODEL}/', recursive=True))
assert rows, 'no objects under ${MODEL_BUCKET}/${MODEL}/'
print('sha256:' + hashlib.sha256(chr(10).join(rows).encode()).hexdigest(), len(rows))
\"") || die "could not list s3://${MODEL_BUCKET}/${MODEL}/ for the model digest"
MODEL_FILES=${MODEL_DIGEST#* }; MODEL_DIGEST=${MODEL_DIGEST% *}
hlog "identity: ${NODE}/gpu${GPU_ID} = ${GPU_UUID}; model ${MODEL} ${MODEL_DIGEST} (${MODEL_FILES} files)"

# ── Events ───────────────────────────────────────────────────────────────────
EPOCH=0
declare -A TIMESTAMPS=()
record() {
  # record <stage_const> <ts_ns on operator clock, "" = now> [metadata_json]
  local stage="$1" ts="${2:-}" meta="${3-}"
  [[ -z "$meta" ]] && meta='{}'   # not ${3:-{}} — bash would append a stray } to a given $3
  [[ -z "$ts" ]] && ts=$(event_timestamp_ns)
  TIMESTAMPS["$stage"]="$ts"
  emit_event "$OP_ID" "${NODE}/gpu${GPU_ID}" "$EPOCH" "$stage" "ok" "$meta" "$ts"
}

claim_gpu() {
  # claim_gpu <owner> — CAS-bump the node's ownership epoch, set EPOCH to the new value.
  local owner="$1" rv cur
  for _ in 1 2 3; do
    # here-string, not < <(...): jsonpath prints no trailing newline, so read would return 1
    read -r rv cur <<<"$(kc get node "$NODE" -o \
      jsonpath='{.metadata.resourceVersion} {.metadata.annotations.ragl\.experiment/ownership-epoch}')"
    # A failed read (API unreachable after kc's retries) must not become "epoch 0" with no CAS.
    [[ -n "$rv" ]] || continue
    [[ "$cur" =~ ^[0-9]+$ ]] || cur=0
    if kc annotate node "$NODE" --overwrite --resource-version="$rv" \
         "ragl.experiment/owner=${owner}" "ragl.experiment/ownership-epoch=$(( cur + 1 ))" \
         "ragl.experiment/owner-op=${OP_ID}" >/dev/null 2>&1; then
      EPOCH=$(( cur + 1 ))
      hlog "  ownership: ${NODE} -> ${owner}, epoch ${EPOCH}"
      return 0
    fi
  done
  die "could not claim ${NODE} for ${owner} (resourceVersion kept changing)"
}

# ── Step 0: Cordon + claim for training ──────────────────────────────────────
# Ownership is exclusive (Docker xor Kubernetes): without the cordon the scheduler could
# place a GPU pod on ${NODE} while training still holds the device.
hlog "Step 0: cordon ${NODE}"
kc cordon "$NODE" >&2

# Safety net, keyed on flags rather than $?: on SIGTERM/SIGINT/SIGHUP bash runs the EXIT trap
# with $? == 0 (bug #16). SIGKILL can't be trapped — recover by hand.
_NODE_CORDONED_BY_US=true
_TRAINER_LIVE=false
_CKPT_PERSISTED=false
_cleanup_on_exit() {
  if $_TRAINER_LIVE; then _ssh "docker rm -f ${CONTAINER}" >/dev/null 2>&1 || true; fi
  if $_NODE_CORDONED_BY_US; then kc uncordon "$NODE" >&2 2>/dev/null || true; fi
  # bug #27: every handoff uploaded a checkpoint and nothing ever deleted it, filling
  # SeaweedFS after a few dozen runs. Delete this op's prefix unless asked to keep it.
  if $_CKPT_PERSISTED && ! $KEEP_CHECKPOINT; then
    _ssh "docker run --rm --network host ${MINIO_ENV} -v ${DELETE_CKPT_HOST}:/app/delete_checkpoint.sh:ro \
      --entrypoint bash ragl-train:latest /app/delete_checkpoint.sh '${CKPT_BUCKET}' '${OP_ID}'" >&2 2>/dev/null \
      || hlog "  warning: checkpoint delete failed for ${CKPT_BUCKET}/${OP_ID} (left in place)"
  fi
  # bug #41: the host-side copy was never deleted either (~0.7 GB per op). On gpu-1 it pushed
  # the disk past the kubelet's 85 % image-GC threshold, so the idle vLLM image was evicted and
  # re-pulled (~5 min) by the next handoff. Files are root-owned (written by the trainer
  # container), so remove them from a container too. Kept with the S3 copy when asked.
  if ! $KEEP_CHECKPOINT; then
    _ssh "[ ! -d ${CKPT_HOST_DIR} ] || docker run --rm -v /tmp/ragl-checkpoints:/c --entrypoint rm \
      ragl-train:latest -rf '/c/${OP_ID}'" >&2 2>/dev/null \
      || hlog "  warning: host checkpoint delete failed for ${NODE}:${CKPT_HOST_DIR} (left in place)"
  fi
}
trap _cleanup_on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

claim_gpu training

# ── Step 1: Training to steady state ─────────────────────────────────────────
hlog "Step 1: start training on ${NODE} gpu=${GPU_ID}"
_ssh "mkdir -p ${CKPT_HOST_DIR} ${HF_CACHE_HOST} && docker run -d --gpus device=${GPU_ID} \
  --name ${CONTAINER} -v ${CKPT_HOST_DIR}:/checkpoints \
  -v ${HF_CACHE_HOST}:/root/.cache/huggingface \
  ragl-train:latest --checkpoint-dir /checkpoints \
  --max-steps 9999 --batch-size ${TRAIN_BATCH} --log-interval 20" >&2
_TRAINER_LIVE=true

# Recall only once the trainer logs its first throughput line. A fixed sleep sent SIGTERM
# during dataset loading, where it isn't acted on until the first step, so p_i measured
# IMDb download + tokenization (~40s) instead of quiescence.
hlog "  waiting for steady state (first throughput log, ≤${STEADY_TIMEOUT}s)"
deadline=$(( $(date +%s) + STEADY_TIMEOUT ))
until _ssh "docker logs ${CONTAINER} 2>&1 | grep -q samples_per_sec"; do
  [[ "$(_ssh "docker inspect -f '{{.State.Running}}' ${CONTAINER}")" == "true" ]] || {
    _ssh "docker logs --tail 20 ${CONTAINER}" >&2 || true
    die "trainer exited before reaching steady state"
  }
  (( $(date +%s) < deadline )) || die "trainer not at steady state after ${STEADY_TIMEOUT}s"
  sleep 3
done

if [[ -n "$BARRIER" ]]; then
  hlog "  steady; waiting at recall barrier ${BARRIER}"
  touch "${BARRIER}/${NODE}.ready"
  until [[ -e "${BARRIER}/go" ]]; do
    (( $(date +%s) < deadline )) || die "recall barrier not released within ${STEADY_TIMEOUT}s"
    sleep 0.2
  done
fi

# ── Step 2: Recall ───────────────────────────────────────────────────────────
hlog "Step 2: recall (SIGTERM)"
# Take the timestamp on the node in the same command as the kill, so it's ssh-latency free.
t=$(_ssh "date +%s%N; docker kill --signal=SIGTERM ${CONTAINER} >/dev/null" | head -1)
record "$STAGE_RECALL_SIGNAL" "$(to_op "$t")" "{\"gpu_id\": \"${GPU_ID}\", \"gpu_uuid\": \"${GPU_UUID}\",
  \"train_batch\": ${TRAIN_BATCH}, \"clock_offset_ns\": ${CLOCK_OFFSET_NS}, \"clock_error_bound_ns\": ${CLOCK_ERR_NS},
  \"operator_poll_resolution_s\": 1}"

# ── Step 3a: Quiesce + checkpoint ────────────────────────────────────────────
hlog "Step 3a: waiting for checkpoint"
deadline=$(( $(date +%s) + 120 ))
until _ssh "docker logs ${CONTAINER} 2>&1 | grep -q '\"event\": \"checkpoint\"'"; do
  (( $(date +%s) < deadline )) || die "checkpoint not written within 120s"
  sleep 1
done
TRAIN_LOGS=$(_ssh "docker logs ${CONTAINER} 2>&1")
q=$($LOGTS trainer quiesce <<<"$TRAIN_LOGS") || die "trainer logged no quiesce record"
c=$($LOGTS trainer checkpoint <<<"$TRAIN_LOGS")
CKPT_STEP=$($LOGTS trainer-field checkpoint step <<<"$TRAIN_LOGS")
CKPT_BYTES=$($LOGTS trainer-field checkpoint bytes <<<"$TRAIN_LOGS")
[[ "$($LOGTS trainer-field checkpoint resumable <<<"$TRAIN_LOGS")" == "true" ]] \
  || die "checkpoint at step ${CKPT_STEP} is not resumable (no optimizer state)"
record "$STAGE_QUIESCED" "$(to_op "$q")" "{\"at_step\": ${CKPT_STEP}}"
record "$STAGE_CHECKPOINT_COMPLETE" "$(to_op "$c")" \
  "{\"step\": ${CKPT_STEP}, \"bytes\": ${CKPT_BYTES}, \"resumable\": true}"

# ── Step 3b: Persist to S3 ───────────────────────────────────────────────────
hlog "Step 3b: uploading checkpoint to ${CKPT_BUCKET}/${OP_ID}"
# upload_checkpoint.sh needs python3 + minio, which live in the ragl-train image, not on the
# host. --network host reaches the S3 store's ClusterIP. Upload output -> stderr; only the
# two node timestamps come back on stdout. set -e: no end timestamp if the upload fails.
up=$(_ssh "set -e; date +%s%N; docker run --rm --network host \
  -v '${CKPT_HOST_DIR}/final:/checkpoint:ro' ${MINIO_ENV} \
  --entrypoint bash ragl-train:latest \
  /app/upload_checkpoint.sh /checkpoint '${CKPT_BUCKET}' '${OP_ID}' >&2; date +%s%N") \
  || die "S3 upload failed — aborting before checkpoint_persisted"
record "$STAGE_PERSIST_START" "$(to_op "$(head -1 <<<"$up")")"
record "$STAGE_CHECKPOINT_PERSISTED" "$(to_op "$(tail -1 <<<"$up")")" \
  "{\"bucket\": \"${CKPT_BUCKET}\", \"prefix\": \"${OP_ID}\", \"bytes\": ${CKPT_BYTES}}"
_CKPT_PERSISTED=true

# ── Step 4: Source cleanup + CUDA fence ──────────────────────────────────────
hlog "Step 4a: removing trainer container"
t=$(_ssh "docker stop ${CONTAINER} >/dev/null 2>&1 || true; docker rm ${CONTAINER} >/dev/null; date +%s%N")
_TRAINER_LIVE=false
record "$STAGE_SOURCE_STOPPED" "$(to_op "$t")"

hlog "Step 4b: CUDA fence (${FENCE_STABLE} clean polls × ${FENCE_POLL}s)"
stable=0; fence_ts=""
deadline=$(( $(date +%s) + FENCE_TIMEOUT ))
while (( $(date +%s) < deadline )); do
  # one line: "<node ns> <compute processes on the GPU>"
  read -r t procs < <(_ssh "echo \$(date +%s%N) \$(nvidia-smi -i ${GPU_ID} \
    --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -vc '^\$')" \
    2>/dev/null || echo "0 1")
  if [[ "$procs" == "0" ]]; then
    (( stable++ )) || true
    fence_ts="$t"
    (( stable >= FENCE_STABLE )) && break
  else
    stable=0
    hlog "  fence: ${procs} process(es) still on GPU — resetting"
  fi
  sleep "$FENCE_POLL"
done
if (( stable < FENCE_STABLE )); then
  # Evidence: each foreign PID with its container (cgroup path names the docker container ID).
  FOREIGN=$(_ssh "for p in \$(nvidia-smi -i ${GPU_ID} --query-compute-apps=pid --format=csv,noheader); do
      c=\$(grep -o 'docker-[0-9a-f]\{12\}' /proc/\$p/cgroup 2>/dev/null | head -1 | cut -c8-)
      n=\$( [ -n \"\$c\" ] && docker inspect -f '{{.Name}}' \$c 2>/dev/null | tr -d / )
      echo \"\$p \${c:--} \${n:--}\"
    done" 2>/dev/null) || FOREIGN=""
  FOREIGN_JSON=$(python3 -c 'import json,sys; print(json.dumps([dict(zip(("pid","container_id","container"),l.split())) for l in sys.stdin if l.strip()]))' <<<"$FOREIGN")
  hlog "  fence still dirty after ${FENCE_TIMEOUT}s: ${FOREIGN:-unreadable} — QUARANTINE"
  claim_gpu quarantined
  emit_event "$OP_ID" "${NODE}/gpu${GPU_ID}" "$EPOCH" "$STAGE_QUARANTINED" "quarantined" \
    "{\"reason\": \"cuda_fence_timeout\", \"fence_timeout_s\": ${FENCE_TIMEOUT}, \"gpu_uuid\": \"${GPU_UUID}\", \"foreign_processes\": ${FOREIGN_JSON}}"
  # Neither domain gets the unit: keep the cordon (the EXIT trap would lift it) and never apply
  # the ISVC. The checkpoint stays too — training must be able to resume elsewhere.
  _NODE_CORDONED_BY_US=false; KEEP_CHECKPOINT=true
  echo "QUARANTINED: ${NODE}/gpu${GPU_ID} (epoch ${EPOCH}) left cordoned, owner=quarantined. Release by hand." >&2
  exit 3
fi
# Recorded at the last clean poll, when the fence is declared: waiting out the stable polls
# is the cost of fencing, so it belongs to this stage, not to the ownership handoff.
record "$STAGE_CUDA_FENCED" "$(to_op "$fence_ts")" "{\"stable_polls\": ${stable}}"

# ── Step 5: Ownership handoff ────────────────────────────────────────────────
hlog "Step 5: transfer ${NODE} to serving"
claim_gpu serving
kc uncordon "$NODE" >&2
_NODE_CORDONED_BY_US=false
deadline=$(( $(date +%s) + 60 ))
until kcp get node "$NODE" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}' 2>/dev/null \
      | grep -qE '[1-9]'; do
  (( $(date +%s) < deadline )) || die "GPU not advertised on ${NODE} within 60s"
  sleep 1
done
record "$STAGE_OWNERSHIP_TRANSFERRED" "" "{\"owner\": \"serving\"}"

# Staging gate (T09 executor, eq:forward): the planner's serial model assumes node k's
# shared model pull starts only after node pi[k-1]'s pull has finished. If nodes stage
# whenever they finish preparing, the measured run tests a different policy than the one
# planned (main.tex l.468). The gate sits at ISVC apply, one step before model_staging_start,
# so a gated node's pod-schedule + init-container-start latency (~1-3s warm) is included in
# its wait, not in model_pull itself.
if [[ -n "$STAGE_AFTER" ]]; then
  hlog "  staging gate: waiting for ${STAGE_AFTER}"
  deadline=$(( $(date +%s) + 600 ))
  until [[ -e "$STAGE_AFTER" ]]; do
    (( $(date +%s) < deadline )) || die "staging gate ${STAGE_AFTER} not released within 600s"
    sleep 0.2
  done
fi

# ── Step 6: KServe: schedule, stage, init ────────────────────────────────────
hlog "Step 6: applying InferenceService ${NAMESPACE}/${ISVC} on ${NODE}"
export RAGL_MODEL_NAME="$MODEL" RAGL_NAMESPACE="$NAMESPACE" RAGL_SA_NAME="ragl-s3-sa"
export RAGL_MINIO_BUCKET="$MODEL_BUCKET" RAGL_ISVC_NAME="$ISVC" RAGL_NODE="$NODE"
export RAGL_RECALL_START_NS="${TIMESTAMPS[$STAGE_RECALL_SIGNAL]}"
envsubst < "${SCRIPT_DIR}/../k8s/${ISVC_TEMPLATE}" | kc apply -f - >&2
record "$STAGE_ISVC_APPLIED" "" "{\"isvc\": \"${ISVC}\"}"

pod_jp() { kc get pod -n "$NAMESPACE" -l "serving.kserve.io/inferenceservice=${ISVC}" \
             -o jsonpath="{.items[0]$1}" 2>/dev/null; }
# Same read inside a 1 s poll loop: abandon a stalled request after 3 s (bug #40).
pod_jp_poll() { kcp get pod -n "$NAMESPACE" -l "serving.kserve.io/inferenceservice=${ISVC}" \
                  -o jsonpath="{.items[0]$1}" 2>/dev/null; }

hlog "  waiting for storage-initializer (model pull from S3)"
deadline=$(( $(date +%s) + 600 ))
polls=0
while :; do
  rc=0; reason=$(pod_jp_poll '.status.initContainerStatuses[0].state.terminated.reason') || rc=$?
  [[ "$reason" == "Completed" ]] && break
  # bug #42: one run polled 600 s without seeing a completed init container — log what we see.
  (( ++polls % 30 == 0 )) && hlog "  still waiting (poll ${polls}): reason='${reason}' rc=${rc}"
  [[ -n "$reason" ]] && die "storage-initializer terminated with ${reason}"
  (( $(date +%s) < deadline )) || die "model staging timed out after 600s"
  sleep 1
done
POD=$(pod_jp '.metadata.name')
SI_LOGS=$(kc logs -n "$NAMESPACE" "$POD" -c storage-initializer --timestamps)
s=$($LOGTS first <<<"$SI_LOGS"); e=$($LOGTS last <<<"$SI_LOGS")
record "$STAGE_MODEL_STAGING_START" "$(to_op "$s")" "{\"pod\": \"${POD}\"}"
record "$STAGE_MODEL_STAGING_COMPLETE" "$(to_op "$e")"
# Release the next node in staging order the moment this node's shared S3 pull is done —
# not at the end of the whole handoff (runtime_init/warm-up are private, main.tex l.465).
[[ -n "$STAGE_DONE" ]] && touch "$STAGE_DONE"

hlog "  waiting for model load in kserve-container"
deadline=$(( $(date +%s) + 900 ))
while :; do
  K_LOGS=$(kcp logs -n "$NAMESPACE" "$POD" -c kserve-container --timestamps 2>/dev/null) || true
  loaded=$($LOGTS match "$LOADED_RE" <<<"$K_LOGS") && break
  grep -q 'failed to load model' <<<"$K_LOGS" && { tail -20 <<<"$K_LOGS" >&2; die "model load failed"; }
  # A crashed runtime restarts and its log starts over — fail instead of timing a second load.
  [[ "$(pod_jp_poll '.status.containerStatuses[?(@.name=="kserve-container")].restartCount')" =~ ^[1-9] ]] && {
    kc logs -n "$NAMESPACE" "$POD" -c kserve-container --previous --tail 30 >&2 || true
    die "kserve-container restarted during model load"; }
  (( $(date +%s) < deadline )) || die "model not loaded after 900s"
  sleep 1
done
started=$(pod_jp '.status.containerStatuses[?(@.name=="kserve-container")].state.running.startedAt')
[[ -n "$started" ]] || die "kserve-container not running after model load (restarted?)"
record "$STAGE_RUNTIME_INIT_START" "$(to_op "$($LOGTS first <<<"${started} start")")" \
  "{\"resolution\": \"1s\"}"
# Read pull events only now: the serving-image pull may still be running when
# storage-initializer completes (bug #26).
PULLS=$(kc get events -n "$NAMESPACE" --field-selector "involvedObject.name=${POD}" -o json \
        | $LOGTS pulls)
record "$STAGE_RUNTIME_INIT_COMPLETE" "$(to_op "$loaded")" "{\"image_pulls\": ${PULLS}}"

# ── Step 7: Readiness ────────────────────────────────────────────────────────
hlog "Step 7: waiting for InferenceService Ready"
deadline=$(( $(date +%s) + 300 ))
until kcp get isvc "$ISVC" -n "$NAMESPACE" \
      -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}' 2>/dev/null | grep -q True; do
  (( $(date +%s) < deadline )) || die "ISVC not Ready within 300s of model load"
  sleep 1
done
PROBE=$(pod_jp '.spec.containers[?(@.name=="kserve-container")].readinessProbe.httpGet.path')
PROBE_S=$(pod_jp '.spec.containers[?(@.name=="kserve-container")].readinessProbe.periodSeconds')
record "$STAGE_READINESS_PROBE_PASSED" "" \
  "{\"isvc_ready\": true, \"probe_path\": \"${PROBE}\", \"probe_period_s\": ${PROBE_S:-null}}"

# Image digests as the kubelet resolved them (the pod is Ready, so both are set). Read in the
# background during warm-up: neither adds to w_i, and warmup_complete is recorded right after
# warm-up ends — a request driver routes on that record (T10).
IMG_TMP="/tmp/ragl-img-${OP_ID}"
( pod_jp '.status.containerStatuses[?(@.name=="kserve-container")].imageID' > "${IMG_TMP}.serving"
  pod_jp '.status.initContainerStatuses[?(@.name=="storage-initializer")].imageID' > "${IMG_TMP}.init" ) &
IMG_PID=$!

# ── Step 8: Warm-up + real request ───────────────────────────────────────────
# After Ready, not before: the Service only routes to Ready pods, so requests sent earlier
# never reached the model (they failed silently under `|| true` — bug #17). Every request
# must now succeed. Sent from the GPU host because the operator machine can't reach the
# ClusterIP; port 80 is the Service port in front of the container's 8000.
SVC_IP=$(kc get svc -n "$NAMESPACE" -l "serving.kserve.io/inferenceservice=${ISVC}" \
  -o jsonpath='{.items[0].spec.clusterIP}')
[[ -n "$SVC_IP" ]] || die "no Service found for ${ISVC}"
hlog "Step 8: ${WARMUP_COUNT} warm-up requests to ${SVC_IP}"
BODY="/tmp/ragl-warmup-${OP_ID}.json"
wu=$(_ssh "set -e; date +%s%N
  for i in \$(seq 1 ${WARMUP_COUNT}); do
    for try in 1 2 3 4 5; do
      curl -sf -X POST 'http://${SVC_IP}:80${WARMUP_PATH}' -H 'Content-Type: application/json' \
        -d '${WARMUP_BODY}' -o ${BODY} --max-time 60 && break
      [ \$try = 5 ] && { echo \"request \$i failed 5 times\" >&2; exit 1; }
      sleep 1
    done
  done
  date +%s%N; grep -c '${WARMUP_KEY}' ${BODY}; head -c 4000 ${BODY}; echo; rm -f ${BODY}") || die "warm-up requests failed"
[[ "$(sed -n 3p <<<"$wu")" == "1" ]] || die "warm-up response has no ${WARMUP_KEY} field"
# Model-ready status carries what is actually serving (main.tex l.533): image digests (read
# during warm-up, above), the model digest, and the last warm-up response as probe outcome.
wait "$IMG_PID" || true
IMG_SERVING=$(cat "${IMG_TMP}.serving" 2>/dev/null); IMG_INIT=$(cat "${IMG_TMP}.init" 2>/dev/null)
rm -f "${IMG_TMP}.serving" "${IMG_TMP}.init"
# emit_event pastes metadata into an unquoted heredoc and a Python string literal, so the
# sample keeps only characters that are inert in both (no \ " $ ` or non-ASCII).
SAMPLE=$(sed -n 4p <<<"$wu" | python3 -c '
import json, re, sys
raw = sys.stdin.read().strip()
try:
    d = json.loads(raw)
    raw = d["choices"][0]["text"] if "choices" in d else str(d.get("result", raw))
except (ValueError, KeyError, IndexError, TypeError):
    pass  # head -c 4000 cut the body: keep the raw prefix
print(json.dumps(re.sub(r"[^A-Za-z0-9 .,:;!?()_+=/@#%^&*<>|~{}\[\]-]", "_", raw)[:200]))')
record "$STAGE_WARMUP_START" "$(to_op "$(sed -n 1p <<<"$wu")")"
record "$STAGE_WARMUP_COMPLETE" "$(to_op "$(sed -n 2p <<<"$wu")")" \
  "{\"requests\": ${WARMUP_COUNT}, \"all_ok\": true, \"runtime\": \"${RUNTIME}\", \"model\": \"${MODEL}\",
    \"model_digest\": \"${MODEL_DIGEST}\", \"serving_image\": \"${IMG_SERVING}\",
    \"storage_initializer_image\": \"${IMG_INIT}\", \"gpu_uuid\": \"${GPU_UUID}\",
    \"last_response\": ${SAMPLE}}"

# ── Step 9 (optional): Recoverability ────────────────────────────────────────
RESUME_JSON='null'
if $VERIFY_RESUME; then
  target=$(( CKPT_STEP + 5 ))
  hlog "Step 9: resume check — S3 ${CKPT_BUCKET}/${OP_ID} at step ${CKPT_STEP} -> ${target} (CPU)"
  # No --gpus: the GPU now belongs to serving. Outside the timed window on purpose.
  R_LOGS=$(_ssh "docker run --rm --network host ${MINIO_ENV} \
    -v ${HF_CACHE_HOST}:/root/.cache/huggingface --entrypoint bash ragl-train:latest -c \
    '/app/download_checkpoint.sh ${CKPT_BUCKET} ${OP_ID} /tmp/ck >&2 && \
     python train.py --checkpoint-dir /tmp/out --resume-from /tmp/ck \
       --max-steps ${target} --batch-size ${TRAIN_BATCH} --log-interval 1'" 2>&1) \
    || { tail -20 <<<"$R_LOGS" >&2; die "resume run failed"; }
  from=$($LOGTS trainer-field train_begin from_step <<<"$R_LOGS") || die "resume: no train_begin"
  end=$($LOGTS trainer-field checkpoint step <<<"$R_LOGS") || die "resume: no checkpoint"
  [[ "$from" == "$CKPT_STEP" && "$end" == "$target" ]] \
    || die "resume mismatch: saved ${CKPT_STEP}, resumed from ${from}, ended at ${end} (want ${target})"
  hlog "  resumed from step ${from}, reached ${end}: checkpoint is recoverable"
  RESUME_JSON="{\"saved_step\": ${CKPT_STEP}, \"resumed_from\": ${from}, \"reached\": ${end}}"
  emit_event "$OP_ID" "${NODE}/gpu${GPU_ID}" "$EPOCH" "$STAGE_CHECKPOINT_PERSISTED" \
    "resume_verified" "$RESUME_JSON"
fi

# ── Output ───────────────────────────────────────────────────────────────────
if $TIMING_ONLY; then
  {
    for stage in "${_VALID_STAGES[@]}"; do echo "$stage ${TIMESTAMPS[$stage]:-0}"; done
  } | python3 -c '
import json, sys
ts = {k: int(v) for k, v in (l.split() for l in sys.stdin)}
ts["_meta"] = json.loads(sys.argv[1])
print(json.dumps(ts))' "{\"epoch\": ${EPOCH}, \"isvc\": \"${ISVC}\", \"pod\": \"${POD}\",
  \"checkpoint_step\": ${CKPT_STEP}, \"checkpoint_bytes\": ${CKPT_BYTES},
  \"clock_offset_ns\": ${CLOCK_OFFSET_NS}, \"clock_rtt_ns\": ${CLOCK_RTT_NS},
  \"runtime\": \"${RUNTIME}\", \"model\": \"${MODEL}\", \"model_digest\": \"${MODEL_DIGEST}\",
  \"gpu_uuid\": \"${GPU_UUID}\", \"train_batch\": ${TRAIN_BATCH},
  \"image_pulls\": ${PULLS}, \"resume\": ${RESUME_JSON}}"
else
  hlog "Handoff complete (epoch ${EPOCH}). Log: ${LOGS_DIR}/${OP_ID}.jsonl"
fi
