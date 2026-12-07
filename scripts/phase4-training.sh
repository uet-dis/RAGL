#!/usr/bin/env bash
# phase4-training.sh — per-class training inputs for todo.md #7 (T06)
#
# One run per call, on one GPU node, via `docker run ragl-train:latest` (no Kubernetes):
#
#   --condition all-training   train --max-steps uninterrupted (reference). Gives v (samples/s),
#                              periodic checkpoint overhead, accuracy at the step budget.
#   --condition interrupt      train, interrupt near --interrupt-at, then (unless --no-resume)
#                              start a fresh container that resumes to --max-steps and evaluates.
#        --signal TERM         graceful recall: SIGTERM -> quiesce -> final/ checkpoint -> exit.
#                              Lost work is 0 steps; cost is the recall checkpoint time.
#        --signal KILL         worst case (no time to checkpoint): SIGKILL, resume from the last
#                              periodic/ checkpoint. Lost work = kill step - resumed step.
#
# Restart overhead = node clock just before `docker run` of the resume container -> that
# container's first optimizer step (trainer ts_ns; same host clock, no offset needed).
#
# Usage:
#   ./phase4-training.sh --node HOST --condition all-training|interrupt \
#     [--signal TERM|KILL] [--interrupt-at STEP] [--max-steps 782] [--ckpt-every 200] \
#     [--batch-size 32] [--seed 1] [--eval-samples 2000] [--eval-every N] [--gpu-id ID] \
#     [--no-resume] [--dry-run]
#   ./phase4-training.sh --summarize CLASS     # runs.jsonl -> profiles/CLASS/training.csv (C6)
#
# --max-steps default 782 = one epoch of IMDb train (25k) at batch 32 (P0.7 revision; T06 ran
# 2000 steps at batch 4). --eval-every N (P0.7 option 3) scores the --eval-samples subset every
# N steps in every leg, for time to target accuracy (phase4_summary.py ttt).
#
# Outputs (gitignored):
#   results/training/<class>/runs.jsonl            one JSON summary per run (appended)
#   results/training/<class>/<op_id>/{train,resume}.log   raw trainer JSON logs
#   profiles/<class>/training.csv                  from --summarize
#
# Checkpoints stay on the node under /tmp/ragl-checkpoints/<op_id> and are deleted at exit;
# nothing is uploaded to S3 (persist time is measured by phase 2, and bug #27 filled the store).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
INVENTORY="${INVENTORY:-${EXP_DIR}/gpu-inventory.yaml}"
LOGS_DIR="${LOGS_DIR:-${EXP_DIR}/logs}"
SUMMARY_PY="${EXP_DIR}/training/phase4_summary.py"
source "${SCRIPT_DIR}/lib/inventory.sh"
source "${SCRIPT_DIR}/lib/events.sh"

NODE=""; CONDITION=""; SIGNAL="TERM"; INTERRUPT_AT=""; MAX_STEPS=782; CKPT_EVERY=200; EVAL_EVERY=0
BATCH=$(inv_training_batch_size); SEED=1; EVAL_SAMPLES=2000; GPU_ID=""; RESUME=true; DRY_RUN=false; SUMMARIZE=""
STEADY_TIMEOUT=600

while [[ $# -gt 0 ]]; do
  case "$1" in
    --node)          NODE="$2";          shift ;;
    --condition)     CONDITION="$2";     shift ;;
    --signal)        SIGNAL="$2";        shift ;;
    --interrupt-at)  INTERRUPT_AT="$2";  shift ;;
    --max-steps)     MAX_STEPS="$2";     shift ;;
    --ckpt-every)    CKPT_EVERY="$2";    shift ;;
    --batch-size)    BATCH="$2";         shift ;;
    --seed)          SEED="$2";          shift ;;
    --eval-samples)  EVAL_SAMPLES="$2";  shift ;;
    --eval-every)    EVAL_EVERY="$2";    shift ;;
    --gpu-id)        GPU_ID="$2";        shift ;;
    --no-resume)     RESUME=false ;;
    --dry-run)       DRY_RUN=true ;;
    --summarize)     SUMMARIZE="$2";     shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
  shift
done

if [[ -n "$SUMMARIZE" ]]; then
  exec python3 "$SUMMARY_PY" summarize \
    "${EXP_DIR}/results/training/${SUMMARIZE}/runs.jsonl" \
    "${EXP_DIR}/profiles/${SUMMARIZE}/training.csv"
fi

die() { echo "ERROR: $*" >&2; exit 1; }
[[ -n "$NODE" ]] || die "--node required"
[[ "$CONDITION" =~ ^(all-training|interrupt)$ ]] || die "--condition all-training|interrupt"
[[ "$SIGNAL" =~ ^(TERM|KILL)$ ]] || die "--signal TERM|KILL"
[[ -z "$INTERRUPT_AT" ]] && INTERRUPT_AT=$(( MAX_STEPS / 2 ))
if [[ "$CONDITION" == interrupt && "$SIGNAL" == KILL ]]; then
  (( CKPT_EVERY > 0 && INTERRUPT_AT > CKPT_EVERY )) \
    || die "--signal KILL needs --ckpt-every > 0 and --interrupt-at past the first checkpoint"
fi

read -r GPU_CLASS INV_GPU_ID < <(python3 -c "
import yaml, sys
d = yaml.safe_load(open(sys.argv[1]))
n = next(n for n in d['nodes'] if n['hostname'] == sys.argv[2])
print(n['gpu_class'], n['gpu_id'])" "$INVENTORY" "$NODE") || die "$NODE not in inventory"
GPU_ID="${GPU_ID:-$INV_GPU_ID}"
MODEL=$(inv_training_model_name)

source "${SCRIPT_DIR}/lib/ssh.sh"
_ssh() { node_ssh "$NODE" "$@"; }
hlog() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }

TAG="${CONDITION}"; [[ "$CONDITION" == interrupt ]] && TAG="interrupt-${SIGNAL,,}"
OP_ID="train-${TAG}-${NODE#serving-worker-}-s${SEED}-$(date +%Y%m%dT%H%M%S)"
RUN_DIR="${EXP_DIR}/results/training/${GPU_CLASS}/${OP_ID}"
RUNS="${EXP_DIR}/results/training/${GPU_CLASS}/runs.jsonl"
CKPT_HOST_DIR="/tmp/ragl-checkpoints/${OP_ID}"
HF_CACHE_HOST="\$HOME/ragl-hf-cache"
TRAIN_C="ragl-train-${OP_ID}"
RESUME_C="${TRAIN_C}-resume"

# Interrupt runs log every step so the step a SIGKILL landed on is known exactly.
LOG_INTERVAL=20; [[ "$CONDITION" == interrupt ]] && LOG_INTERVAL=1

hlog "=== Phase 4: ${TAG} node=${NODE} class=${GPU_CLASS} gpu=${GPU_ID} seed=${SEED} \
max=${MAX_STEPS} ckpt-every=${CKPT_EVERY} batch=${BATCH} eval-every=${EVAL_EVERY} ==="
[[ "$CONDITION" == interrupt ]] && hlog "interrupt with SIG${SIGNAL} at step ≥${INTERRUPT_AT}"

# docker_run <name> <extra train.py args...> — prints the node clock (ns) just before start.
docker_run() {
  local name="$1"; shift
  _ssh "set -e; mkdir -p ${CKPT_HOST_DIR} ${HF_CACHE_HOST}; date +%s%N; \
    docker run -d --gpus device=${GPU_ID} --name ${name} \
    -v ${CKPT_HOST_DIR}:/checkpoints -v ${HF_CACHE_HOST}:/root/.cache/huggingface \
    ragl-train:latest --checkpoint-dir /checkpoints --batch-size ${BATCH} --seed ${SEED} \
    --max-steps ${MAX_STEPS} --ckpt-every ${CKPT_EVERY} --log-interval ${LOG_INTERVAL} $* \
    >/dev/null"
}
running() { _ssh "docker ps -q --filter name=^/$1\$" | grep -q .; }
wait_exit() {
  # wait_exit <name> <timeout_s> [expected_exit_code]
  local name="$1" deadline=$(( $(date +%s) + $2 )) want="${3:-0}" code
  while running "$name"; do
    (( $(date +%s) < deadline )) || die "$name still running after ${2}s"
    sleep 3
  done
  code=$(_ssh "docker inspect -f '{{.State.ExitCode}}' ${name}")
  [[ "$code" == "$want" ]] \
    || { _ssh "docker logs --tail 20 ${name}" >&2; die "$name exited ${code}, want ${want}"; }
}

if $DRY_RUN; then
  hlog "DRY: docker run ${TRAIN_C} on ${NODE} gpu ${GPU_ID}; logs -> ${RUN_DIR}"
  [[ "$CONDITION" == interrupt ]] && hlog "DRY: SIG${SIGNAL} at step ${INTERRUPT_AT}, resume=${RESUME}"
  exit 0
fi

cleanup() {
  # Checkpoints are root-owned (written inside the container), so delete them from one too.
  _ssh "docker rm -f ${TRAIN_C} ${RESUME_C} >/dev/null 2>&1; docker run --rm --entrypoint rm \
    -v $(dirname "$CKPT_HOST_DIR"):/c ragl-train:latest -rf /c/$(basename "$CKPT_HOST_DIR")" || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# The GPU must be free: another trainer or an ISVC on it would skew v.
busy=$(_ssh "nvidia-smi -i ${GPU_ID} --query-compute-apps=pid --format=csv,noheader" | grep -c . || true)
(( busy == 0 )) || die "GPU ${GPU_ID} on ${NODE} has ${busy} compute process(es); free it first"

mkdir -p "$RUN_DIR" "$LOGS_DIR"
TRAIN_ARGS=""
CURVE_ARGS=""
(( EVAL_EVERY > 0 )) && CURVE_ARGS="--eval-samples ${EVAL_SAMPLES} --eval-every ${EVAL_EVERY}"
TRAIN_ARGS="$CURVE_ARGS"
[[ "$CONDITION" == all-training ]] && TRAIN_ARGS="--eval-samples ${EVAL_SAMPLES} ${CURVE_ARGS}"
START_NS=$(docker_run "$TRAIN_C" "$TRAIN_ARGS")
hlog "started ${TRAIN_C}"

KILL_SENT_NS=0
if [[ "$CONDITION" == interrupt ]]; then
  # Watch on the node, not over per-poll SSH round-trips: at ~50 steps/s on H a poll loop
  # overshoots by tens of steps. grep exits on the target step's line (logged every step
  # here) and the signal follows in the same shell, ~1 step later; the actual stop step is
  # read back from the trainer's own log afterwards.
  out=$(_ssh "timeout ${STEADY_TIMEOUT} sh -c 'docker logs -f ${TRAIN_C} 2>&1 | grep -m1 -q \"^{\\\"step\\\": ${INTERRUPT_AT},\"' \
      && { date +%s%N; docker kill --signal=SIG${SIGNAL} ${TRAIN_C} >/dev/null; } || echo NOREACH")
  [[ "$out" == NOREACH || -z "$out" ]] \
    && die "step ${INTERRUPT_AT} not seen (trainer exited or ${STEADY_TIMEOUT}s timeout)"
  KILL_SENT_NS=$(head -1 <<<"$out")
  step=$INTERRUPT_AT
  emit_event "$OP_ID" "${NODE}/gpu${GPU_ID}" "1" "$STAGE_RECALL_SIGNAL" "ok" \
    "{\"signal\": \"${SIGNAL}\", \"target_step\": ${INTERRUPT_AT}, \"seen_step\": ${step}}"
  hlog "sent SIG${SIGNAL} (last seen step ${step})"
fi

want=0; [[ "$CONDITION" == interrupt && "$SIGNAL" == KILL ]] && want=137
wait_exit "$TRAIN_C" 3600 "$want"
_ssh "docker logs ${TRAIN_C} 2>&1" > "${RUN_DIR}/train.log"

RESUME_START_NS=0
if [[ "$CONDITION" == interrupt ]] && $RESUME; then
  src=final; [[ "$SIGNAL" == KILL ]] && src=periodic
  _ssh "test -f ${CKPT_HOST_DIR}/${src}/trainer_state.json" || die "no ${src}/ checkpoint to resume"
  # Resume writes into a fresh dir so final/ of the first leg stays inspectable.
  RESUME_START_NS=$(docker_run "$RESUME_C" \
    "--resume-from /checkpoints/${src} --eval-samples ${EVAL_SAMPLES} ${CURVE_ARGS}")
  hlog "resuming from ${src}/ in ${RESUME_C}"
  wait_exit "$RESUME_C" 3600
  _ssh "docker logs ${RESUME_C} 2>&1" > "${RUN_DIR}/resume.log"
fi

python3 "$SUMMARY_PY" run "$RUN_DIR" \
  --op-id "$OP_ID" --node "$NODE" --gpu-class "$GPU_CLASS" --model "$MODEL" \
  --condition "$TAG" --seed "$SEED" --batch-size "$BATCH" --max-steps "$MAX_STEPS" \
  --ckpt-every "$CKPT_EVERY" --interrupt-at "$INTERRUPT_AT" \
  --start-ns "$START_NS" --signal-ns "$KILL_SENT_NS" --resume-start-ns "$RESUME_START_NS" \
  | tee -a "$RUNS"
hlog "run summary appended -> ${RUNS}"
