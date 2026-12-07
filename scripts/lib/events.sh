#!/usr/bin/env bash
# lib/events.sh — structured event emission for RAGL experiment
# Source this file; do not execute directly.

LOGS_DIR="${LOGS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../../logs}"

# Stage name constants — these are the only valid stage names. Listed in the order they
# happen in phase2-handoff.sh. todo.md #2's eight stages are differences between them:
#   checkpoint/quiescence   recall_signal -> quiesced -> checkpoint_complete
#   checkpoint persistence  persist_start -> checkpoint_persisted
#   source cleanup/fencing  checkpoint_persisted -> source_stopped -> cuda_fenced
#   ownership handoff       cuda_fenced -> ownership_transferred
#   image/model staging     isvc_applied -> model_staging_start (schedule + image pull)
#                           model_staging_start -> model_staging_complete (S3 model pull)
#   runtime initialization  model_staging_complete -> runtime_init_start -> runtime_init_complete
#   readiness probe         runtime_init_complete -> readiness_probe_passed
#   warm-up                 warmup_start -> warmup_complete
# (Readiness comes before warm-up: the Service only routes to Ready pods, so warm-up
# requests can't reach the pod until the probe has passed.)
readonly STAGE_RECALL_SIGNAL="recall_signal"
readonly STAGE_QUIESCED="quiesced"
readonly STAGE_CHECKPOINT_COMPLETE="checkpoint_complete"
readonly STAGE_PERSIST_START="persist_start"
readonly STAGE_CHECKPOINT_PERSISTED="checkpoint_persisted"
readonly STAGE_SOURCE_STOPPED="source_stopped"
readonly STAGE_CUDA_FENCED="cuda_fenced"
readonly STAGE_OWNERSHIP_TRANSFERRED="ownership_transferred"
readonly STAGE_ISVC_APPLIED="isvc_applied"
readonly STAGE_MODEL_STAGING_START="model_staging_start"
readonly STAGE_MODEL_STAGING_COMPLETE="model_staging_complete"
readonly STAGE_RUNTIME_INIT_START="runtime_init_start"
readonly STAGE_RUNTIME_INIT_COMPLETE="runtime_init_complete"
readonly STAGE_READINESS_PROBE_PASSED="readiness_probe_passed"
readonly STAGE_WARMUP_START="warmup_start"
readonly STAGE_WARMUP_COMPLETE="warmup_complete"
# Terminal failure state (main.tex fig:ownership): the fence could not prove the GPU free, so
# the unit is withheld from both domains. Not in _VALID_STAGES — a quarantined op has no
# timing row, and --timing-only output keeps exactly the 16 stages above.
readonly STAGE_QUARANTINED="quarantined"

_VALID_STAGES=(
  "$STAGE_RECALL_SIGNAL"
  "$STAGE_QUIESCED"
  "$STAGE_CHECKPOINT_COMPLETE"
  "$STAGE_PERSIST_START"
  "$STAGE_CHECKPOINT_PERSISTED"
  "$STAGE_SOURCE_STOPPED"
  "$STAGE_CUDA_FENCED"
  "$STAGE_OWNERSHIP_TRANSFERRED"
  "$STAGE_ISVC_APPLIED"
  "$STAGE_MODEL_STAGING_START"
  "$STAGE_MODEL_STAGING_COMPLETE"
  "$STAGE_RUNTIME_INIT_START"
  "$STAGE_RUNTIME_INIT_COMPLETE"
  "$STAGE_READINESS_PROBE_PASSED"
  "$STAGE_WARMUP_START"
  "$STAGE_WARMUP_COMPLETE"
)

event_timestamp_ns() {
  python3 -c "import time; print(int(time.time_ns()))"
}

_stage_valid() {
  local stage="$1"
  for s in "${_VALID_STAGES[@]}" "$STAGE_QUARANTINED"; do
    [[ "$s" == "$stage" ]] && return 0
  done
  return 1
}

emit_event() {
  # emit_event <operation_id> <resource_id> <epoch> <stage> <result> <metadata_json> [ts_ns]
  # ts_ns: when the stage actually happened, if measured at the source (trainer log, container
  # log, GPU host clock) rather than now. Omit to stamp with the operator's current time.
  local op_id="$1" resource_id="$2" epoch="$3" stage="$4" result="$5" metadata="$6"
  local ts="${7-}"

  if ! _stage_valid "$stage"; then
    echo "ERROR: unknown stage: $stage" >&2
    return 1
  fi

  [[ -n "$ts" ]] || ts=$(event_timestamp_ns)

  mkdir -p "$LOGS_DIR"

  python3 - "$LOGS_DIR/$op_id.jsonl" <<PYEOF
import json, sys

record = {
    "operation_id": "${op_id}",
    "resource_id": "${resource_id}",
    "epoch": int("${epoch}"),
    "stage": "${stage}",
    "timestamp_ns": int("${ts}"),
    "result": "${result}",
    "metadata": json.loads("""${metadata}""")
}
with open(sys.argv[1], "a") as f:
    f.write(json.dumps(record) + "\n")
PYEOF
}
