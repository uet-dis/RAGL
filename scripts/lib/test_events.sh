#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/events.sh"

LOGS_DIR="$(mktemp -d)"
trap 'rm -rf "$LOGS_DIR"' EXIT

pass=0; fail=0

run_test() {
  local name="$1"; local cmd="$2"; local expected="$3"
  local actual
  actual=$(eval "$cmd" 2>&1)
  if [[ "$actual" == "$expected" ]]; then
    echo "PASS: $name"; pass=$((pass + 1))
  else
    echo "FAIL: $name | expected: [$expected] actual: [$actual]"; fail=$((fail + 1))
  fi
}

# Test: emit creates file and valid JSON
emit_event "op-001" "gpu-worker-1" "1" "$STAGE_RECALL_SIGNAL" "ok" "{}"
run_test "log file created" \
  "test -f '${LOGS_DIR}/op-001.jsonl' && echo yes" "yes"

run_test "stage field correct" \
  "python3 -c \"import json; d=json.loads(open('${LOGS_DIR}/op-001.jsonl').read()); print(d['stage'])\"" \
  "recall_signal"

run_test "result field correct" \
  "python3 -c \"import json; d=json.loads(open('${LOGS_DIR}/op-001.jsonl').read()); print(d['result'])\"" \
  "ok"

run_test "timestamp_ns is integer" \
  "python3 -c \"import json; d=json.loads(open('${LOGS_DIR}/op-001.jsonl').read()); print(type(d['timestamp_ns']).__name__)\"" \
  "int"

run_test "operation_id field correct" \
  "python3 -c \"import json; d=json.loads(open('${LOGS_DIR}/op-001.jsonl').read()); print(d['operation_id'])\"" \
  "op-001"

run_test "resource_id field correct" \
  "python3 -c \"import json; d=json.loads(open('${LOGS_DIR}/op-001.jsonl').read()); print(d['resource_id'])\"" \
  "gpu-worker-1"

run_test "epoch field is integer" \
  "python3 -c \"import json; d=json.loads(open('${LOGS_DIR}/op-001.jsonl').read()); print(type(d['epoch']).__name__)\"" \
  "int"

# Test: invalid stage is rejected
emit_event "op-002" "gpu-worker-1" "1" "not_a_stage" "ok" "{}" 2>/dev/null || true
bad_exit=$?
# re-run to actually capture exit code (|| true above always gives 0)
emit_event "op-002" "gpu-worker-1" "1" "not_a_stage" "ok" "{}" 2>/dev/null && bad_exit=0 || bad_exit=1
run_test "invalid stage rejected with exit 1" \
  "echo $bad_exit" "1"

run_test "invalid stage does not create file" \
  "test -f '${LOGS_DIR}/op-002.jsonl' && echo yes || echo no" "no"

# Test: two emits to same op append two lines
emit_event "op-003" "gpu-worker-1" "1" "$STAGE_RECALL_SIGNAL" "ok" "{}"
emit_event "op-003" "gpu-worker-1" "1" "$STAGE_CHECKPOINT_COMPLETE" "ok" "{}"
run_test "two events append to one file" \
  "wc -l < '${LOGS_DIR}/op-003.jsonl' | tr -d ' '" "2"

# Test: all 11 stage constants are defined and non-empty
for stage_var in \
  STAGE_RECALL_SIGNAL \
  STAGE_CHECKPOINT_COMPLETE \
  STAGE_CHECKPOINT_PERSISTED \
  STAGE_SOURCE_STOPPED \
  STAGE_CUDA_FENCED \
  STAGE_OWNERSHIP_TRANSFERRED \
  STAGE_MODEL_STAGING_START \
  STAGE_MODEL_STAGING_COMPLETE \
  STAGE_RUNTIME_INIT_COMPLETE \
  STAGE_WARMUP_COMPLETE \
  STAGE_READINESS_PROBE_PASSED; do
  run_test "stage constant $stage_var defined" \
    "eval echo \"\${${stage_var}:-MISSING}\"" "$(eval echo "${!stage_var:-CHECKING}")"
done

echo ""
echo "Results: ${pass} passed, ${fail} failed"
[[ $fail -eq 0 ]]
