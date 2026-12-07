#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INVENTORY="${SCRIPT_DIR}/../../gpu-inventory.yaml"
source "${SCRIPT_DIR}/inventory.sh"

pass=0; fail=0

run_test() {
  local name="$1"; local cmd="$2"; local expected="$3"
  local actual
  actual=$(eval "$cmd" 2>&1)
  if [[ "$actual" == "$expected" ]]; then
    echo "PASS: $name"; pass=$((pass + 1))
  else
    echo "FAIL: $name"
    echo "  expected: [$expected]"
    echo "  actual:   [$actual]"
    fail=$((fail + 1))
  fi
}

run_test "inv_nodes returns 3 lines" \
  "inv_nodes | wc -l | tr -d ' '" \
  "3"

run_test "inv_nodes first node hostname" \
  "inv_nodes | head -1 | cut -d'|' -f1" \
  "serving-worker-gpu-1"

run_test "inv_gpu_classes first class is H" \
  "inv_gpu_classes | cut -d'|' -f1 | head -1" \
  "H"

run_test "inv_model_store_bucket" \
  "inv_model_store_bucket" \
  "ragl-models"

run_test "inv_profile_repetitions is 10" \
  "inv_profile_repetitions" \
  "10"

run_test "inv_concurrency_levels" \
  "inv_concurrency_levels" \
  "1 2 3"

run_test "inv_node_count is 3" \
  "inv_node_count" \
  "3"

run_test "inv_gpu_class_count is 2" \
  "inv_gpu_class_count" \
  "2"

run_test "inv_serving_model_name" \
  "inv_serving_model_name" \
  "qwen25-3b"

run_test "inv_serving_model_runtime qwen25-3b" \
  "inv_serving_model_runtime qwen25-3b" \
  "vllm"

run_test "inv_serving_model_runtime distilgpt2" \
  "inv_serving_model_runtime distilgpt2" \
  "transformers"

run_test "inv_training_batch_size is 32" \
  "inv_training_batch_size" \
  "32"

run_test "inv_training_dataset" \
  "inv_training_dataset" \
  "imdb"

run_test "inv_slo_target_ms is 500" \
  "inv_slo_target_ms" \
  "500"

run_test "inv_fence_stable_polls is 3" \
  "inv_fence_stable_polls" \
  "3"

echo ""
echo "Results: ${pass} passed, ${fail} failed"
[[ $fail -eq 0 ]]
