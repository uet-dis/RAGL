#!/usr/bin/env bash
# lib/inventory.sh — parse gpu-inventory.yaml
# Source this file; do not execute directly.
# Requires: python3 with PyYAML (python3 -c "import yaml")

INVENTORY="${INVENTORY:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../../gpu-inventory.yaml}"

_inv() {
  # _inv <python-expression> — evaluates against loaded yaml dict `d`
  python3 - "$INVENTORY" <<PYEOF
import yaml, sys
with open(sys.argv[1]) as f:
    d = yaml.safe_load(f)
result = $1
if isinstance(result, list):
    print(' '.join(str(x) for x in result))
elif result is None:
    print('')
else:
    print(result)
PYEOF
}

inv_nodes() {
  # prints: hostname|gpu_class|gpu_id  (one line per node)
  python3 - "$INVENTORY" <<'PYEOF'
import yaml, sys
with open(sys.argv[1]) as f:
    d = yaml.safe_load(f)
for n in d['nodes']:
    print(f"{n['hostname']}|{n['gpu_class']}|{n['gpu_id']}")
PYEOF
}

inv_gpu_classes() {
  # prints: class_id|model|vram_gb|cuda_compute  (one line per class)
  python3 - "$INVENTORY" <<'PYEOF'
import yaml, sys
with open(sys.argv[1]) as f:
    d = yaml.safe_load(f)
for g in d['gpu_classes']:
    print(f"{g['class_id']}|{g['model']}|{g['vram_gb']}|{g['cuda_compute']}")
PYEOF
}

inv_node_count()      { _inv "len(d['nodes'])"; }
inv_gpu_class_count() { _inv "len(d['gpu_classes'])"; }

inv_node_hostname()   { _inv "d['nodes'][$1]['hostname']"; }
inv_node_gpu_class()  { _inv "d['nodes'][$1]['gpu_class']"; }
inv_node_gpu_id()     { _inv "d['nodes'][$1]['gpu_id']"; }

inv_namespace()             { _inv "d['cluster']['experiment_namespace']"; }
inv_model_store_endpoint()  { _inv "d['model_store']['endpoint']"; }
inv_model_store_bucket()    { _inv "d['model_store']['bucket']"; }
inv_checkpoint_bucket()     { _inv "d['model_store']['checkpoint_bucket']"; }

inv_serving_model_name()    { _inv "d['models']['serving'][0]['name']"; }
# inv_serving_model_runtime NAME — the `runtime` (vllm|transformers) of models.serving NAME
inv_serving_model_runtime() { _inv "next((m.get('runtime', 'transformers') for m in d['models']['serving'] if m['name'] == '$1'), '')"; }
inv_training_batch_size()   { _inv "d['models']['training'][0].get('batch_size', 4)"; }
inv_training_model_name()   { _inv "d['models']['training'][0]['name']"; }
inv_training_dataset()      { _inv "d['models']['training'][0]['dataset']"; }

inv_concurrency_levels() {
  # prints space-separated: "1 2"
  _inv "d['experiment']['concurrency_levels']"
}
inv_profile_repetitions()  { _inv "d['experiment']['profile_repetitions']"; }
inv_slo_target_ms()        { _inv "d['experiment']['slo_target_p95_ms']"; }
inv_warmup_count()         { _inv "d['experiment']['warmup_request_count']"; }
inv_fence_poll_interval()  { _inv "d['experiment']['cuda_fence_poll_interval_s']"; }
inv_fence_stable_polls()   { _inv "d['experiment']['cuda_fence_stable_polls']"; }
