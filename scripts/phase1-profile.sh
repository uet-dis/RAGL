#!/usr/bin/env bash
# phase1-profile.sh — per-GPU profiling (3 passes)
#
# Pass 1: hardware.yaml    — static GPU + host specs
# Pass 2:  readiness-stages.csv — todo.md #2 stages + p_i / b_i / w_i per rep (cold + warm)
# Pass 2c: <class>/concurrency-<N>[-<set>]/readiness-stages.csv — N nodes recalled at once (warm)
# Pass 3: compatibility-matrix.csv — model × GPU × precision: χ, μ at SLO, cold/warm start (T07)
# Pass 3k: fills its ckpt_restart_ok — a training checkpoint from the other class resumes here
#
# Usage:
#   ./phase1-profile.sh [--dry-run] [--pass {1|2|2c|3|3k|all}] [--node HOSTNAME] [--cache {cold|warm|both}]
#                       [--concurrency N] [--nodes gpu-1,gpu-3] [--staging-lock]
#                       [--runtime transformers|vllm] [--model NAME] [--train-batch N]
#
#   T07 matrix:  --pass 3 --node serving-worker-gpu-2   (and gpu-3, in parallel)
#                --pass 3k --nodes gpu-2,gpu-3           (after both)
#   Env: COMPAT_RUNTIME, COMPAT_WORKLOAD (w1), COMPAT_WARM_REPS (3), COMPAT_DEADLINE (900 s),
#        COMPAT_MODELS, COMPAT_PRECISIONS, COMPAT_APPEND, COMPAT_COLD, COMPAT_MU_FROM_C5 (pass 3 header).
#   P0.5 revision (vLLM rows next to the T07 rows):
#     COMPAT_RUNTIME=ragl-vllm-runtime COMPAT_WORKLOAD=w2 COMPAT_MODELS=qwen25-3b \
#     COMPAT_PRECISIONS="fp16 bf16 fp32" COMPAT_APPEND=true COMPAT_MU_FROM_C5=true --pass 3 --node X
#
#   --node limits profiling to one inventory node (e.g. while the other node is busy).
#   --cache limits pass 2 to cold or warm reps (default both); rows append to the CSV.
#   --concurrency / --nodes pick pass 2c's node set: the first N inventory nodes by default,
#   or the listed ones. A set other than the first N goes to concurrency-<N>-<set>, e.g.
#   concurrency-2-gpu1-gpu3 (mixed H+M) next to concurrency-2 (gpu-1+gpu-2, pure H).
#   --staging-lock (pass 2c): the T09 executor's staging lock — node k's ISVC (and so its model
#   pull) starts only after node k-1's pull completed, in --nodes order (= the plan order π).
#   Label gets a -lock suffix. Without it, pulls share the S3 store as they come (P0.2 pilot A).
#   --runtime / --model / --train-batch are passed to every phase2 handoff; unset, phase2 takes
#   them from the inventory (serving[0] + its runtime, training[0].batch_size = vllm +
#   qwen25-3b + 32 since the P0.1 revision). Env PROFILES_DIR redirects all output. The old-setup
#   CSVs (distilgpt2 / transformers / batch 4) are in profiles/<class>/old-setup/.
#
# Outputs (all gitignored):
#   profiles/<class_id>/hardware.yaml
#   profiles/<class_id>/readiness-stages.csv
#   profiles/<class_id>/compatibility-matrix.csv
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INVENTORY="${INVENTORY:-${SCRIPT_DIR}/../gpu-inventory.yaml}"
PROFILES_DIR="${PROFILES_DIR:-${SCRIPT_DIR}/../profiles}"
LOGS_DIR="${SCRIPT_DIR}/../logs"
source "${SCRIPT_DIR}/lib/inventory.sh"
source "${SCRIPT_DIR}/lib/events.sh"

DRY_RUN=false
PASS="all"
ONLY_NODE=""
CACHE="both"
CONC=""
CONC_NODES=""
STAGING_LOCK=false
HANDOFF_ARGS=()
SERVE_MODEL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=true ;;
    --pass)    PASS="$2"; shift ;;
    --node)    ONLY_NODE="$2"; shift ;;
    --cache)   CACHE="$2"; shift ;;
    --concurrency) CONC="$2"; shift ;;
    --nodes)   CONC_NODES="$2"; shift ;;
    --staging-lock) STAGING_LOCK=true ;;
    --runtime|--train-batch) HANDOFF_ARGS+=("$1" "$2"); shift ;;
    --model)   SERVE_MODEL="$2"; HANDOFF_ARGS+=("$1" "$2"); shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
  shift
done
case "$CACHE" in
  cold|warm) CACHE_STATES=("$CACHE") ;;
  both)      CACHE_STATES=(cold warm) ;;
  *) echo "--cache must be cold, warm or both" >&2; exit 1 ;;
esac

run() { $DRY_RUN && echo "  DRY: $*" || eval "$@"; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

source "${SCRIPT_DIR}/lib/ssh.sh"
_ssh() { node_ssh "$@"; }

# ── Pass 1: Hardware specs ─────────────────────────────────────────────────────

pass1_hardware() {
  local hostname="$1" gpu_class="$2"
  local outdir="${PROFILES_DIR}/${gpu_class}"
  run "mkdir -p '${outdir}'"

  log "Pass 1: hardware specs — class ${gpu_class} on ${hostname}"

  if $DRY_RUN; then
    echo "  DRY: would write ${outdir}/hardware.yaml"
    return
  fi

  local vram_mib cpu_model cpu_cores ram_gb nic_speed_mbps storage_type driver cuda_ver
  local virt os_name kernel docker_ver containerd_ver
  vram_mib=$(_ssh "$hostname" \
    "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits" | head -1 | tr -d ' ')
  cpu_model=$(_ssh "$hostname" \
    "grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2 | xargs")
  cpu_cores=$(_ssh "$hostname" "nproc")
  ram_gb=$(_ssh "$hostname" "free -g | awk '/Mem:/{print \$2}'")
  nic_speed_mbps=$(_ssh "$hostname" \
    "cat /sys/class/net/*/speed 2>/dev/null | sort -n | tail -1 || echo unknown")
  storage_type=$(_ssh "$hostname" \
    "lsblk -d -o NAME,ROTA 2>/dev/null | awk 'NR>1{print (\$2==\"0\")?\"ssd\":\"hdd\"}' | head -1 || echo unknown")
  driver=$(_ssh "$hostname" \
    "nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' '")
  cuda_ver=$(_ssh "$hostname" \
    "nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | awk '{print \$3}' || echo unknown")
  # GPU nodes may be VMs with PCI passthrough; disk rotational flags are then meaningless.
  virt=$(_ssh "$hostname" "systemd-detect-virt 2>/dev/null || true")
  os_name=$(_ssh "$hostname" ". /etc/os-release && echo \"\$PRETTY_NAME\"")
  kernel=$(_ssh "$hostname" "uname -r")
  docker_ver=$(_ssh "$hostname" "docker version --format '{{.Server.Version}}' 2>/dev/null || echo none")
  containerd_ver=$(kubectl --context=serving-cluster get node "$hostname" \
    -o jsonpath='{.status.nodeInfo.containerRuntimeVersion}')

  python3 - <<PYEOF
import yaml, sys

data = {
    "generated_by": "phase1-profile.sh pass1",
    "gpu_class": "${gpu_class}",
    "host": "${hostname}",
    "gpu": {
        "model":            "$(python3 -c "import yaml; d=yaml.safe_load(open('$INVENTORY')); c=[g for g in d['gpu_classes'] if g['class_id']=='${gpu_class}'][0]; print(c['model'])")",
        "vram_mib_measured": int("${vram_mib}"),
        "vram_gb_spec":     $(python3 -c "import yaml; d=yaml.safe_load(open('$INVENTORY')); c=[g for g in d['gpu_classes'] if g['class_id']=='${gpu_class}'][0]; print(c['vram_gb'])"),
        "tdp_w":            $(python3 -c "import yaml; d=yaml.safe_load(open('$INVENTORY')); c=[g for g in d['gpu_classes'] if g['class_id']=='${gpu_class}'][0]; print(c['tdp_w'])"),
        "cuda_compute":     "$(python3 -c "import yaml; d=yaml.safe_load(open('$INVENTORY')); c=[g for g in d['gpu_classes'] if g['class_id']=='${gpu_class}'][0]; print(c['cuda_compute'])")",
    },
    "host_cpu": {
        "model": "${cpu_model}",
        "cores": int("${cpu_cores}"),
    },
    "host_ram_gb":      int("${ram_gb}"),
    "nic_speed_mbps":   "${nic_speed_mbps}",
    "storage_type":     "${storage_type}",
    "storage_type_reliable": "${virt}" in ("", "none"),
    "virtualization":   "${virt:-none}",
    "os":               "${os_name}",
    "kernel":           "${kernel}",
    "software": {
        "nvidia_driver":             "${driver}",
        "cuda":                      "${cuda_ver}",
        "docker":                    "${docker_ver}",
        "k8s_container_runtime":     "${containerd_ver}",
        "gpu_device_plugin":         "$(python3 -c "import yaml; d=yaml.safe_load(open('$INVENTORY')); print(d['software_stack']['device_plugin_version'])")",
        "nvidia_container_toolkit":  "$(python3 -c "import yaml; d=yaml.safe_load(open('$INVENTORY')); print(d['software_stack']['nvidia_container_toolkit'])")",
        "rke2_version":              "$(python3 -c "import yaml; d=yaml.safe_load(open('$INVENTORY')); print(d['software_stack']['rke2_version'])")",
        "kserve_version":            "$(python3 -c "import yaml; d=yaml.safe_load(open('$INVENTORY')); print(d['cluster']['kserve_version'])")",
    },
}
with open("${outdir}/hardware.yaml", "w") as f:
    yaml.dump(data, f, default_flow_style=False, sort_keys=False)
print("Written: ${outdir}/hardware.yaml")
PYEOF
}

# ── Pass 2: Readiness stage timing ────────────────────────────────────────────

# rmi of a 4 GB image outlasts crictl's 2 s default timeout (bug #25).
CRICTL="sudo -n /var/lib/rancher/rke2/bin/crictl --timeout 120s --runtime-endpoint unix:///run/k3s/containerd/containerd.sock"
# RKE2's ctr (not Docker's, bug #18); without -a it silently lists nothing (bug #25).
CTR="sudo -n /var/lib/rancher/rke2/bin/ctr -a /run/k3s/containerd/containerd.sock -n k8s.io"

# c3_header_ok CSV — refuse to append C3 rows under an older header (pre-v2 files lack the
# model/runtime/train_batch columns, so new rows would land shifted).
c3_header_ok() {
  [[ "$(head -1 "$1")" == "$(python3 "${SCRIPT_DIR}/lib/stage_rows.py" header)" ]] && return 0
  log "  ERROR: $1 header is not C3 v2 (move it aside, e.g. to old-setup/)"; return 1
}
isvc_for() { echo "ragl-${SERVE_MODEL:-$(inv_serving_model_name)}-${1##*-worker-}"; }  # ragl-qwen25-3b-gpu-2

evict_images() {
  # Also drop pytorch/pytorch (ragl-serving's base) and verify no GB blob remains (bug #22).
  local hostname="$1"
  _ssh "$hostname" "ids=\$(${CRICTL} images | awk '/ragl-serving|storage-initializer|pytorch\\/pytorch/ {print \$3}')
    [ -z \"\$ids\" ] || ${CRICTL} rmi \$ids >/dev/null
    sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
    ! ${CRICTL} images | grep -Eq 'ragl-serving|storage-initializer|pytorch/pytorch' &&
    ${CTR} content ls | awk -F'\\t' '\$2 ~ /GB|GiB/ && \$0 ~ /ragl-serving|pytorch\\/pytorch/ {found=1} END{exit found}'" \
    || { log "    ERROR: could not evict images on ${hostname}"; return 1; }
}

handoff() {
  # handoff <hostname> <gpu_id> <op_id> [phase2 args...] — one --timing-only run; JSON on stdout.
  # stderr goes to a per-op log, kept only if the run fails.
  local hostname="$1" gpu_id="$2" op_id="$3" hlog="${LOGS_DIR}/${3}.handoff.log"
  if INVENTORY="$INVENTORY" LOGS_DIR="$LOGS_DIR" bash "${SCRIPT_DIR}/phase2-handoff.sh" \
       --node "$hostname" --op-id "$op_id" --gpu-id "$gpu_id" \
       --isvc-name "$(isvc_for "$hostname")" --timing-only ${HANDOFF_ARGS[@]+"${HANDOFF_ARGS[@]}"} \
       "${@:4}" 2>"$hlog"; then
    rm -f "$hlog"
  else
    log "    ERROR: ${op_id} failed — see ${hlog}" >&2
    tail -5 "$hlog" | sed 's/^/      /' >&2
    return 1
  fi
}

delete_isvc() {
  # The pod holds the GPU until it's gone: the next rep's CUDA fence would fail otherwise.
  # Also uncordon, in case a failed run was SIGKILLed past its trap.
  kubectl --context=serving-cluster delete isvc "$(isvc_for "$1")" -n "$(inv_namespace)" \
    --ignore-not-found --wait=true >/dev/null 2>&1 || true
  kubectl --context=serving-cluster uncordon "$1" >/dev/null 2>&1 || true
}

pass2_timing() {
  local hostname="$1" gpu_class="$2" gpu_id="$3"
  local outdir="${PROFILES_DIR}/${gpu_class}" reps
  reps=$(inv_profile_repetitions)
  local csv="${outdir}/readiness-stages.csv"
  log "Pass 2: readiness stages — ${gpu_class} on ${hostname} (${reps} reps × ${CACHE_STATES[*]})"
  if $DRY_RUN; then
    echo "  DRY: ${reps}× handoff per cache state (${CACHE_STATES[*]}; cold evicts images first) -> ${csv}"; return
  fi
  mkdir -p "$outdir" "$LOGS_DIR"
  [[ -f "$csv" ]] || python3 "${SCRIPT_DIR}/lib/stage_rows.py" header > "$csv"
  c3_header_ok "$csv" || return 1

  local cache_state i op_id json
  for cache_state in "${CACHE_STATES[@]}"; do
    for i in $(seq 1 "$reps"); do
      op_id="profile-${gpu_class}-${cache_state}-$(date +%s)-${i}"
      log "  rep ${i}/${reps} (${cache_state}) op=${op_id}"
      delete_isvc "$hostname"
      [[ "$cache_state" == "cold" ]] && { evict_images "$hostname" || continue; }
      json=$(handoff "$hostname" "$gpu_id" "$op_id") || { delete_isvc "$hostname"; continue; }
      python3 "${SCRIPT_DIR}/lib/stage_rows.py" row "$json" "$i" "$cache_state" "$hostname" 1 >> "$csv"
    done
  done
  delete_isvc "$hostname"
  python3 "${SCRIPT_DIR}/lib/stage_rows.py" summary "$csv"
}

pass2_concurrent() {
  # N nodes are recalled at the same instant (recall barrier) and all pull the model from the
  # one S3 store: tests the paper's serial-staging assumption (b_i stretches with contention,
  # p_i / w_i don't). Warm cache only, so the serving image pull doesn't add its own
  # registry contention on top. lib/stage_overlap.py analyses the result.
  local all=() nodes=() ids=() classes=() hn cls id
  while IFS='|' read -r hn cls id; do all+=("$hn|$cls|$id"); done < <(inv_nodes)
  local conc=${CONC:-${#all[@]}} want=() e
  if [[ -n "$CONC_NODES" ]]; then
    IFS=',' read -ra want <<<"$CONC_NODES"
  else
    for e in "${all[@]:0:$conc}"; do want+=("${e%%|*}"); done
  fi
  local w
  for w in "${want[@]}"; do
    for e in "${all[@]}"; do
      IFS='|' read -r hn cls id <<<"$e"
      [[ "$hn" == "$w" || "${hn##*-worker-}" == "$w" ]] && { nodes+=("$hn"); classes+=("$cls"); ids+=("$id"); }
    done
  done
  (( ${#nodes[@]} == conc )) || { echo "--nodes must name ${conc} inventory nodes (got: ${want[*]})" >&2; exit 1; }

  local label="concurrency-${conc}" first=()
  for e in "${all[@]:0:$conc}"; do first+=("${e%%|*}"); done
  [[ "${nodes[*]}" == "${first[*]}" ]] || label+="-$(printf '%s\n' "${nodes[@]##*-worker-}" | tr -d - | paste -sd-)"
  $STAGING_LOCK && label+="-lock"
  local reps k
  reps=${REPS:-$(inv_profile_repetitions)}  # REPS=1 tops up a run that lost a rep; rows append
  log "Pass 2c: ${conc} simultaneous recalls on ${nodes[*]} (${reps} reps) -> <class>/${label}/"
  if $DRY_RUN; then echo "  DRY: ${reps}× ${conc} barrier-synced handoffs -> ${classes[*]} /${label}"; return; fi
  mkdir -p "$LOGS_DIR"
  for k in "${!nodes[@]}"; do
    mkdir -p "${PROFILES_DIR}/${classes[$k]}/${label}"
    local c="${PROFILES_DIR}/${classes[$k]}/${label}/readiness-stages.csv"
    [[ -f "$c" ]] || python3 "${SCRIPT_DIR}/lib/stage_rows.py" header > "$c"
    c3_header_ok "$c" || return 1
  done

  local i stamp tmp bar pids ready dead p
  tmp=$(mktemp -d)
  for i in $(seq 1 "$reps"); do
    stamp=$(date +%s)
    bar="${tmp}/barrier-${i}"; mkdir -p "$bar"
    log "  rep ${i}/${reps}"
    for k in "${!nodes[@]}"; do delete_isvc "${nodes[$k]}"; done
    pids=()
    for k in "${!nodes[@]}"; do
      local gate=()
      if $STAGING_LOCK; then
        (( k > 0 )) && gate+=(--stage-after "${bar}/staged-$(( k - 1 ))")
        gate+=(--stage-done "${bar}/staged-${k}")
      fi
      handoff "${nodes[$k]}" "${ids[$k]}" "conc${conc}-${stamp}-${i}-${nodes[$k]##*-worker-}" \
        --recall-barrier "$bar" ${gate[@]+"${gate[@]}"} > "${tmp}/${k}.json" &
      pids+=($!)
    done
    # Release once every trainer is steady, or as soon as one handoff dies before getting
    # there (the rest then recall unsynchronised, so the whole rep is dropped).
    while :; do
      ready=$(find "$bar" -name '*.ready' | wc -l)
      dead=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || (( dead++ )) || true; done
      (( ready == conc || dead > 0 )) && break
      sleep 0.2
    done
    touch "${bar}/go"
    wait || true
    if (( ready < conc )); then
      log "    rep ${i} dropped: only ${ready}/${conc} nodes reached the barrier"
    else
      for k in "${!nodes[@]}"; do
        [[ -s "${tmp}/${k}.json" ]] || { log "    ${nodes[$k]} produced no timing (rep ${i})"; continue; }
        python3 "${SCRIPT_DIR}/lib/stage_rows.py" row "$(cat "${tmp}/${k}.json")" \
          "$i" warm "${nodes[$k]}" "$conc" \
          >> "${PROFILES_DIR}/${classes[$k]}/${label}/readiness-stages.csv"
      done
    fi
    for k in "${!nodes[@]}"; do : > "${tmp}/${k}.json"; done
  done
  rm -rf "$tmp"
  for k in "${!nodes[@]}"; do delete_isvc "${nodes[$k]}"; done
  python3 "${SCRIPT_DIR}/lib/stage_overlap.py" "$label" "${PROFILES_DIR}"/*/"${label}"/readiness-stages.csv || true
}

# ── Pass 3: Compatibility matrix (T07, CONTRACTS.md C4) ───────────────────────
#
# One class per call (pick the node with --node; H and M can run in parallel). For every
# models.serving entry × {fp16, fp32}, on the accel runtime (k8s/ragl-transformers-runtime-accel.yaml,
# which loads straight to VRAM, so fit is judged on the GPU and not on the pod's host-RAM limit):
#   cold attempt  images evicted, apply → Ready = cold_start_ms; fit / VRAM / dtype / reason
#   χ = 0         a load failure. A second (warm) attempt must fail the same way, so a one-off
#                 glitch isn't recorded as incompatible. μ is then left empty, never 0.
#   χ = 1         COMPAT_WARM_REPS more apply → Ready (images cached, model still pulled from S3,
#                 same "warm" as pass 2) = warm_start_ms (median); then phase3-slo.sh on the same
#                 runtime gives mu_at_slo_rps. μ = 0.0 with χ = 1 means "below the sweep's λ floor".
# ckpt_restart_ok is filled afterwards by --pass 3k (needs both classes).
#
# P0.5 revision knobs (defaults = the T07 behaviour above):
#   COMPAT_RUNTIME=ragl-vllm-runtime  vLLM ISVC template; precision → `--dtype` ISVC arg
#                     (fp16 half, fp32 float32, bf16 bfloat16), dtype_loaded = the last --dtype in
#                     the pod's merged args. A vLLM load failure crashes the container, so the
#                     reason is the first error line of the crashed container's log.
#   COMPAT_MODELS / COMPAT_PRECISIONS  subset of models.serving / precisions to run.
#   COMPAT_APPEND=true  add rows to the existing matrix instead of rewriting it (keeps the T07
#                     transformers rows); new rows copy that class's ckpt_restart_ok.
#   COMPAT_COLD=false  no image eviction (default for vLLM: the 33 GB image would come back from
#                     Docker Hub, P0.2 decision B); the first attempt then counts as a warm rep
#                     and cold_start_ms stays empty.
#   COMPAT_MU_FROM_C5=true  if profiles/<class>/serving-capacity.csv already has rows for
#                     (model, precision, workload), μ = their median and slo_run_dir = their
#                     run dirs (;-joined) instead of a new sweep.
COMPAT_RUNTIME="${COMPAT_RUNTIME:-ragl-transformers-runtime-accel}"
COMPAT_WORKLOAD="${COMPAT_WORKLOAD:-w1}"
COMPAT_WARM_REPS="${COMPAT_WARM_REPS:-3}"
COMPAT_DEADLINE="${COMPAT_DEADLINE:-900}"   # cold: ~4.5 GB image + 6.2 GB model pull + load
COMPAT_PRECISIONS="${COMPAT_PRECISIONS:-fp16 fp32}"
COMPAT_MODELS="${COMPAT_MODELS:-}"
COMPAT_APPEND="${COMPAT_APPEND:-false}"
COMPAT_MU_FROM_C5="${COMPAT_MU_FROM_C5:-false}"
COMPAT_VLLM=false; [[ "$COMPAT_RUNTIME" == ragl-vllm-runtime ]] && COMPAT_VLLM=true
COMPAT_COLD="${COMPAT_COLD:-$($COMPAT_VLLM && echo false || echo true)}"
C4_HEADER="model,gpu_class,precision,runtime,runtime_image,chi,memory_fit,dtype_loaded,vram_used_mib,cold_start_ms,warm_start_ms,warm_reps,mu_at_slo_rps,workload_id,ckpt_restart_ok,incompatible_reason,slo_run_dir"

compat_apply() {
  # compat_apply <isvc> <model> <precision> <hostname> — template ISVC on COMPAT_RUNTIME.
  local tmpl=isvc-ragl-template.yaml
  $COMPAT_VLLM && tmpl=isvc-ragl-vllm-template.yaml
  RAGL_MODEL_NAME="$2" RAGL_NAMESPACE="$(inv_namespace)" RAGL_SA_NAME="ragl-s3-sa" \
  RAGL_MINIO_BUCKET="$(inv_model_store_bucket)" RAGL_RECALL_START_NS=0 \
  RAGL_ISVC_NAME="$1" RAGL_NODE="$4" \
    envsubst < "${SCRIPT_DIR}/../k8s/${tmpl}" \
    | PRECISION="$3" RUNTIME="$COMPAT_RUNTIME" VLLM="$COMPAT_VLLM" python3 -c "
import os, sys, yaml
doc = yaml.safe_load(sys.stdin)
m = doc['spec']['predictor']['model']
if os.environ['VLLM'] == 'true':
    # Appended after the runtime's --dtype=half by KServe; vLLM keeps the last one.
    m['args'] = ['--dtype=' + {'fp16': 'half', 'fp32': 'float32', 'bf16': 'bfloat16'}[os.environ['PRECISION']]]
else:
    m['env'] = [e for e in m['env'] if e['name'] != 'MODEL_DTYPE'] + \
               [{'name': 'MODEL_DTYPE', 'value': os.environ['PRECISION']}]
m['runtime'] = os.environ['RUNTIME']
print(yaml.safe_dump(doc))
" | kubectl --context=serving-cluster apply -f - >/dev/null
}

compat_delete() {
  kubectl --context=serving-cluster delete isvc "$1" -n "$(inv_namespace)" \
    --ignore-not-found --wait=true >/dev/null 2>&1 || true
}

compat_attempt() {
  # compat_attempt <isvc> <model> <precision> <hostname> <gpu_id>
  # Prints one line: fit|elapsed_ms|vram_mib|dtype|reason. Leaves the ISVC deployed.
  local isvc="$1" model="$2" precision="$3" hostname="$4" gpu_id="$5" ns pod="" ready term health
  ns=$(inv_namespace)
  local t0 deadline
  t0=$(date +%s%N); deadline=$(( $(date +%s) + COMPAT_DEADLINE ))
  compat_apply "$isvc" "$model" "$precision" "$hostname"
  while (( $(date +%s) < deadline )); do
    ready=$(kubectl --context=serving-cluster get isvc "$isvc" -n "$ns" \
      -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}' 2>/dev/null || true)
    pod=$(kubectl --context=serving-cluster get pods -n "$ns" \
      -l "serving.kserve.io/inferenceservice=${isvc}" \
      -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
    if [[ "$ready" == "True" ]]; then
      local ms=$(( ($(date +%s%N) - t0) / 1000000 )) vram dtype
      vram=$(_ssh "$hostname" "nvidia-smi -i ${gpu_id} --query-gpu=memory.used \
        --format=csv,noheader,nounits | head -1 | tr -d ' '" 2>/dev/null || echo "")
      if $COMPAT_VLLM; then
        # vLLM /health has no body: the last --dtype in the pod's merged args.
        dtype=$(kubectl --context=serving-cluster get pod "$pod" -n "$ns" -o json 2>/dev/null \
          | python3 -c 'import json,sys; c=[c for c in json.load(sys.stdin)["spec"]["containers"] if c["name"]=="kserve-container"][0]; print([x.split("=",1)[1] for x in c.get("args",[]) if x.startswith("--dtype=")][-1])' 2>/dev/null || true)
      else
        # The precision the runtime really loaded, via the API server's pod proxy.
        dtype=$(kubectl --context=serving-cluster get --raw \
          "/api/v1/namespaces/${ns}/pods/${pod}:8000/proxy/health" 2>/dev/null \
          | python3 -c "import json,sys; print(json.load(sys.stdin).get('dtype',''))" 2>/dev/null || true)
      fi
      echo "true|${ms}|${vram}|${dtype}|"; return
    fi
    if [[ -n "$pod" ]] && $COMPAT_VLLM; then
      # vLLM exits on a load failure (OOM, unsupported dtype). Judge only once the container has
      # terminated at least once, from that container's log: an out-of-memory line if there is
      # one, else the first *Error line that isn't vLLM's "Engine core initialization failed"
      # wrapper (the root cause; P0.5 run recorded the wrapper for bf16 on M). The
      # "(EngineCore pid=N) ERROR <date> [file:line]" log prefix is stripped.
      local restarts clog line
      restarts=$(kubectl --context=serving-cluster get pod "$pod" -n "$ns" \
        -o jsonpath='{.status.containerStatuses[?(@.name=="kserve-container")].restartCount}' 2>/dev/null || true)
      if [[ "${restarts:-0}" =~ ^[1-9] ]]; then
        clog=$(kubectl --context=serving-cluster logs "$pod" -n "$ns" -c kserve-container --previous 2>/dev/null || true)
        clog=$(sed -E 's/^\([A-Za-z]+ pid=[0-9]+\) [A-Z]+ [0-9-]+ [0-9:]+ \[[^]]*\] *//' <<<"$clog")
        line=$(grep -iE -m1 "out of memory|OutOfMemoryError|No available memory|not enough memory|insufficient memory" <<<"$clog" || true)
        if [[ -n "$line" ]]; then
          echo "false||||out of memory: $(tr -d ',"|' <<<"$line" | cut -c1-220)"; return
        fi
        line=$(grep -E "^[A-Za-z_.]*(Error|Exception):" <<<"$clog" | grep -v "Engine core initialization failed" | head -1 || true)
        [[ -n "$line" ]] || line=$(grep -E "(Error|Exception):" <<<"$clog" | tail -1 || true)
        echo "false||||load error: $(tr -d ',"|' <<<"${line:-container exited, no error line}" | cut -c1-220)"; return
      fi
      sleep 5; continue
    fi
    # Failure signals. A CUDA OOM doesn't kill the container: app.py catches the load error
    # and /health answers 503 with it. A host-RAM OOM is an OOMKilled termination.
    if [[ -n "$pod" ]]; then
      term=$(kubectl --context=serving-cluster get pod "$pod" -n "$ns" \
        -o jsonpath='{.status.containerStatuses[?(@.name=="kserve-container")].lastState.terminated.reason}{.status.containerStatuses[?(@.name=="kserve-container")].state.terminated.reason}' \
        2>/dev/null || true)
      if [[ "$term" == *OOMKilled* ]]; then
        echo "false|||| OOMKilled (host RAM limit) at ${precision}"; return
      fi
      if kubectl --context=serving-cluster logs "$pod" -n "$ns" -c kserve-container 2>/dev/null \
           | grep -qi "out of memory"; then
        local line
        line=$(kubectl --context=serving-cluster logs "$pod" -n "$ns" -c kserve-container 2>/dev/null \
          | grep -i -m1 "out of memory" | tr -d ',"' | cut -c1-200)
        echo "false||||CUDA out of memory: ${line}"; return
      fi
      health=$(kubectl --context=serving-cluster get --raw \
        "/api/v1/namespaces/${ns}/pods/${pod}:8000/proxy/health" 2>&1 || true)
      if [[ "$health" == *503* && "$health" != *"still loading"* && "$health" == *detail* ]]; then
        echo "false||||load error: $(tr -d ',"\n' <<<"$health" | cut -c1-200)"; return
      fi
    fi
    sleep 5
  done
  echo "false||||timeout: not Ready within ${COMPAT_DEADLINE}s"
}

pass3_compat() {
  local hostname="$1" gpu_class="$2" gpu_id="$3"
  local outdir="${PROFILES_DIR}/${gpu_class}" csv models image
  csv="${outdir}/compatibility-matrix.csv"
  models="${COMPAT_MODELS:-$(_inv "[m['name'] for m in d['models']['serving']]")}"
  log "Pass 3: compatibility matrix — class ${gpu_class} on ${hostname}, runtime ${COMPAT_RUNTIME}"
  log "  models: $(echo $models) × ${COMPAT_PRECISIONS}; workload ${COMPAT_WORKLOAD}; warm reps ${COMPAT_WARM_REPS}"
  log "  cold=${COMPAT_COLD} append=${COMPAT_APPEND} mu_from_c5=${COMPAT_MU_FROM_C5}"
  if $DRY_RUN; then echo "  DRY: would $($COMPAT_APPEND && echo append to || echo write) ${csv}"; return; fi
  image=$(kubectl --context=serving-cluster get clusterservingruntime "$COMPAT_RUNTIME" \
    -o jsonpath='{.spec.containers[0].image}') || { log "  ERROR: runtime ${COMPAT_RUNTIME} not found"; return 1; }
  [[ "$image" == *FILL_AFTER_PUSH* ]] && { log "  ERROR: ${COMPAT_RUNTIME} image digest not filled"; return 1; }
  mkdir -p "$outdir" "$LOGS_DIR"
  local ckpt_ok=""
  [[ -f "$csv" ]] && cp "$csv" "${csv}.$(date +%Y%m%dT%H%M%S).bak"
  if $COMPAT_APPEND && [[ -f "$csv" ]]; then
    [[ "$(head -1 "$csv")" == "$C4_HEADER" ]] || { log "  ERROR: ${csv} header is not C4"; return 1; }
    ckpt_ok=$(python3 -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); print(r[0]['ckpt_restart_ok'] if r else '')" "$csv")
  else
    echo "$C4_HEADER" > "$csv"
  fi

  local model precision isvc r fit cold vram dtype reason chi warm warm_ms mu run_dir slo_log
  for model in $models; do
    for precision in $COMPAT_PRECISIONS; do
      # Node in the name: H and M run in parallel in one namespace (same name = one ISVC).
      isvc="ragl-compat-${model}-${precision}-${hostname##*-worker-}"
      compat_delete "$isvc"
      if $COMPAT_COLD; then
        log "  ${model} × ${gpu_class} × ${precision}: cold attempt (evicting images)"
        evict_images "$hostname" || return 1
      else
        log "  ${model} × ${gpu_class} × ${precision}: first attempt (images cached, no eviction)"
      fi
      r=$(compat_attempt "$isvc" "$model" "$precision" "$hostname" "$gpu_id")
      IFS='|' read -r fit cold vram dtype reason <<<"$r"
      log "    fit=${fit} t=${cold:-?}ms vram=${vram:-?}MiB dtype=${dtype:-?} ${reason}"
      compat_delete "$isvc"
      chi=1; warm=(); mu=""; run_dir=""
      if [[ "$fit" == true ]]; then
        local i first=1
        if ! $COMPAT_COLD; then warm+=("$cold"); cold=""; first=2; log "    warm rep 1: ${warm[-1]} ms"; fi
        for i in $(seq "$first" "$COMPAT_WARM_REPS"); do
          r=$(compat_attempt "$isvc" "$model" "$precision" "$hostname" "$gpu_id")
          compat_delete "$isvc"
          [[ "${r%%|*}" == true ]] || { log "    warm rep ${i} failed: ${r##*|}"; continue; }
          warm+=("$(cut -d'|' -f2 <<<"$r")"); log "    warm rep ${i}: ${warm[-1]} ms"
        done
        local c5_mu=""
        if $COMPAT_MU_FROM_C5 && [[ -f "${outdir}/serving-capacity.csv" ]]; then
          c5_mu=$(python3 - "${outdir}/serving-capacity.csv" "$model" "$precision" "$COMPAT_WORKLOAD" <<'PYEOF'
import csv, statistics, sys
rows = [r for r in csv.DictReader(open(sys.argv[1]))
        if (r["model"], r["precision"], r["workload_id"]) == tuple(sys.argv[2:5]) and r["mu_at_slo_rps"]]
if rows:
    print(f'{statistics.median(float(r["mu_at_slo_rps"]) for r in rows)}|' + ";".join(r["run_dir"] for r in rows))
PYEOF
)
        fi
        if [[ -n "$c5_mu" ]]; then
          mu="${c5_mu%%|*}"; run_dir="${c5_mu#*|}"
          log "    μ = ${mu} rps (median of existing serving-capacity.csv rows, no new sweep)"
        else
        log "    μ at SLO via phase3-slo.sh (${COMPAT_WORKLOAD})"
        slo_log="${LOGS_DIR}/compat-slo-${gpu_class}-${model}-${precision}-$(date +%s).log"
        if C5_CSV="${outdir}/compat-serving-capacity.csv" INVENTORY="$INVENTORY" \
             bash "${SCRIPT_DIR}/phase3-slo.sh" --workload "$COMPAT_WORKLOAD" --node "$hostname" \
             --model "$model" --precision "$precision" --runtime "$COMPAT_RUNTIME" >"$slo_log" 2>&1; then
          mu=$(sed -n 's/^μ at SLO = \([0-9.]*\) rps.*/\1/p' "$slo_log" | tail -1)
          run_dir=$(sed -n 's/^Results   : //p' "$slo_log" | tail -1); run_dir="${run_dir#"${SCRIPT_DIR%/scripts}/"}"
          log "    μ = ${mu} rps"
        else
          log "    ERROR: phase3-slo.sh failed — see ${slo_log}"; tail -3 "$slo_log" | sed 's/^/      /'
        fi
        compat_delete "ragl-slo-${model}-${precision}-${hostname##*-worker-}"
        fi
      else
        log "    confirming: second (warm) attempt"
        r=$(compat_attempt "$isvc" "$model" "$precision" "$hostname" "$gpu_id")
        compat_delete "$isvc"
        if [[ "${r%%|*}" == true ]]; then
          log "    WARNING: second attempt fit; first failure was transient — re-run this config"
          reason="UNCONFIRMED: first attempt failed (${reason}), second fit"
        fi
        chi=0
      fi
      # memory_fit is only known when the load ran out of memory or succeeded; a software
      # refusal (e.g. bf16 on Turing) says nothing about fit.
      local memfit="$fit"
      [[ "$fit" == false && "$reason" != *"out of memory"* && "$reason" != *OOMKilled* ]] && memfit=""
      warm_ms=$(printf '%s\n' "${warm[@]}" | sort -n | awk '{a[NR]=$1} END{if(NR) print a[int((NR+1)/2)]}')
      python3 -c "import csv,sys; csv.writer(sys.stdout, lineterminator='\n').writerow(sys.argv[1:])" \
        "$model" "$gpu_class" "$precision" "$COMPAT_RUNTIME" "$image" "$chi" "$memfit" "$dtype" "$vram" \
        "$cold" "$warm_ms" "${#warm[@]}" "$mu" "$( ((chi)) && echo "$COMPAT_WORKLOAD")" "$ckpt_ok" "${reason# }" "$run_dir" >> "$csv"
    done
  done
  log "  Written: ${csv}"
  column -s, -t < "$csv" | cut -c1-200 || true
}

# ── Pass 3k: cross-class checkpoint restart (fills ckpt_restart_ok) ───────────
#
# A training checkpoint written on class X resumes on class Y. The trainer (ragl-train:latest,
# DistilBERT, same as phase2/phase4) runs on the source node to steady state, is recalled with
# SIGTERM, writes final/; final/ goes node → RAGL SeaweedFS (checkpoint bucket) → node, as in
# phase2, and a resume to step S+5 runs on the destination GPU. The prefix is deleted after. Pass = exit 0, resumed from S, reached S+5 (the
# phase2 --verify-resume check). The result is per destination class, so every row of that
# class's matrix gets it. Both directions with --nodes A,B.
ckpt_cross() {
  # ckpt_cross <src_host> <src_gpu> <dst_host> <dst_gpu> — prints true|false, or empty when the
  # harness failed before the resume ran (not measured, not "incompatible"); reason on stderr
  local src="$1" sg="$2" dst="$3" dg="$4" id="compat-ck-$(date +%s)-$RANDOM" logs step from end target
  local ck="/tmp/ragl-checkpoints/${id}" hf="\$HOME/ragl-hf-cache" ok=false
  local LOGTS="python3 ${SCRIPT_DIR}/lib/logts.py" bucket menv
  bucket=$(inv_checkpoint_bucket)
  menv="-e MINIO_ENDPOINT=http://$(kubectl --context=serving-cluster -n minio get svc minio \
    -o jsonpath='{.spec.clusterIP}'):9000 -e MINIO_ACCESS_KEY=\${MINIO_ACCESS_KEY:-minioadmin} \
    -e MINIO_SECRET_KEY=\${MINIO_SECRET_KEY:-minioadmin}"
  # Bug #27: nothing else deletes checkpoints from the bucket
  _s3rm() { node_ssh_stdin "$src" "docker run -i --rm --network host ${menv} --entrypoint python3 \
    ragl-train:latest - ${bucket} ${id}" >/dev/null 2>&1 <<'PYEOF' || log "    WARN: S3 ${bucket}/${id} not deleted" >&2
import os, sys
from minio import Minio
ep = os.environ["MINIO_ENDPOINT"]
c = Minio(ep.split("://")[-1], os.environ["MINIO_ACCESS_KEY"], os.environ["MINIO_SECRET_KEY"],
          secure=ep.startswith("https://"))
for o in c.list_objects(sys.argv[1], prefix=sys.argv[2] + "/", recursive=True):
    c.remove_object(sys.argv[1], o.object_name)
PYEOF
  }
  _rm() { _ssh "$1" "docker rm -f ${id} >/dev/null 2>&1; docker run --rm --entrypoint rm \
    -v /tmp/ragl-checkpoints:/c ragl-train:latest -rf /c/${id}" >/dev/null 2>&1 || true; }
  log "  ${src##*-worker-} → ${dst##*-worker-}: train to steady state, SIGTERM" >&2
  _ssh "$src" "mkdir -p ${ck} ${hf} && docker run -d --gpus device=${sg} --name ${id} \
    -v ${ck}:/checkpoints -v ${hf}:/root/.cache/huggingface ragl-train:latest \
    --checkpoint-dir /checkpoints --max-steps 9999 --batch-size 4 --log-interval 20 >/dev/null" || { echo; return; }
  local deadline=$(( $(date +%s) + 600 ))
  until _ssh "$src" "docker logs ${id} 2>&1 | grep -q samples_per_sec"; do
    (( $(date +%s) < deadline )) || { log "    trainer not steady in 600s" >&2; _rm "$src"; echo; return; }
    sleep 3
  done
  _ssh "$src" "docker kill --signal=SIGTERM ${id} >/dev/null"
  deadline=$(( $(date +%s) + 120 ))
  until _ssh "$src" "docker logs ${id} 2>&1 | grep -q '\"event\": \"checkpoint\"'"; do
    (( $(date +%s) < deadline )) || { log "    no checkpoint in 120s" >&2; _rm "$src"; echo; return; }
    sleep 1
  done
  logs=$(_ssh "$src" "docker logs ${id} 2>&1")
  step=$($LOGTS trainer-field checkpoint step <<<"$logs")
  [[ "$($LOGTS trainer-field checkpoint resumable <<<"$logs")" == true ]] \
    || { log "    checkpoint not resumable" >&2; _rm "$src"; echo; return; }
  target=$(( step + 5 ))
  log "    checkpoint at step ${step}; via S3 ${bucket}/${id} to ${dst##*-worker-}" >&2
  # Node → S3 → node, like phase2: an operator relay of ~770 MB dies with the operator's link.
  # The upload reads root-owned final/ inside the image; --network host reaches the ClusterIP.
  _ssh "$src" "docker run --rm --network host ${menv} -v ${ck}/final:/checkpoint:ro \
    --entrypoint bash ragl-train:latest /app/upload_checkpoint.sh /checkpoint ${bucket} ${id} >&2" \
    || { log "    S3 upload failed" >&2; _rm "$src"; _s3rm; echo; return; }
  _rm "$src"
  local rc=0
  logs=$(_ssh "$dst" "mkdir -p ${hf} && docker run --rm --network host ${menv} --gpus device=${dg} \
    -v ${hf}:/root/.cache/huggingface --entrypoint bash ragl-train:latest -c \
    '/app/download_checkpoint.sh ${bucket} ${id} /tmp/ck >&2 && python train.py \
     --checkpoint-dir /tmp/out --resume-from /tmp/ck --max-steps ${target} --batch-size 4 --log-interval 1'" 2>&1) || rc=$?
  _s3rm
  if (( rc )); then
    tail -5 <<<"$logs" >&2
    # A download failure is the harness, not the GPU class: only a failed resume counts as false
    grep -q '"event": "train_begin"' <<<"$logs" && echo false || echo
    return
  fi
  from=$($LOGTS trainer-field train_begin from_step <<<"$logs" || true)
  end=$($LOGTS trainer-field checkpoint step <<<"$logs" || true)
  [[ "$from" == "$step" && "$end" == "$target" ]] && ok=true
  log "    saved ${step}, resumed from ${from:-?}, reached ${end:-?} (want ${target}): ${ok}" >&2
  echo "$ok"
}

pass3_ckpt() {
  local all=() e hn cls id want=() a=() b=()
  while IFS='|' read -r hn cls id; do all+=("$hn|$cls|$id"); done < <(inv_nodes)
  IFS=',' read -ra want <<<"${CONC_NODES:?--pass 3k needs --nodes SRC,DST (one node per class)}"
  (( ${#want[@]} == 2 )) || { echo "--nodes must name 2 nodes" >&2; exit 1; }
  for e in "${all[@]}"; do
    IFS='|' read -r hn cls id <<<"$e"
    [[ "$hn" == "${want[0]}" || "${hn##*-worker-}" == "${want[0]}" ]] && a=("$hn" "$cls" "$id")
    [[ "$hn" == "${want[1]}" || "${hn##*-worker-}" == "${want[1]}" ]] && b=("$hn" "$cls" "$id")
  done
  (( ${#a[@]} && ${#b[@]} )) || { echo "--nodes: not inventory nodes: ${want[*]}" >&2; exit 1; }
  [[ "${a[1]}" != "${b[1]}" ]] || { echo "--nodes must be two different classes" >&2; exit 1; }
  log "Pass 3k: cross-class checkpoint restart ${a[1]} ↔ ${b[1]}"
  $DRY_RUN && { echo "  DRY: ${a[0]} → ${b[0]} and back; fills ckpt_restart_ok"; return; }
  local ab ba
  ab=$(ckpt_cross "${a[0]}" "${a[2]}" "${b[0]}" "${b[2]}")   # lands on b's class
  ba=$(ckpt_cross "${b[0]}" "${b[2]}" "${a[0]}" "${a[2]}")   # lands on a's class
  fill() {
    local f="${PROFILES_DIR}/$1/compatibility-matrix.csv"
    [[ -f "$f" ]] || { log "  no ${f} yet (run --pass 3 first); result ${2}"; return; }
    [[ -n "$2" ]] || { log "  ${1}: not measured (harness error above); ckpt_restart_ok left as is"; return; }
    python3 - "$f" "$2" <<'PYEOF'
import csv, sys
f, v = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(f)))
for r in rows: r["ckpt_restart_ok"] = v
w = csv.DictWriter(open(f, "w"), fieldnames=rows[0].keys(), lineterminator="\n")
w.writeheader(); w.writerows(rows)
PYEOF
    log "  ${1}: ckpt_restart_ok=${2} (checkpoint from the other class resumes here)"
  }
  fill "${b[1]}" "$ab"; fill "${a[1]}" "$ba"
}

# ── Main ───────────────────────────────────────────────────────────────────────

# One pass per unique GPU class (not per node — hardware.yaml is class-level)
declare -A SEEN_CLASS=()

while IFS='|' read -r hostname gpu_class gpu_id; do
  [[ -n "$ONLY_NODE" && "$hostname" != "$ONLY_NODE" ]] && continue
  echo ""
  echo "=========================================="
  echo "GPU class: ${gpu_class} | node: ${hostname}"
  echo "=========================================="

  [[ "$PASS" == "1" || "$PASS" == "all" ]] && pass1_hardware "$hostname" "$gpu_class"

  if [[ "$PASS" == "2" || "$PASS" == "all" ]]; then
    pass2_timing "$hostname" "$gpu_class" "$gpu_id"
  fi

  # Pass 3 only needs one node per class
  if [[ "$PASS" == "3" || "$PASS" == "all" ]]; then
    if [[ -z "${SEEN_CLASS[$gpu_class]:-}" ]]; then
      SEEN_CLASS[$gpu_class]=1
      pass3_compat "$hostname" "$gpu_class" "$gpu_id"
    else
      log "Pass 3: skipping ${hostname} — class ${gpu_class} already covered"
    fi
  fi

done < <(inv_nodes)

# Concurrent handoffs span all nodes, so they run once, after the per-node loop
if [[ "$PASS" == "2c" || "$PASS" == "all" ]] && [[ -z "$ONLY_NODE" ]]; then
  pass2_concurrent
fi
[[ "$PASS" == "3k" ]] && pass3_ckpt

echo ""
echo "Phase 1 complete. Profiles written to ${PROFILES_DIR}/"
