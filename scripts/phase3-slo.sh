#!/usr/bin/env bash
# phase3-slo.sh — serving capacity μ at a request-level SLO (todo.md #4 inputs, CONTRACTS.md C5)
#
# μ_mc(ξ) (main.tex:287) := the highest open-loop Poisson arrival rate λ at which workload ξ
# (workloads/<id>.yaml) still meets its SLO: TTFT p95 and ITL p95 under target, with
# timeouts / errors / rejections counted as misses. Requests go to app.py /generate_stream,
# so TTFT and ITL are per-token timings, not one end-to-end number.
#
# Usage:
#   ./phase3-slo.sh --workload ID --node HOSTNAME [--precision fp32|fp16|bf16] [--keep-isvc]
#                   [--model NAME] [--runtime NAME] [--arrival-seed N] [--resume-dir DIR]
#   ./phase3-slo.sh --workload ID --isvc-name NAME [--lambda RPS]
#   (either form) [--dry-run]
#
#   --node:      deploy ragl-slo-<model>-<precision> pinned to HOSTNAME (same template as the
#                experiment ISVC, MODEL_DTYPE overridden), wait Ready, warm up, sweep λ, append
#                a C5 row to profiles/<class>/serving-capacity.csv, delete the ISVC on exit
#                (unless --keep-isvc).
#   --isvc-name: measure an already-deployed ISVC instead (T10). Precision is read from /health.
#   --lambda:    one probe at a fixed λ, print its summary, no sweep and no C5 row.
#   --model:     a models.serving name from the inventory (default: the first, the main-run
#                model). Added by T07 for the compatibility matrix.
#   --runtime:   ClusterServingRuntime for the --node ISVC (default: the template's,
#                ragl-transformers-runtime). T07 uses ragl-transformers-runtime-accel.
#                Ignored for vLLM workloads (below).
#   --arrival-seed: arrival-time seed (default: the workload seed). Prompts stay the same, so
#                sweeps with different seeds measure arrival-sampling noise (P0.4 option 4).
#   --resume-dir: continue a sweep whose run dir (results/slo/...) already has probes in
#                sweep.jsonl (e.g. after an SSH drop killed the script). Same workload, node
#                class and arrival seed as the original run, or the sweep mixes two runs.
#
# SSH drops (exit 255 from node_ssh, seen on the jump host 2026-10-19): a probe is retried up to
# 2 more times after 60 s; the partial file is kept as lambda-<λ>.ssh-drop-<n>.jsonl.
#
# vLLM workloads (`api: openai-completions`, e.g. w2; P0.4 revision): the --node ISVC uses
# k8s/isvc-ragl-vllm-template.yaml (runtime ragl-vllm-runtime), --model defaults to the
# workload's `model`, and requests go to /v1/completions streamed. --precision defaults to fp16
# (the runtime's --dtype=half); fp32 / bf16 add `--dtype=float32|bfloat16` as ISVC args, which
# KServe appends after the runtime's args, so vLLM takes the last one (P0.5 revision matrix).
# The precision recorded is the last --dtype in the running pod's merged args.
#
# The load generator (lib/slo_loadgen.py) runs on the node hosting the serving pod, over
# node_ssh: the ISVC ClusterIP isn't reachable from the operator machine (bug #13).
#
# Outputs (gitignored):
#   results/slo/<workload>_<class>_<precision>_<node>_<ts>/lambda-<λ>.jsonl   per-request rows
#   results/slo/<...>/sweep.jsonl                                           one summary per λ
#   profiles/<class>/serving-capacity.csv                                   C5, appended
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="${SCRIPT_DIR}/.."
INVENTORY="${INVENTORY:-${EXP_DIR}/gpu-inventory.yaml}"
source "${SCRIPT_DIR}/lib/inventory.sh"
source "${SCRIPT_DIR}/lib/ssh.sh"
STATS="python3 ${SCRIPT_DIR}/lib/slo_stats.py"

WORKLOAD=""; NODE=""; ISVC=""; PRECISION=""; LAMBDA=""; KEEP_ISVC=false; DRY_RUN=false
MODEL=""; RUNTIME=""; ARRIVAL_SEED=""; RESUME_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --workload)  WORKLOAD="$2";  shift ;;
    --node)      NODE="$2";      shift ;;
    --isvc-name) ISVC="$2";      shift ;;
    --precision) PRECISION="$2"; shift ;;
    --lambda)    LAMBDA="$2";    shift ;;
    --keep-isvc) KEEP_ISVC=true ;;
    --dry-run)   DRY_RUN=true ;;
    --model)     MODEL="$2";     shift ;;
    --runtime)   RUNTIME="$2";   shift ;;
    --arrival-seed) ARRIVAL_SEED="$2"; shift ;;
    --resume-dir) RESUME_DIR="$2"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
  shift
done

die() { echo "ERROR: $*" >&2; exit 1; }
log() { echo "[$(date +%H:%M:%S)] $*" >&2; }
kc()  { kubectl --context=serving-cluster "$@"; }

WL_FILE="${EXP_DIR}/workloads/${WORKLOAD}.yaml"
[[ -n "$WORKLOAD" && -f "$WL_FILE" ]] || die "--workload ID required (workloads/<ID>.yaml)"
if [[ -n "$NODE" && -n "$ISVC" ]] || [[ -z "$NODE" && -z "$ISVC" ]]; then
  die "give exactly one of --node or --isvc-name"
fi
WL_API=$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1])).get("api", ""))' "$WL_FILE")
if [[ "$WL_API" == openai-completions ]]; then
  VLLM=true
  MODEL="${MODEL:-$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["model"])' "$WL_FILE")}"
  PRECISION="${PRECISION:-fp16}"
  RUNTIME="ragl-vllm-runtime"
else
  VLLM=false
  PRECISION="${PRECISION:-fp32}"
fi
[[ "$PRECISION" =~ ^(fp32|fp16|bf16)$ ]] || die "--precision must be fp32, fp16 or bf16"
[[ -z "$ARRIVAL_SEED" || "$ARRIVAL_SEED" =~ ^[0-9]+$ ]] || die "--arrival-seed must be an integer"
MODEL="${MODEL:-$(inv_serving_model_name)}"
_inv "[m['name'] for m in d['models']['serving']]" | tr " " "\n" | grep -qx "${MODEL}" \
  || die "--model ${MODEL} is not in models.serving"
NAMESPACE=$(inv_namespace)
DEPLOYED=false
if [[ -n "$NODE" ]]; then
  # Node in the name so sweeps on different nodes can run at once (T07 runs H and M together).
  ISVC="ragl-slo-${MODEL}-${PRECISION}-${NODE##*-worker-}"
  DEPLOYED=true
fi
# The loadgen gets the served model name (vLLM serves it as the ISVC name) and the arrival
# seed inside the workload JSON.
WL_JSON=$($STATS workload-json "$WL_FILE" | ISVC="$ISVC" ARRIVAL_SEED="$ARRIVAL_SEED" python3 -c '
import json, os, sys
w = json.load(sys.stdin)
w["served_model"] = os.environ["ISVC"]
if os.environ["ARRIVAL_SEED"]:
    w.setdefault("arrival", {})["seed"] = int(os.environ["ARRIVAL_SEED"])
print(json.dumps(w))')
ARRIVAL_SEED_EFF=$(python3 -c 'import json,sys; w=json.loads(sys.argv[1]); print(w.get("arrival", {}).get("seed", w["seed"]))' "$WL_JSON")

# ── Deploy (--node) ───────────────────────────────────────────────────────────
cleanup() {
  if $DEPLOYED && ! $KEEP_ISVC && ! $DRY_RUN; then
    log "deleting ISVC ${ISVC}"
    kc delete isvc "$ISVC" -n "$NAMESPACE" --ignore-not-found --wait=false >/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if $DRY_RUN; then
  echo "DRY: workload ${WORKLOAD}: $(python3 -c 'import json,sys; w=json.loads(sys.argv[1]); print(w["slo"], w["sweep"])' "$WL_JSON")"
  $DEPLOYED && echo "DRY: would deploy ${ISVC} (${PRECISION}) on ${NODE}, sweep λ, delete it"
  $DEPLOYED || echo "DRY: would measure existing ISVC ${ISVC}${LAMBDA:+ at λ=${LAMBDA}}"
  exit 0
fi

if $DEPLOYED; then
  node_has_ssh "$NODE" || die "${NODE} has no ssh block in the inventory"
  if kc get isvc "$ISVC" -n "$NAMESPACE" >/dev/null 2>&1; then
    die "${ISVC} already exists; delete it or use --isvc-name ${ISVC}"
  fi
  log "deploying ${ISVC} (${PRECISION}) on ${NODE}"
  RAGL_MINIO_BUCKET=$(inv_model_store_bucket)
  export RAGL_MODEL_NAME="$MODEL" RAGL_NAMESPACE="$NAMESPACE" RAGL_SA_NAME="ragl-s3-sa" \
         RAGL_MINIO_BUCKET RAGL_RECALL_START_NS=0 \
         RAGL_ISVC_NAME="$ISVC" RAGL_NODE="$NODE"
  if $VLLM; then
    envsubst < "${EXP_DIR}/k8s/isvc-ragl-vllm-template.yaml" | PRECISION="$PRECISION" python3 -c "
import os, sys, yaml
doc = yaml.safe_load(sys.stdin)
dt = {'fp16': 'half', 'fp32': 'float32', 'bf16': 'bfloat16'}[os.environ['PRECISION']]
if dt != 'half':
    doc['spec']['predictor']['model']['args'] = ['--dtype=' + dt]
print(yaml.safe_dump(doc))
" | kc apply -f - >/dev/null
  else
    envsubst < "${EXP_DIR}/k8s/isvc-ragl-template.yaml" | PRECISION="$PRECISION" RUNTIME="$RUNTIME" python3 -c "
import os, sys, yaml
doc = yaml.safe_load(sys.stdin)
m = doc['spec']['predictor']['model']
m['env'] = [e for e in m['env'] if e['name'] != 'MODEL_DTYPE'] + \
           [{'name': 'MODEL_DTYPE', 'value': os.environ['PRECISION']}]
if os.environ['RUNTIME']:
    m['runtime'] = os.environ['RUNTIME']
print(yaml.safe_dump(doc))
" | kc apply -f - >/dev/null
  fi
  # vLLM: 6.2 GB model pull + ~2 min engine init (P0.3), so allow 15 min
  deadline=$(( $(date +%s) + 900 ))
  until kc get isvc "$ISVC" -n "$NAMESPACE" \
        -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}' 2>/dev/null | grep -q True; do
    (( $(date +%s) < deadline )) || die "${ISVC} not Ready within 900s"
    sleep 5
  done
fi

SVC_IP=$(kc get svc -n "$NAMESPACE" -l "serving.kserve.io/inferenceservice=${ISVC}" \
  -o jsonpath='{.items[0].spec.clusterIP}' 2>/dev/null || echo "")
POD=$(kc get pods -n "$NAMESPACE" -l "serving.kserve.io/inferenceservice=${ISVC}" \
  --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")
LOAD_NODE=$(kc get pod "$POD" -n "$NAMESPACE" -o jsonpath='{.spec.nodeName}' 2>/dev/null || echo "")
[[ -n "$SVC_IP" && -n "$POD" && -n "$LOAD_NODE" ]] || die "${ISVC} not deployed / no running pod"
node_has_ssh "$LOAD_NODE" || die "${LOAD_NODE} has no ssh block in the inventory"
URL="http://${SVC_IP}:80"   # Service port 80 → container 8000 (transformers) / 8080 (vLLM)

if $VLLM; then
  # vLLM /health has no body: the dtype is the last --dtype in the pod's merged args
  # (runtime args + ISVC args).
  RUNTIME=$(kc get isvc "$ISVC" -n "$NAMESPACE" -o jsonpath='{.spec.predictor.model.runtime}')
  DTYPE=$(kc get pod "$POD" -n "$NAMESPACE" -o json \
    | python3 -c 'import json,sys; c=[c for c in json.load(sys.stdin)["spec"]["containers"] if c["name"]=="kserve-container"][0]; print([x.split("=",1)[1] for x in c.get("args",[]) if x.startswith("--dtype=")][-1])')
  case "$DTYPE" in
    half|float16) PRECISION=fp16 ;; float32|float) PRECISION=fp32 ;; bfloat16) PRECISION=bf16 ;;
    *) die "unexpected vLLM --dtype ${DTYPE}" ;;
  esac
else
  # What actually loaded, from the pod itself (API-server proxy, no ClusterIP needed here).
  DTYPE=$(kc get --raw "/api/v1/namespaces/${NAMESPACE}/pods/${POD}:8000/proxy/health" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["dtype"])')
  case "$DTYPE" in
    torch.float32) PRECISION=fp32 ;; torch.float16) PRECISION=fp16 ;; torch.bfloat16) PRECISION=bf16 ;;
    *) die "unexpected dtype from /health: ${DTYPE}" ;;
  esac
  RUNTIME=$(kc get isvc "$ISVC" -n "$NAMESPACE" -o jsonpath='{.spec.predictor.model.runtime}' 2>/dev/null || echo "")
fi
GPU_CLASS=$(python3 -c "
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
print(next(n['gpu_class'] for n in d['nodes'] if n['hostname'] == sys.argv[2]))" "$INVENTORY" "$LOAD_NODE")

if [[ -n "$RESUME_DIR" ]]; then
  RUN_DIR="$(cd "$RESUME_DIR" && pwd)" || die "--resume-dir ${RESUME_DIR} does not exist"
  [[ "$(basename "$RUN_DIR")" == "${WORKLOAD}_${GPU_CLASS}_${PRECISION}_${LOAD_NODE#serving-worker-}${ARRIVAL_SEED:+_s${ARRIVAL_SEED}}_"* ]] \
    || die "--resume-dir $(basename "$RUN_DIR") does not match workload/class/precision/node/seed of this run"
else
  RUN_DIR="${EXP_DIR}/results/slo/${WORKLOAD}_${GPU_CLASS}_${PRECISION}_${LOAD_NODE#serving-worker-}${ARRIVAL_SEED:+_s${ARRIVAL_SEED}}_$(date +%Y%m%dT%H%M%S)"
  mkdir -p "$RUN_DIR"
fi
SWEEP="${RUN_DIR}/sweep.jsonl"

echo "=== Phase 3: μ at SLO — workload=${WORKLOAD} model=${MODEL} ${PRECISION} class=${GPU_CLASS} ==="
echo "ISVC      : ${ISVC} (pod ${POD} on ${LOAD_NODE}, runtime ${RUNTIME:-template default}), load generated on that node"
echo "Arrivals  : seed ${ARRIVAL_SEED_EFF}"
echo "SLO       : $(python3 -c 'import json,sys; s=json.loads(sys.argv[1])["slo"]; print(f"TTFT p95 <= {s["ttft_p95_ms"]} ms, ITL p95 <= {s["itl_p95_ms"]} ms, failures = misses")' "$WL_JSON")"
echo "Results   : ${RUN_DIR}"
echo ""

# The workload goes base64-encoded: ssh hands the command to the remote shell, which would
# strip the quotes inside raw JSON.
WL_B64=$(printf '%s' "$WL_JSON" | base64 -w0)
loadgen() { node_ssh_stdin "$LOAD_NODE" python3 - "$URL" "$WL_B64" "$@" < "${SCRIPT_DIR}/lib/slo_loadgen.py"; }

# Warm-up outside the measured window: first CUDA kernels / allocator growth are not capacity.
log "warm-up: 5 sequential streaming requests"
if $VLLM; then
  loadgen 0 --warmup 5 || die "warm-up failed against ${URL}/v1/completions"
else
  loadgen 0 --warmup 5 || die "warm-up failed — is /generate_stream in the deployed app.py? (kubectl apply -f k8s/model-server-app-configmap.yaml, then redeploy)"
fi

probe() {
  local lam="$1" raw="${RUN_DIR}/lambda-$1.jsonl" summary try rc
  for try in 1 2 3; do
    log "probe λ=${lam} rps"
    rc=0; loadgen "$lam" > "$raw" || rc=$?
    (( rc == 0 )) && break
    (( rc == 255 && try < 3 )) || die "load generator failed at λ=${lam} (exit ${rc})"
    # 60 s: a remote load generator orphaned by the drop gets SIGHUP; the wait keeps a
    # straggler from overlapping the retry.
    log "ssh to ${LOAD_NODE} dropped (exit 255); retrying λ=${lam} in 60 s"
    mv "$raw" "${raw%.jsonl}.ssh-drop-${try}.jsonl"
    sleep 60
  done
  summary=$($STATS probe "$WL_FILE" "$raw" "$lam")
  echo "$summary" >> "$SWEEP"
  $STATS fmt "$WL_FILE" "$summary" >&2
}

if [[ -n "$LAMBDA" ]]; then
  probe "$LAMBDA"
  tail -1 "$SWEEP"
  exit 0
fi

while :; do
  nxt=$($STATS next "$WL_FILE" "$SWEEP")
  [[ "$nxt" == done* ]] && break
  probe "$nxt"
done
MU="${nxt#done }"

# ── C5 row ────────────────────────────────────────────────────────────────────
# C5_CSV: T07 sends its compatibility-matrix sweeps (accel runtime) to a separate file so
# they never mix with the main-runtime rows here.
C5="${C5_CSV:-${EXP_DIR}/profiles/${GPU_CLASS}/serving-capacity.csv}"
mkdir -p "$(dirname "$C5")"
python3 - "$C5" "$SWEEP" "$WL_JSON" "$MU" "$MODEL" "$GPU_CLASS" "$PRECISION" "$LOAD_NODE" "$RUN_DIR" "$RUNTIME" "$ARRIVAL_SEED_EFF" <<'PYEOF'
import csv, json, os, sys
c5, sweep, wl, mu, model, cls, prec, node, run_dir, runtime, arrival_seed = sys.argv[1:]
wl, mu = json.loads(wl), float(mu)
hist = [json.loads(l) for l in open(sweep) if l.strip()]
at_mu = next((h for h in hist if h["lambda_rps"] == mu and h["slo_pass"]), {})
header = ["model", "gpu_class", "precision", "workload_id", "node", "slo_ttft_p95_ms",
          "slo_itl_p95_ms", "mu_at_slo_rps", "ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms",
          "itl_p95_ms", "fail_rate", "n_requests", "goodput_rps", "first_miss_rps",
          "n_probes", "run_dir",
          # C5 v2 (P0.4 revision, 2026-10-19): appended, older rows leave them empty
          "runtime", "arrival_seed", "ttft_p99_ms", "itl_p99_ms", "e2e_p50_ms", "e2e_p95_ms",
          "e2e_p99_ms", "rejection_rate", "error_rate"]
misses = [h["lambda_rps"] for h in hist if not h["slo_pass"] and h["lambda_rps"] > mu]
row = {"model": model, "gpu_class": cls, "precision": prec, "workload_id": wl["workload_id"],
       "node": node, "slo_ttft_p95_ms": wl["slo"]["ttft_p95_ms"],
       "slo_itl_p95_ms": wl["slo"]["itl_p95_ms"], "mu_at_slo_rps": mu,
       **{k: at_mu.get(k, "") for k in ("ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms",
                                         "itl_p95_ms", "fail_rate", "n_requests", "goodput_rps")},
       "first_miss_rps": min(misses) if misses else "", "n_probes": len(hist),
       "run_dir": os.path.relpath(run_dir, os.path.join(os.path.dirname(c5), "..", "..")),
       "runtime": runtime, "arrival_seed": arrival_seed,
       **{k: at_mu.get(k, "") for k in ("ttft_p99_ms", "itl_p99_ms", "e2e_p50_ms", "e2e_p95_ms",
                                         "e2e_p99_ms", "rejection_rate", "error_rate")}}
old = []
if os.path.exists(c5):
    with open(c5, newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames != header:          # v1 file: rewrite once with the v2 header
            old = list(r)
if old or not os.path.exists(c5):
    with open(c5, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, restval="")
        w.writeheader()
        w.writerows(old)
with open(c5, "a", newline="") as f:
    csv.DictWriter(f, fieldnames=header, restval="").writerow(row)
print(json.dumps(row))
PYEOF

echo ""
echo "μ at SLO = ${MU} rps  (${MODEL} ${PRECISION} on ${GPU_CLASS}/${LOAD_NODE}) → ${C5}"
