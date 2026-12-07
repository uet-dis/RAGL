#!/usr/bin/env bash
# upload-serving-model.sh — stage serving model weights into the in-cluster S3 store
#
# Downloads a pinned HF Hub snapshot (PyTorch safetensors + config + tokenizer only) and uploads
# it flat under s3://<model bucket>/<name>/, the layout the ISVC template's storageUri expects.
#
# The transfer runs on a GPU node inside the ragl-train image (which already ships
# huggingface_hub + minio), with host networking so the S3 Service's ClusterIP is reachable.
# This keeps the operator machine out of the data path: its network may sit behind a TLS
# inspection proxy whose certificate Python 3.13's strict X.509 checks reject.
#
# Usage: upload-serving-model.sh [HF_REPO] [REVISION] [NAME] [NODE]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/inventory.sh"

SSH_CONNECT_TIMEOUT="${SSH_CONNECT_TIMEOUT:-5}"
source "${SCRIPT_DIR}/lib/ssh.sh"

HF_REPO="${1:-distilbert/distilgpt2}"
REVISION="${2:-2290a62682d06624634c1f46a6ad5be0f47f38aa}"   # same pin as the poc's model-a
NAME="${3:-distilgpt2}"
NODE="${4:-serving-worker-gpu-2}"
BUCKET=$(inv_model_store_bucket)

S3_EP="$(kubectl --context=serving-cluster -n minio get svc minio \
  -o jsonpath='{.spec.clusterIP}'):9000"

echo "staging ${HF_REPO}@${REVISION} -> s3://${BUCKET}/${NAME}/ via ${NODE} (${S3_EP})"

node_ssh_stdin "$NODE" \
  docker run -i --rm --network host \
    -e MINIO_ACCESS_KEY="${MINIO_ACCESS_KEY:-minioadmin}" \
    -e MINIO_SECRET_KEY="${MINIO_SECRET_KEY:-minioadmin}" \
    --entrypoint python ragl-train:latest - \
    "$HF_REPO" "$REVISION" "$NAME" "$BUCKET" "$S3_EP" <<'EOF'
import os, sys, tempfile
from pathlib import Path
from huggingface_hub import snapshot_download
from minio import Minio

repo, rev, name, bucket, ep = sys.argv[1:6]
client = Minio(ep, access_key=os.environ["MINIO_ACCESS_KEY"],
               secret_key=os.environ["MINIO_SECRET_KEY"], secure=False)

with tempfile.TemporaryDirectory() as tmp:
    path = snapshot_download(
        repo, revision=rev, local_dir=tmp,
        allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.txt"],
        ignore_patterns=["coreml/*", "onnx/*"],
    )
    files = [p for p in Path(path).rglob("*") if p.is_file() and ".cache" not in p.parts]
    if not any(p.suffix == ".safetensors" for p in files):
        sys.exit(f"no safetensors weights in {repo}@{rev}")
    total = 0
    for p in sorted(files):
        obj = f"{name}/{p.relative_to(path)}"
        client.fput_object(bucket, obj, str(p))
        total += p.stat().st_size
        print(f"uploaded s3://{bucket}/{obj} ({p.stat().st_size} B)", flush=True)
    print(f"done: {len(files)} files, {total / 1e6:.1f} MB, {repo}@{rev}")
EOF
