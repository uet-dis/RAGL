#!/usr/bin/env bash
# upload_checkpoint.sh <local_dir> <bucket> <prefix>
# Uploads a checkpoint directory to MinIO.
# Requires: python3 + minio package (pip install minio)
# Env vars: MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY
set -euo pipefail

LOCAL_DIR="$1"
BUCKET="$2"
PREFIX="$3"

: "${MINIO_ENDPOINT:?MINIO_ENDPOINT must be set}"
: "${MINIO_ACCESS_KEY:?MINIO_ACCESS_KEY must be set}"
: "${MINIO_SECRET_KEY:?MINIO_SECRET_KEY must be set}"

if [[ ! -d "$LOCAL_DIR" ]]; then
  echo "ERROR: checkpoint dir not found: $LOCAL_DIR" >&2
  exit 1
fi

python3 - "$LOCAL_DIR" "$BUCKET" "$PREFIX" <<'PYEOF'
import sys, os
from pathlib import Path
from minio import Minio

local_dir = Path(sys.argv[1])
bucket    = sys.argv[2]
prefix    = sys.argv[3].rstrip("/")

endpoint = os.environ["MINIO_ENDPOINT"].removeprefix("http://").removeprefix("https://")
secure   = os.environ["MINIO_ENDPOINT"].startswith("https://")

client = Minio(endpoint,
               access_key=os.environ["MINIO_ACCESS_KEY"],
               secret_key=os.environ["MINIO_SECRET_KEY"],
               secure=secure)

if not client.bucket_exists(bucket):
    sys.exit(f"ERROR: bucket {bucket!r} does not exist")

uploaded = 0
for path in sorted(local_dir.rglob("*")):
    if not path.is_file():
        continue
    object_name = f"{prefix}/{path.relative_to(local_dir)}"
    client.fput_object(bucket, object_name, str(path))
    print(f"  uploaded {path.relative_to(local_dir)} -> {bucket}/{object_name}")
    uploaded += 1

print(f"upload complete: {uploaded} files -> {bucket}/{prefix}/")
PYEOF
