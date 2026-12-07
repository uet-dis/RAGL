#!/usr/bin/env bash
# download_checkpoint.sh <bucket> <prefix> <local_dir>
# Downloads a checkpoint written by upload_checkpoint.sh back from the S3 store — used to
# prove the persisted copy (not the local one) is recoverable (todo.md #3).
# Env vars: MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY
set -euo pipefail

BUCKET="$1"
PREFIX="$2"
LOCAL_DIR="$3"

: "${MINIO_ENDPOINT:?MINIO_ENDPOINT must be set}"
: "${MINIO_ACCESS_KEY:?MINIO_ACCESS_KEY must be set}"
: "${MINIO_SECRET_KEY:?MINIO_SECRET_KEY must be set}"

python3 - "$BUCKET" "$PREFIX" "$LOCAL_DIR" <<'PYEOF'
import sys, os
from pathlib import Path
from minio import Minio

bucket, prefix, local_dir = sys.argv[1], sys.argv[2].rstrip("/"), Path(sys.argv[3])

endpoint = os.environ["MINIO_ENDPOINT"].removeprefix("http://").removeprefix("https://")
secure   = os.environ["MINIO_ENDPOINT"].startswith("https://")

client = Minio(endpoint,
               access_key=os.environ["MINIO_ACCESS_KEY"],
               secret_key=os.environ["MINIO_SECRET_KEY"],
               secure=secure)

downloaded = 0
for obj in client.list_objects(bucket, prefix=prefix + "/", recursive=True):
    dest = local_dir / obj.object_name[len(prefix) + 1:]
    client.fget_object(bucket, obj.object_name, str(dest))
    downloaded += 1

if downloaded == 0:
    sys.exit(f"ERROR: no objects under {bucket}/{prefix}/")
print(f"download complete: {downloaded} files <- {bucket}/{prefix}/")
PYEOF
