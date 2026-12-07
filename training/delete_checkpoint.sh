#!/usr/bin/env bash
# delete_checkpoint.sh <bucket> <prefix>
# Deletes every object under bucket/prefix/ from the S3 store. Used by phase2-handoff.sh's
# EXIT trap (bug #27, STATUS.md): checkpoints were never removed, filling SeaweedFS after a
# few dozen runs. Missing prefix is not an error (nothing to clean up).
# Env vars: MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY
set -euo pipefail

BUCKET="$1"
PREFIX="$2"

: "${MINIO_ENDPOINT:?MINIO_ENDPOINT must be set}"
: "${MINIO_ACCESS_KEY:?MINIO_ACCESS_KEY must be set}"
: "${MINIO_SECRET_KEY:?MINIO_SECRET_KEY must be set}"

python3 - "$BUCKET" "$PREFIX" <<'PYEOF'
import sys, os
from minio import Minio
from minio.deleteobjects import DeleteObject

bucket, prefix = sys.argv[1], sys.argv[2].rstrip("/")

endpoint = os.environ["MINIO_ENDPOINT"].removeprefix("http://").removeprefix("https://")
secure   = os.environ["MINIO_ENDPOINT"].startswith("https://")

client = Minio(endpoint,
               access_key=os.environ["MINIO_ACCESS_KEY"],
               secret_key=os.environ["MINIO_SECRET_KEY"],
               secure=secure)

objects = [DeleteObject(o.object_name)
           for o in client.list_objects(bucket, prefix=prefix + "/", recursive=True)]
if not objects:
    print(f"delete: nothing under {bucket}/{prefix}/")
    sys.exit(0)

errors = list(client.remove_objects(bucket, objects))
for e in errors:
    print(f"  delete error: {e}", file=sys.stderr)
print(f"delete complete: {len(objects)} object(s) removed <- {bucket}/{prefix}/"
      + (f" ({len(errors)} error(s))" if errors else ""))
if errors:
    sys.exit(1)
PYEOF
