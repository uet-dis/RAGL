"""s3bench.py — node <-> SeaweedFS throughput (todo.md P0.1 testbed spec).

Runs inside ragl-train on a GPU host with --network host. Download reads one existing model
object (the staging path, b_i); upload writes a temporary random object to the checkpoint
bucket (the checkpoint path, p_i) and deletes it. Prints one JSON line per rep.

Usage: python s3bench.py list | down <bucket> <object> <reps> | up <bucket> <mib> <reps>
"""
import io, json, os, sys, time, uuid
from minio import Minio

c = Minio(os.environ["S3_ENDPOINT"],
          access_key=os.environ.get("MINIO_ACCESS_KEY", "minioadmin"),
          secret_key=os.environ.get("MINIO_SECRET_KEY", "minioadmin"), secure=False)
cmd = sys.argv[1]
if cmd == "list":
    for b in c.list_buckets():
        for o in c.list_objects(b.name, recursive=True):
            print(o.size, b.name, o.object_name)
elif cmd == "down":
    bucket, obj, reps = sys.argv[2], sys.argv[3], int(sys.argv[4])
    for r in range(reps):
        wall0 = time.time()
        t0, n = time.monotonic(), 0
        resp = c.get_object(bucket, obj)
        for chunk in resp.stream(8 << 20):
            n += len(chunk)
        resp.close(); resp.release_conn()
        dt = time.monotonic() - t0
        print(json.dumps({"op": "down", "rep": r + 1, "bytes": n, "s": round(dt, 3),
                          "t_start": round(wall0, 3), "t_end": round(wall0 + dt, 3),
                          "MBps": round(n / dt / 1e6, 1)}), flush=True)
elif cmd == "up":
    bucket, mib, reps = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    data = os.urandom(mib << 20)
    for r in range(reps):
        name = f"s3bench-tmp/{uuid.uuid4().hex}"
        t0 = time.monotonic()
        c.put_object(bucket, name, io.BytesIO(data), len(data), part_size=64 << 20)
        dt = time.monotonic() - t0
        c.remove_object(bucket, name)
        print(json.dumps({"op": "up", "rep": r + 1, "bytes": len(data), "s": round(dt, 3),
                          "MBps": round(len(data) / dt / 1e6, 1)}), flush=True)
