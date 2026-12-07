#!/usr/bin/env bash
# lib/minio.sh — operator-side access to the in-cluster S3 store
# Source this file; do not execute directly.
#
# The inventory endpoint (minio.minio.svc.cluster.local:9000) only resolves inside the
# cluster. From the operator machine we reach it through a kubectl port-forward instead.

MINIO_LOCAL_PORT="${MINIO_LOCAL_PORT:-19000}"
MINIO_PF_PID=""

# Start a background port-forward and export MINIO_LOCAL_EP (host:port, no scheme).
# Registers an EXIT trap that stops the port-forward.
minio_port_forward_start() {
  kubectl --context=serving-cluster -n minio port-forward svc/minio \
    "${MINIO_LOCAL_PORT}:9000" >/dev/null 2>&1 &
  MINIO_PF_PID=$!
  trap minio_port_forward_stop EXIT
  export MINIO_LOCAL_EP="127.0.0.1:${MINIO_LOCAL_PORT}"

  local i
  for i in $(seq 1 20); do
    curl -sf --max-time 1 "http://${MINIO_LOCAL_EP}/healthz" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  echo "minio port-forward did not become ready on ${MINIO_LOCAL_EP}" >&2
  return 1
}

minio_port_forward_stop() {
  [[ -n "$MINIO_PF_PID" ]] && kill "$MINIO_PF_PID" 2>/dev/null || true
  MINIO_PF_PID=""
}
