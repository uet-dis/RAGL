#!/usr/bin/env bash
# lib/kc.sh — kubectl for the RAGL cluster with a per-request timeout and retry (bug #34).
#
# The operator reaches the API server through a public hostname. Rarely a request hangs on that
# path (94 s in T09 run ragl-20261020-02; P0.2 saw 3 such stalls in 70 handoffs) while the API
# server itself is healthy, and kubectl without --request-timeout waits forever. kc gives each
# attempt KC_TIMEOUT (default 15s) and retries up to KC_TRIES (default 3) times, but only on
# transport errors (timeout, reset, EOF, TLS, refused). Other failures (NotFound, Conflict, ...)
# return at once with kubectl's exit code and stderr, so callers that poll for absence or rely
# on a resourceVersion conflict behave as before. stdin (`-f -`) is buffered so a retry can
# resend it. A write whose response timed out may have been applied; callers must be
# idempotent (apply, cordon, label) or re-read state (claim_gpu re-reads the epoch).
KC_CONTEXT="${KC_CONTEXT:-serving-cluster}"
KC_TIMEOUT="${KC_TIMEOUT:-15s}"
KC_TRIES="${KC_TRIES:-3}"
KC_RETRY_RE='Timeout|timeout|deadline exceeded|connection reset|connection refused|EOF|TLS handshake|i/o timeout|unexpected EOF|no route to host|Unable to connect'

kc() {
  local input="" use_stdin=false a prev="" i rc errf out
  for a in "$@"; do
    [[ "$prev" == "-f" && "$a" == "-" ]] && use_stdin=true
    prev="$a"
  done
  $use_stdin && input=$(cat)
  errf=$(mktemp)
  for (( i = 1; i <= KC_TRIES; i++ )); do
    rc=0
    if $use_stdin; then
      out=$(kubectl --context="$KC_CONTEXT" --request-timeout="$KC_TIMEOUT" "$@" <<<"$input" 2>"$errf") || rc=$?
    else
      out=$(kubectl --context="$KC_CONTEXT" --request-timeout="$KC_TIMEOUT" "$@" 2>"$errf") || rc=$?
    fi
    if (( rc == 0 )) || ! grep -qE "$KC_RETRY_RE" "$errf" || (( i == KC_TRIES )); then
      [[ -n "$out" ]] && printf '%s\n' "$out"
      cat "$errf" >&2; rm -f "$errf"
      return "$rc"
    fi
    echo "kc: attempt ${i}/${KC_TRIES} failed ($(head -c 200 "$errf" | tr '\n' ' ')), retrying" >&2
  done
}

# kcp: kc for poll loops that re-check every second anyway. A request stalled on the operator's
# path held such a loop for one or two full KC_TIMEOUTs (15–36 s in P0.6 runs from devbox) and
# delayed every stage after it (bug #40). A poll gives up after KC_POLL_TIMEOUT (default 3s),
# without retry: the loop's next iteration is the retry.
KC_POLL_TIMEOUT="${KC_POLL_TIMEOUT:-3s}"
kcp() { KC_TIMEOUT="$KC_POLL_TIMEOUT" KC_TRIES=1 kc "$@"; }
