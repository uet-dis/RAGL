#!/usr/bin/env bash
# Offline test for lib/kc.sh with a fake kubectl on PATH (no cluster).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
# Fake kubectl: behaviour from $T/script (one line per call: "ok OUT", "hang", "notfound")
cat > "$T/kubectl" <<FAKE
#!/usr/bin/env bash
n=\$(cat "$T/n" 2>/dev/null || echo 0); n=\$((n+1)); echo \$n > "$T/n"
echo "\$*" >> "$T/argv"; [[ "\$*" == *"-f -"* ]] && cat > "$T/stdin.\$n"
line=\$(sed -n "\${n}p" "$T/script")
case "\$line" in
  ok*) echo "\${line#ok }" ;;
  hang) echo "Unable to connect to the server: net/http: request canceled (Client.Timeout exceeded)" >&2; exit 1 ;;
  notfound) echo 'Error from server (NotFound): nodes "x" not found' >&2; exit 1 ;;
esac
FAKE
chmod +x "$T/kubectl"; export PATH="$T:$PATH"
source "${SCRIPT_DIR}/kc.sh"

pass=0; fail=0
check() { if [[ "$2" == "$3" ]]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL $1: got [$2] want [$3]"; fi; }
reset() { rm -f "$T/n" "$T/argv" "$T"/stdin.*; printf '%s\n' "$@" > "$T/script"; }

reset hang "ok 123"
out=$(kc get node x 2>/dev/null); check "retry after timeout" "$out" "123"
check "two calls" "$(cat "$T/n")" "2"
check "timeout flag" "$(head -1 "$T/argv")" "--context=serving-cluster --request-timeout=15s get node x"

reset notfound "ok never"
rc=0; out=$(kc get node x 2>/dev/null) || rc=$?
check "no retry on NotFound" "$(cat "$T/n")" "1"; check "NotFound rc" "$rc" "1"

reset hang hang hang
rc=0; kc get node x >/dev/null 2>&1 || rc=$?
check "gives up after 3" "$(cat "$T/n")" "3"; check "final rc" "$rc" "1"

reset hang "ok applied"
out=$(printf 'kind: X\n' | kc apply -f - 2>/dev/null)
check "stdin resent on retry" "$(cat "$T/stdin.2")" "kind: X"; check "apply out" "$out" "applied"

reset hang "ok late"
rc=0; kcp get isvc y >/dev/null 2>&1 || rc=$?
check "kcp: one try, no retry" "$(cat "$T/n")" "1"; check "kcp rc" "$rc" "1"
check "kcp: poll timeout" "$(head -1 "$T/argv")" "--context=serving-cluster --request-timeout=3s get isvc y"
reset hang "ok 1"
out=$(kc get node x 2>/dev/null)
check "kc unchanged after kcp" "$(head -1 "$T/argv")" "--context=serving-cluster --request-timeout=15s get node x"

echo "test_kc: ${pass} passed, ${fail} failed"; (( fail == 0 ))
