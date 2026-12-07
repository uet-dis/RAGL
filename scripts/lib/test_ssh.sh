#!/usr/bin/env bash
# Offline test for lib/ssh.sh: checks the argv it builds (direct vs. jump), no network.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REAL_INVENTORY="${SCRIPT_DIR}/../../gpu-inventory.yaml"
FIXTURE=$(mktemp --suffix=.yaml)
trap 'rm -f "$FIXTURE"' EXIT
cat > "$FIXTURE" <<'EOF'
nodes:
  - hostname: direct-node
    gpu_class: H
    gpu_id: "0"
    ssh: {host: 10.0.0.1, port: 2201, user: alice}
  - hostname: jump-node
    gpu_class: M
    gpu_id: "0"
    ssh: {host: 172.16.0.9, user: bob, jump: "carol@203.0.113.5:10024"}
  - hostname: no-ssh-node
    gpu_class: M
    gpu_id: "0"
EOF

INVENTORY="$FIXTURE" SSH_KEY="/keys/my key" SSH_CONNECT_TIMEOUT=7
source "${SCRIPT_DIR}/ssh.sh"

pass=0; fail=0
run_test() {
  local name="$1" actual="$2" expected="$3"
  if [[ "$actual" == "$expected" ]]; then
    echo "PASS: $name"; pass=$((pass + 1))
  else
    echo "FAIL: $name"; echo "  expected: [$expected]"; echo "  actual:   [$actual]"
    fail=$((fail + 1))
  fi
}
argv_str() { printf '[%s]' "${NODE_SSH_ARGV[@]}"; }

node_ssh_argv direct-node
run_test "direct: ssh argv" "$(argv_str)" \
  "[ssh][-n][-i][/keys/my key][-o][ConnectTimeout=7][-o][StrictHostKeyChecking=no][-o][Port=2201][-o][User=alice][10.0.0.1]"

node_ssh_argv jump-node
run_test "jump: ssh argv (port defaults to 22, ProxyCommand via jump)" "$(argv_str)" \
  "[ssh][-n][-i][/keys/my key][-o][ConnectTimeout=7][-o][StrictHostKeyChecking=no][-o][Port=22][-o][User=bob][-o][ProxyCommand=ssh -W %h:%p -q -i /keys/my\\ key -p 10024 -o ConnectTimeout=7 -o StrictHostKeyChecking=no carol@203.0.113.5][172.16.0.9]"

NODE_SSH_OPTS=(-o ControlMaster=auto)
node_ssh_argv direct-node
run_test "NODE_SSH_OPTS appended before host" "${NODE_SSH_ARGV[*]: -3}" "-o ControlMaster=auto 10.0.0.1"
NODE_SSH_OPTS=()

node_scp_argv jump-node ./train :/tmp/train
run_test "scp: remote ':' side gets host, local side untouched" "${NODE_SSH_ARGV[*]: -2}" "./train 172.16.0.9:/tmp/train"
run_test "scp: starts with scp -r -q" "${NODE_SSH_ARGV[*]:0:3}" "scp -r -q"
node_scp_argv direct-node :/ckpt/x ./out
run_test "scp: remote source" "${NODE_SSH_ARGV[*]: -2}" "10.0.0.1:/ckpt/x ./out"

run_test "node_has_ssh jump-node" "$(node_has_ssh jump-node && echo y || echo n)" "y"
run_test "node_has_ssh no-ssh-node" "$(node_has_ssh no-ssh-node && echo y || echo n)" "n"
run_test "node_ssh on node without ssh fails" \
  "$(node_ssh no-ssh-node true 2>&1 >/dev/null; echo "rc=$?")" \
  "ssh.sh: no ssh block for 'no-ssh-node' in $FIXTURE
rc=1"

# stdin variant: same argv minus -n. Stub ssh to print its args.
ssh() { printf '%s ' "$@"; }
run_test "node_ssh_stdin drops -n" "$(node_ssh_stdin direct-node python3 -)" \
  "-i /keys/my key -o ConnectTimeout=7 -o StrictHostKeyChecking=no -o Port=2201 -o User=alice 10.0.0.1 python3 - "
unset -f ssh

# The real inventory: every node must carry an ssh block (C1).
missing=$(python3 - "$REAL_INVENTORY" <<'PYEOF'
import yaml, sys
d = yaml.safe_load(open(sys.argv[1]))
print(' '.join(n['hostname'] for n in d['nodes'] if not n.get('ssh')))
PYEOF
)
run_test "real inventory: every node has ssh" "$missing" ""

echo ""; echo "Results: ${pass} passed, ${fail} failed"
[[ "$fail" -eq 0 ]]
