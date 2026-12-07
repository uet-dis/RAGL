#!/usr/bin/env bash
# lib/ssh.sh — reach RAGL nodes using nodes[].ssh from gpu-inventory.yaml (CONTRACTS.md C1)
# Source this file; do not execute directly. Sources lib/inventory.sh for $INVENTORY.
#
#   node_ssh <hostname> <cmd...>        ssh -n (stdin closed)
#   node_ssh_stdin <hostname> <cmd...>  same, stdin forwarded (heredoc-fed remote python)
#   node_scp <hostname> <src> <dst>     scp -r; prefix the remote side with ':'
#                                       (node_scp gpu-3 ./train :/tmp/train)
#   node_has_ssh <hostname>             true if the inventory has an ssh block for it
#
# Knobs: SSH_KEY (default ~/.ssh/id_ed25519, also used for the jump host),
#        SSH_CONNECT_TIMEOUT (default 10), NODE_SSH_OPTS (array, extra -o options).

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/inventory.sh"

SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH_CONNECT_TIMEOUT="${SSH_CONNECT_TIMEOUT:-10}"
[[ -v NODE_SSH_OPTS[@] ]] || NODE_SSH_OPTS=()

# Loaded once at source time: a python startup per call would land inside phase2's
# min-RTT clock-offset samples and its 1s polls.
declare -A _NODE_SSH_HOST=() _NODE_SSH_PORT=() _NODE_SSH_USER=() _NODE_SSH_JUMP=()
while IFS='|' read -r _hn _host _port _user _jump; do
  _NODE_SSH_HOST[$_hn]=$_host; _NODE_SSH_PORT[$_hn]=$_port
  _NODE_SSH_USER[$_hn]=$_user; _NODE_SSH_JUMP[$_hn]=$_jump
done < <(python3 - "$INVENTORY" <<'PYEOF'
import yaml, sys
with open(sys.argv[1]) as f:
    d = yaml.safe_load(f)
for n in d['nodes'] + (d.get('load_nodes') or []):
    s = n.get('ssh')
    if s:
        print(f"{n['hostname']}|{s['host']}|{s.get('port', 22)}|{s['user']}|{s.get('jump', '')}")
PYEOF
)
unset _hn _host _port _user _jump

node_has_ssh() { [[ -n "${_NODE_SSH_HOST[$1]:-}" ]]; }

_node_ssh_opts() {
  # _node_ssh_opts <hostname> — fills NODE_SSH_ARGV with the options shared by ssh and scp.
  # Port/user go in as -o so the same list works for both (ssh -p vs scp -P).
  local hn="$1"
  node_has_ssh "$hn" || { echo "ssh.sh: no ssh block for '$hn' in $INVENTORY" >&2; return 1; }
  NODE_SSH_ARGV=(-i "$SSH_KEY" -o "ConnectTimeout=${SSH_CONNECT_TIMEOUT}"
    -o StrictHostKeyChecking=no
    # Keepalive: a dead link (operator Wi-Fi/ISP drop, 2026-10-19) otherwise hangs ssh forever;
    # with it ssh exits 255 after ~60 s and callers can retry (phase3-slo.sh probe).
    -o ServerAliveInterval=15 -o ServerAliveCountMax=4
    -o "Port=${_NODE_SSH_PORT[$hn]}" -o "User=${_NODE_SSH_USER[$hn]}")
  local jump="${_NODE_SSH_JUMP[$hn]}"
  if [[ -n "$jump" ]]; then
    # jump = user@host[:port]
    local juser="${jump%%@*}" jhostport="${jump#*@}" jhost jport=22
    jhost="${jhostport%%:*}"
    [[ "$jhostport" == *:* ]] && jport="${jhostport##*:}"
    NODE_SSH_ARGV+=(-o "ProxyCommand=ssh -W %h:%p -q -i $(printf '%q' "$SSH_KEY") -p ${jport} -o ConnectTimeout=${SSH_CONNECT_TIMEOUT} -o StrictHostKeyChecking=no ${juser}@${jhost}")
  fi
  NODE_SSH_ARGV+=("${NODE_SSH_OPTS[@]}")
}

node_ssh_argv() {
  # node_ssh_argv <hostname> — NODE_SSH_ARGV = full ssh argv minus the remote command
  _node_ssh_opts "$1" || return 1
  NODE_SSH_ARGV=(ssh -n "${NODE_SSH_ARGV[@]}" "${_NODE_SSH_HOST[$1]}")
}

node_ssh() {
  local hn="$1"; shift
  node_ssh_argv "$hn" || return 1
  "${NODE_SSH_ARGV[@]}" "$@"
}

node_ssh_stdin() {
  local hn="$1"; shift
  node_ssh_argv "$hn" || return 1
  local argv=("${NODE_SSH_ARGV[@]}")
  unset 'argv[1]'   # drop -n
  "${argv[@]}" "$@"
}

node_scp_argv() {
  # node_scp_argv <hostname> <src> <dst> — NODE_SSH_ARGV = full scp argv
  local hn="$1" src="$2" dst="$3"
  _node_ssh_opts "$hn" || return 1
  [[ "$src" == :* ]] && src="${_NODE_SSH_HOST[$hn]}${src}"
  [[ "$dst" == :* ]] && dst="${_NODE_SSH_HOST[$hn]}${dst}"
  NODE_SSH_ARGV=(scp -r -q "${NODE_SSH_ARGV[@]}" "$src" "$dst")
}

node_scp() {
  node_scp_argv "$@" || return 1
  "${NODE_SSH_ARGV[@]}"
}
