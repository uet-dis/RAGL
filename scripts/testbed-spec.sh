#!/usr/bin/env bash
# testbed-spec.sh — read-only testbed specification snapshot (todo.md P0.1).
#
# Writes one raw dump per GPU node plus a cluster-level dump. Nothing on the nodes or the
# cluster is changed. Unlike phase1 pass 1, it profiles every node (not one per class) and
# records the facts that make H vs. M differ beyond the GPU (CPU flags, disks, PCIe).
#
# Usage: ./testbed-spec.sh [OUTDIR]   (default: results/P0.1-revision/testbed-spec/<UTC stamp>)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$SCRIPT_DIR")"
OUT="${1:-${EXP_DIR}/results/P0.1-revision/testbed-spec/$(date -u +%Y%m%dT%H%M%SZ)}"
CTX=serving-cluster
mkdir -p "$OUT"
source "${SCRIPT_DIR}/lib/ssh.sh"

NODES=$(python3 -c "import yaml,os; print(' '.join(n['hostname'] for n in yaml.safe_load(open(os.environ['INVENTORY']))['nodes']))")

for n in $NODES; do
  echo "[spec] $n"
  node_ssh_stdin "$n" 'bash -s' > "$OUT/$n.txt" <<'EOF'
sec() { echo; echo "### $1"; }
sec os;        . /etc/os-release; echo "$PRETTY_NAME"; uname -r
sec virt;      systemd-detect-virt 2>/dev/null || true
sec cpu;       lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket|CPU max MHz|Hypervisor)'
sec cpu_flags; for f in avx avx2 fma avx512f sse4_2; do grep -qw $f /proc/cpuinfo && echo "$f yes" || echo "$f no"; done
sec ram;       free -m | awk '/Mem:/{print "total_mib", $2}'
sec disks;     lsblk -d -o NAME,MODEL,SIZE,ROTA,TYPE | grep -v loop
sec home_fs;   df -h "$HOME" | tail -1; findmnt -n -o SOURCE,FSTYPE --target "$HOME"
sec docker_root; docker info --format '{{.DockerRootDir}} {{.Driver}}' 2>/dev/null
sec nic;       for i in /sys/class/net/*; do b=$(basename $i); [ "$b" = lo ] && continue; [ -e $i/device ] || continue; echo "$b speed=$(cat $i/speed 2>/dev/null) driver=$(basename $(readlink $i/device/driver) 2>/dev/null)"; done
sec gpu;       nvidia-smi --query-gpu=name,memory.total,vbios_version,pcie.link.gen.max,pcie.link.width.max,clocks.max.sm,clocks.max.mem,power.default_limit,power.max_limit,compute_cap --format=csv
sec driver;    nvidia-smi --query-gpu=driver_version --format=csv,noheader; nvidia-smi | grep -o 'CUDA Version: [0-9.]*'
sec docker;    docker version --format '{{.Server.Version}}' 2>/dev/null
sec ctk;       nvidia-ctk --version 2>/dev/null | head -1
sec train_image; docker image inspect ragl-train:latest --format '{{.Id}} {{.Created}}' 2>/dev/null
EOF
done

echo "[spec] cluster"
{
  echo "### nodes"; kubectl --context=$CTX get nodes -o wide
  echo; echo "### images (kserve, hami, seaweedfs)"
  kubectl --context=$CTX get pods -A -o jsonpath='{range .items[*]}{.metadata.namespace}{"\t"}{range .spec.containers[*]}{.image}{" "}{end}{"\n"}{end}' \
    | grep -E 'kserve|hami|seaweed|minio' | sort -u
  echo; echo "### clusterservingruntimes"
  kubectl --context=$CTX get clusterservingruntimes -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[0].image}{"\n"}{end}'
  echo; echo "### hami device plugin config"
  kubectl --context=$CTX get cm -A | grep -i hami || true
} > "$OUT/cluster.txt"
echo "$OUT"
