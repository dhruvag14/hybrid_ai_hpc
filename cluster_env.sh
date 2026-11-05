#!/usr/bin/env bash
# ==============================================================================
# cluster_env.sh — sourced by every cluster script (never run directly)
# ==============================================================================
# Single source of truth for cluster topology and MPI networking, so a change
# of IPs, subnet or user only ever touches cluster_hosts (or one env var).
#
# Provides: SLHLB_DIR HOSTFILE NODES[] NUM_NODES HEAD_IP TOTAL_SLOTS
#           CLUSTER_SUBNET MPI_IF CLUSTER_USER NET_IF MPI_ARGS[]
#
# Overrides (environment):
#   SLHLB_HOSTFILE  alternative hostfile        (default: ./cluster_hosts)
#   SLHLB_SUBNET    cluster subnet in CIDR form (default: <head-ip>/24)
#   SLHLB_MPI_IF    card(s) MPI may use         (default: card holding SLHLB_SUBNET)
#   SLHLB_USER      SSH user on all nodes       (default: current user)
#   SLHLB_NET_IF    NIC name for ping -I checks (default: eno1; MPI itself
#                   is pinned by subnet, so differing NIC names are fine)
# ==============================================================================

SLHLB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOSTFILE="${SLHLB_HOSTFILE:-$SLHLB_DIR/cluster_hosts}"

if [ ! -f "$HOSTFILE" ]; then
    echo "ERROR: Cluster hostfile $HOSTFILE not found!"
    exit 1
fi

# Hosts = first field of every non-comment line; slots summed from slots=N.
readarray -t NODES < <(awk '{sub(/#.*/, "")} NF {print $1}' "$HOSTFILE")
NUM_NODES=${#NODES[@]}
if [ "$NUM_NODES" -eq 0 ]; then
    echo "ERROR: No IP addresses found in $HOSTFILE!"
    exit 1
fi
HEAD_IP="${NODES[0]}"
TOTAL_SLOTS=$(awk '{sub(/#.*/, "")} match($0, /slots=[0-9]+/) {s += substr($0, RSTART + 6, RLENGTH - 6)} END {print s + 0}' "$HOSTFILE")
if [ "$TOTAL_SLOTS" -le 0 ]; then TOTAL_SLOTS=$NUM_NODES; fi

CLUSTER_SUBNET="${SLHLB_SUBNET:-${HEAD_IP%.*}.0/24}"
CLUSTER_USER="${SLHLB_USER:-$(whoami)}"
NET_IF="${SLHLB_NET_IF:-eno1}"

# Which network card MPI may use. Open MPI 4.1 only sees the FIRST IPv4
# address of each card, so when the cluster subnet is a second address on
# the card (our setup, see README "Fixed cluster addresses"), pinning by
# subnet makes ranks reject each other ("unexpected IP address", then hang).
# Pin by card name instead: the card that carries the cluster subnet on this
# node. Workers must use the same name (test_cluster_network.sh checks); a
# comma list such as "eno1,enp3s0" also works via SLHLB_MPI_IF.
MPI_IF="${SLHLB_MPI_IF:-}"
if [ -z "$MPI_IF" ]; then
    MPI_IF="$(ip -o -4 addr show to "$CLUSTER_SUBNET" 2>/dev/null | awk '{print $2}' | head -n 1)"
fi
if [ -z "$MPI_IF" ]; then MPI_IF="$CLUSTER_SUBNET"; fi

# Absolute rpath is baked into the binary too; this covers child tools.
export LD_LIBRARY_PATH="$SLHLB_DIR/onnxruntime-linux-x64-1.18.0/lib:${LD_LIBRARY_PATH:-}"

# pml ob1 + btl tcp: Ubuntu's Open MPI prefers UCX, which ignores
# btl_tcp_if_include and may route over the wrong NIC.
# plm_rsh_no_tree_spawn: only the head node needs SSH keys to the workers.
# --wdir: identical working directory on every node for relative paths.
MPI_ARGS=(
    --hostfile "$HOSTFILE"
    --bind-to core
    --mca pml ob1
    --mca btl tcp,vader,self
    --mca btl_tcp_if_include "$MPI_IF"
    --mca oob_tcp_if_include "$MPI_IF"
    --mca plm_rsh_no_tree_spawn 1
    --wdir "$SLHLB_DIR"
    -x LD_LIBRARY_PATH
)
# Contiguous placement (D-035): `mpirun "${MPI_ARGS[@]}" $(map_args N) -n N`
# puts ceil(N/nodes) consecutive ranks on each node, so Hilbert-adjacent ranks
# share a node (rank 0 on the master). Mirrors map_by() in scripts/mpi_launch.py.
map_args() {
    echo "--map-by ppr:$(( ($1 + NUM_NODES - 1) / NUM_NODES )):node"
}
for _v in SLHLB_SEED SLHLB_VERBOSE SLHLB_EVAL_GREEDY; do
    if [ -n "${!_v:-}" ]; then MPI_ARGS+=(-x "$_v"); fi
done
unset _v

# ssh with no password prompt and a short timeout (diagnostics only).
cluster_ssh() {
    local host="$1"; shift
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$CLUSTER_USER@$host" "$@"
}

# D-085: results folders are tied to the binary that wrote them. If
# scripts/slhlb_sim changed since a folder was written (different checksum,
# or a folder from before this check), the folder is moved aside to
# <folder>_pre_<timestamp> (nothing is deleted), so a re-run never reuses
# old FP64 references or appends to an old runs.csv. Parts of one campaign
# run on the same binary share the folder.
fresh_results_dir() {   # fresh_results_dir <folder>
    local d="$1" sum
    sum=$(md5sum "$SLHLB_DIR/scripts/slhlb_sim" 2>/dev/null | cut -d' ' -f1)
    if [ -d "$d" ] && [ "$(cat "$d/.binary_md5" 2>/dev/null)" != "$sum" ]; then
        local old="${d}_pre_$(date +%Y%m%d_%H%M%S)" k=1
        while [ -e "$old" ]; do old="${d}_pre_$(date +%Y%m%d_%H%M%S)_$k"; k=$((k + 1)); done
        mv "$d" "$old" && echo "[*] $d was written by another binary: moved to $old"
    fi
    mkdir -p "$d" && echo "$sum" > "$d/.binary_md5"
}
