#!/usr/bin/env bash
# ==============================================================================
# test_cluster_network.sh
# ==============================================================================
# Cluster health & connectivity diagnostic. Fails fast on the first problem.
# 1. Ping every node (wire RTT)
# 2. Passwordless SSH to every node
# 3. Same Open MPI version, same source fingerprint, binary present, results/
# 4. Open MPI multi-node process mapping (`hostname` on every node)
# 5. End-to-end simulator run across all nodes, incl. block migrations
#
# Run this ON THE MASTER NODE:
#   ./test_cluster_network.sh
# Optional env: SLHLB_USER, SLHLB_NET_IF, SLHLB_SUBNET (see cluster_env.sh)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Save a copy of everything printed (shareable when a check fails).
mkdir -p "$SCRIPT_DIR/results/logs"
LOG_FILE="$SCRIPT_DIR/results/logs/network_test_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "[*] Logging this run to $LOG_FILE"

source "$SCRIPT_DIR/cluster_env.sh"

echo "================================================================="
echo "   SL-HLB Framework: Multi-Node Cluster Health Diagnostic        "
echo "================================================================="
echo "[*] Head Node IP: $HEAD_IP"
echo "[*] Target Cluster Nodes ($NUM_NODES found): ${NODES[*]}"
echo "[*] Total slots: $TOTAL_SLOTS"
echo "[*] Cluster subnet: $CLUSTER_SUBNET   MPI network card: $MPI_IF   (ping interface: $NET_IF)"
echo "[*] SSH user: $CLUSTER_USER"
echo "================================================================="

# ------------------------------------------------------------------------------
# 1. Physical Ping & Latency Check
# ------------------------------------------------------------------------------
echo ""
echo "[Step 1/5] Testing Physical Network Link (D-Link router)..."
PING_OUT="$(mktemp)"
trap 'rm -f "$PING_OUT"' EXIT
for ip in "${NODES[@]}"; do
    echo -n "  -> Pinging $ip... "
    if ping -I "$NET_IF" -c 3 -W 2 "$ip" > "$PING_OUT" 2>&1 || ping -c 3 -W 2 "$ip" > "$PING_OUT" 2>&1; then
        RTT=$(grep 'rtt min/avg/max' "$PING_OUT" | awk -F '/' '{print $5}')
        echo "ONLINE (avg RTT: ${RTT:-<1} ms)"
    else
        echo "OFFLINE / UNREACHABLE!"
        exit 1
    fi
done

# ------------------------------------------------------------------------------
# 2. SSH Access Check
# ------------------------------------------------------------------------------
echo ""
echo "[Step 2/5] Testing Passwordless SSH across nodes..."
for ip in "${NODES[@]}"; do
    echo -n "  -> Checking SSH to $CLUSTER_USER@$ip... "
    if cluster_ssh "$ip" "echo OK" >/dev/null 2>&1; then
        echo "OK (passwordless verified)"
    else
        echo "FAILED! (run ./setup_cluster_ssh.sh first)"
        exit 1
    fi
done

# ------------------------------------------------------------------------------
# 3. Consistency of software across nodes
# ------------------------------------------------------------------------------
# Every node compiles its own binary, so a node that was not updated runs
# stale code silently. Compare a fingerprint of the sources each node built.
echo ""
echo "[Step 3/5] Verifying software consistency across nodes..."
LOCAL_MPI="$(mpirun --version 2>/dev/null | head -n 1)"
LOCAL_FP="$(cat src/*.c src/*.h src/*.cpp Makefile | sha256sum | cut -c1-16)"
echo "  Master: $LOCAL_MPI | source $LOCAL_FP"
for ip in "${NODES[@]}"; do
    echo -n "  -> $ip: "
    REMOTE="$(cluster_ssh "$ip" "cd '$SCRIPT_DIR' 2>/dev/null || exit 3; \
        [ -x scripts/slhlb_sim ] || exit 4; \
        mkdir -p results; \
        CARD=\$(ip -o -4 addr show to $CLUSTER_SUBNET | awk '{print \$2}' | head -n 1); \
        NADDR=\$( [ -n \"\$CARD\" ] && ip -o -4 addr show dev \"\$CARD\" | wc -l || echo 0); \
        echo \"\$(mpirun --version 2>/dev/null | head -n 1)|\$(cat src/*.c src/*.h src/*.cpp Makefile | sha256sum | cut -c1-16)|\$CARD|\$NADDR\"" 2>/dev/null)" || {
        rc=$?
        case $rc in
            3) echo "MISSING $SCRIPT_DIR — extract the package to the SAME path on every node." ;;
            4) echo "scripts/slhlb_sim missing — run ./cluster_node_setup.sh on $ip." ;;
            *) echo "ssh check failed (rc=$rc)." ;;
        esac
        exit 1
    }
    IFS='|' read -r R_MPI R_FP R_IF R_NADDR <<< "$REMOTE"
    if [ -z "$R_IF" ]; then
        echo "no address in $CLUSTER_SUBNET on $ip — add it (README: Fixed cluster addresses)."
        exit 1
    fi
    # Open MPI 4.1 only sees the FIRST IPv4 address of a card. If the cluster
    # card also carries the college DHCP address, nodes end up advertising
    # different address families and every rank-to-rank connection is
    # rejected ("unexpected IP address", then a hang). Require one address.
    if [ "${R_NADDR:-0}" -gt 1 ]; then
        echo "card '$R_IF' on $ip has $R_NADDR IPv4 addresses; MPI would hang."
        echo "     Put the cluster address on its own macvlan card (README: Fixed cluster addresses)."
        exit 1
    fi
    if [[ ",$MPI_IF," != *",$R_IF,"* ]]; then
        echo "NETWORK CARD MISMATCH: cluster address is on '$R_IF' here but MPI uses '$MPI_IF'."
        echo "     Run with SLHLB_MPI_IF=\"$MPI_IF,$R_IF\" exported, or rename the card."
        exit 1
    fi
    if [ "$R_MPI" != "$LOCAL_MPI" ]; then
        echo "Open MPI MISMATCH ($R_MPI). All nodes need the same version."
        exit 1
    fi
    if [ "$R_FP" != "$LOCAL_FP" ]; then
        echo "SOURCE MISMATCH ($R_FP vs $LOCAL_FP) — redeploy the package and rerun setup on $ip."
        exit 1
    fi
    echo "OK ($R_MPI | source $R_FP | card $R_IF)"
done

# ------------------------------------------------------------------------------
# 4. Multi-Node OpenMPI Process Mapping Test
# ------------------------------------------------------------------------------
echo ""
echo "[Step 4/5] Testing OpenMPI Multi-Node Process Mapping across physical hosts..."
echo "  Executing: mpirun ${MPI_ARGS[*]} $(map_args "$NUM_NODES") -n $NUM_NODES hostname"
echo "  ------------------------------------------------------------------"
mpirun "${MPI_ARGS[@]}" $(map_args "$NUM_NODES") -n "$NUM_NODES" \
    bash -c 'echo "  [Rank $OMPI_COMM_WORLD_RANK] physical host: $(hostname) ($(whoami))"'
echo "  ------------------------------------------------------------------"
echo "  [✓] OpenMPI is successfully spawning processes across all $NUM_NODES physical machines!"

# ------------------------------------------------------------------------------
# 5. End-to-End Simulation Smoke Test Across Nodes
# ------------------------------------------------------------------------------
# zoltan migrates blocks every run, so this exercises real cross-node block
# transfers (the migrate_block handshake) rather than only collectives.
echo ""
SMOKE_RANKS=$(( NUM_NODES * 2 ))
if [ "$SMOKE_RANKS" -gt "$TOTAL_SLOTS" ]; then SMOKE_RANKS=$TOTAL_SLOTS; fi
for bal in zoltan hybrid-ai; do
    echo "[Step 5/5] $SMOKE_RANKS-rank end-to-end SL-HLB test across $NUM_NODES nodes ($bal, 8 steps)..."
    OUT="$(timeout 300 mpirun "${MPI_ARGS[@]}" $(map_args "$SMOKE_RANKS") -n "$SMOKE_RANKS" "$SCRIPT_DIR/scripts/slhlb_sim" \
        --balancer "$bal" --workload heat --steps 8 --seed 1)" || {
        echo "  [✗] Simulator run failed or timed out (300 s). Output:"
        echo "$OUT" | tail -n 20
        exit 1
    }
    echo "$OUT" | grep -E "topology|METRIC_(WALL_TIME|NODES|MIGRATIONS|MIGRATIONS_WARMUP|TOTAL_BYTES|NET_LATENCY_US|NET_BANDWIDTH_MBPS):" | sed 's/^/  /'
done

echo ""
echo "================================================================="
echo "   [✓] ALL CLUSTER HEALTH CHECKS PASSED SUCCESSFULLY!            "
echo "       Your $NUM_NODES physical machines are ready for benchmarks."
echo "================================================================="
