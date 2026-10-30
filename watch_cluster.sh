#!/usr/bin/env bash
# ==============================================================================
# watch_cluster.sh
# ==============================================================================
# Real-Time Live Monitor for the SL-HLB Multi-Node HPC Benchmark Run.
#
# Run this ON THE MASTER NODE in a second terminal window or tmux pane while
# ./run_cluster_suite.sh is executing. Read-only: it never touches the run.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

clear
while true; do
    echo "================================================================================"
    echo "   SL-HLB MULTI-NODE CLUSTER LIVE MONITOR  |  $(date)"
    echo "================================================================================"

    # 1. Node reachability + load. Load average close to the node's slot count
    #    means it is fully busy; one node far below the others = imbalance or a
    #    rank that died.
    echo "--- [1] Node Reachability & Load (from $HOSTFILE) ---"
    for ip in "${NODES[@]}"; do
        if ping -c 1 -W 1 "$ip" >/dev/null 2>&1; then
            LOAD="$(ssh -o BatchMode=yes -o ConnectTimeout=1 "$CLUSTER_USER@$ip" \
                "cut -d' ' -f1-3 /proc/loadavg; pgrep -c slhlb_sim || true" 2>/dev/null | tr '\n' ' ')"
            set -- $LOAD
            printf "  Node %-15s ONLINE ✓   load %-5s %-5s %-5s  slhlb_sim ranks: %s\n" "$ip" "${1:-?}" "${2:-?}" "${3:-?}" "${4:-?}"
        else
            printf "  Node %-15s OFFLINE ✗\n" "$ip"
        fi
    done

    # 2. Currently Active Benchmark Process
    echo ""
    echo "--- [2] Active Benchmark Process on Head Node ---"
    ACTIVE_PROC=$(pgrep -a -f "run_workload1|compare_baselines|sweep_workload1|online_trainer" | cut -c1-160 | head -n 3)
    echo "${ACTIVE_PROC:-Idle (No benchmark driver currently running)}"

    # 3. Latest Telemetry Data
    echo ""
    echo "--- [3] Live Telemetry Highlights (results/telemetry.csv) ---"
    if [ -f "results/telemetry.csv" ]; then
        tail -n 6 "results/telemetry.csv" | column -s, -t 2>/dev/null || tail -n 6 "results/telemetry.csv"
    else
        echo "  Waiting for telemetry.csv to be written..."
    fi

    # 4. Online RL Training Convergence
    echo ""
    echo "--- [4] Online Training Dynamics (results/online_learning_history.csv) ---"
    if [ -f "results/online_learning_history.csv" ]; then
        tail -n 4 "results/online_learning_history.csv" | column -s, -t 2>/dev/null || tail -n 4 "results/online_learning_history.csv"
    else
        echo "  Waiting for background training history..."
    fi

    # 5. Generated Figures Count
    FIG_COUNT=$(ls results/figures/*.png results/figures/*.pdf 2>/dev/null | wc -l)
    echo ""
    echo "--- [5] Publication Figures Generated: $FIG_COUNT ---"

    echo ""
    echo "================================================================================"
    echo "  [Press Ctrl+C to stop monitoring. The benchmark will continue running.]"
    echo "================================================================================"
    sleep 3
    clear
done
