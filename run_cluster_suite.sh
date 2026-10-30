#!/usr/bin/env bash
# ==============================================================================
# run_cluster_suite.sh
# ==============================================================================
# Master Multi-Node HPC Benchmark Suite for the physical Ubuntu cluster.
# Nodes, slots and subnet all come from cluster_hosts (via cluster_env.sh).
#
# Phases:
#   0. Solver validation on the cluster: Navier-Stokes vs Ghia et al. (1982),
#      heat vs the exact Gaussian solution (all nodes, halo exchange over Ethernet)
#   1. Navier-Stokes (lid-driven cavity, Re=100) x 6 balancers x rank ladder
#   2. Heat equation x 6 balancers x rank ladder
#   3. hybrid-ai with online RL learning, 100 steps
#   4. alpha sweep (proposed, Navier-Stokes, locked alpha)
#   5. strong scaling: fixed 12x12 blocks of 256^2 cells, baseline/proposed/hybrid-ai
#   6. ablation (2, 4, 16 ranks/node): proposed with one component off, old
#      carbon governor, no noise gate, three error budgets
# Timing runs are pinned (--bind-to core) with at most 16 ranks per node, one
# per physical core (D-047). Greedy, diffusion and Zoltan run with hysteresis
# 1 and 3 (labels *-h3) so each can be reported in its best configuration (D-043).
# Phases 1, 2, 5 and 6 also measure end-to-end accuracy against the baseline
# run of the same configuration (METRIC_FINAL_L2_ERR, D-044).
#
# Usage (ON THE MASTER NODE, ideally inside tmux):
#   ./run_cluster_suite.sh [TRIALS] [STEPS] [PHASES]
#   ./run_cluster_suite.sh 5 100           # all phases, 5 trials (recommended)
#   ./run_cluster_suite.sh 3 100 "5 6"     # resume: phases 5 and 6 only
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Everything this script prints (including errors from the Python drivers and
# mpirun) is also saved to results/logs/, so a failed run can be shared as one
# file. The log is included in the results archive.
mkdir -p "$SCRIPT_DIR/results/logs"
LOG_FILE="$SCRIPT_DIR/results/logs/suite_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "[*] Logging this run to $LOG_FILE"

TRIALS=${1:-3}
STEPS=${2:-60}
PHASES=" ${3:-0 1 2 3 4 5 6} "
run_phase() { [[ "$PHASES" == *" $1 "* ]]; }

# 1. Activate Python virtual environment
if [ -d "$SCRIPT_DIR/venv" ]; then
    source "$SCRIPT_DIR/venv/bin/activate"
else
    echo "ERROR: venv not found. Please run ./cluster_node_setup.sh first."
    exit 1
fi

source "$SCRIPT_DIR/cluster_env.sh"

# Rank ladder: 1, 2, 4, 8, 16 ranks per node. Capped at 16 per node (one rank
# per physical core, ranks pinned): Hyper-Threading siblings made timings
# noisy (D-047).
MAX_PER_NODE=16
RAW_RANKS=($NUM_NODES $(( NUM_NODES * 2 )) $(( NUM_NODES * 4 )) $(( NUM_NODES * 8 )) $(( NUM_NODES * MAX_PER_NODE )))
RANKS=($(for r in "${RAW_RANKS[@]}"; do if [ "$r" -le "$TOTAL_SLOTS" ]; then echo "$r"; fi; done | sort -nu))
LADDER_BALANCERS=(hybrid-ai proposed zoltan zoltan-h3 baseline diffusion diffusion-h3 greedy greedy-h3)
RANK_STR="${RANKS[*]}"

echo "================================================================="
echo "   SL-HLB MULTI-NODE DISTRIBUTED CLUSTER BENCHMARK SUITE         "
echo "================================================================="
echo "[*] Head Node Hostname: $(hostname)"
echo "[*] Head Node IP: $HEAD_IP"
echo "[*] Cluster Hostfile: $HOSTFILE"
echo "[*] Nodes Configured: $NUM_NODES (${NODES[*]})"
echo "[*] Total Compute Slots: $TOTAL_SLOTS"
echo "[*] MPI subnet: $CLUSTER_SUBNET"
echo "[*] Distributed Rank Configurations: $RANK_STR"
echo "[*] Trials per Config: $TRIALS | Steps per Run: $STEPS | Phases:$PHASES"
echo "[*] Start Time: $(date)"
echo "================================================================="

mkdir -p "$SCRIPT_DIR/results" "$SCRIPT_DIR/results/figures" "$SCRIPT_DIR/analysis"

# Pre-flight: every node must run the same Open MPI and the same sources.
echo ">>> Pre-flight consistency check..."
LOCAL_FP="$(cat src/*.c src/*.h src/*.cpp Makefile | sha256sum | cut -c1-16)"
for ip in "${NODES[@]}"; do
    R_FP="$(cluster_ssh "$ip" "cd '$SCRIPT_DIR' && cat src/*.c src/*.h src/*.cpp Makefile | sha256sum | cut -c1-16" 2>/dev/null || echo unreachable)"
    if [ "$R_FP" != "$LOCAL_FP" ]; then
        echo "ERROR: node $ip source fingerprint '$R_FP' != master '$LOCAL_FP'."
        echo "       Redeploy slhlb_cluster_package.tar.gz and rerun ./cluster_node_setup.sh there."
        exit 1
    fi
done
echo "    [✓] All $NUM_NODES nodes run identical sources ($LOCAL_FP)."

# Record cluster hardware & network telemetry
SYS_INFO_FILE="$SCRIPT_DIR/results/cluster_system_info.txt"
{
    echo "================================================================="
    echo "SL-HLB Multi-Node Physical Cluster Specifications"
    echo "Date: $(date)"
    echo "================================================================="
    echo "Head Node Hostname: $(hostname)"
    echo "MPI subnet: $CLUSTER_SUBNET"
    echo "Head Node IP: $HEAD_IP"
    echo "Active Nodes ($NUM_NODES): ${NODES[*]}"
    echo "Total Compute Slots: $TOTAL_SLOTS"
    echo "Source fingerprint: $LOCAL_FP"
    echo ""
    echo "Network interfaces on Head Node:"
    ip -br a 2>/dev/null || true
    echo ""
    for ip in "${NODES[@]}"; do
        echo "--- Node $ip ---"
        cluster_ssh "$ip" "hostname; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core'; free -h | head -n 2" 2>/dev/null || echo "(unreachable)"
        if [ "$ip" != "$HEAD_IP" ]; then
            echo "Ping latency from head:"
            ping -c 4 "$ip" 2>/dev/null | tail -n 1 || true
        fi
        echo ""
    done
    echo "OpenMPI Version:"
    mpirun --version 2>/dev/null | head -n 1 || true
    echo ""
    echo "Cluster Hostfile Content ($HOSTFILE):"
    cat "$HOSTFILE"
} > "$SYS_INFO_FILE"

# Clean transient run state, and start the RL policy from the neutral
# (uniform) policy so every campaign is reproducible: what hybrid-ai learns
# comes only from this campaign's measured outcomes.
rm -f "$SCRIPT_DIR/results/experience.csv"
rm -f "$SCRIPT_DIR/results/online_trainer.log"
rm -f "$SCRIPT_DIR/results/telemetry.csv"
rm -f "$SCRIPT_DIR/results/online_learning_history.csv"
rm -rf "$SCRIPT_DIR/results/ref"
python3 ai_models/init_policy.py > /dev/null
echo 0 > ai_models/rl_updates.txt
rm -f ai_models/calib_state.txt "$SCRIPT_DIR/results/calib_log.csv"   # calibration starts from the cost model each campaign
rm -f ai_models/select_state.txt                                       # strategy selection learns per campaign

STRESS_RANKS=$(( NUM_NODES * 8 ))
if [ "$STRESS_RANKS" -gt "$TOTAL_SLOTS" ]; then STRESS_RANKS=$TOTAL_SLOTS; fi

# ------------------------------------------------------------------------------
# PHASE 0: Solver validation on the cluster
# ------------------------------------------------------------------------------
if run_phase 0; then
    echo ""
    echo ">>> [Phase 0/4] Validating the solvers across $NUM_NODES nodes..."
    VAL_RANKS=16
    if [ "$VAL_RANKS" -gt "$TOTAL_SLOTS" ]; then VAL_RANKS=$TOTAL_SLOTS; fi
    mpirun "${MPI_ARGS[@]}" $(map_args "$VAL_RANKS") -n "$VAL_RANKS" ./scripts/slhlb_sim --validate ghia \
        | tee "$SCRIPT_DIR/results/validation_ghia.log" | grep -E "METRIC_GHIA|DIVERGENCE|WALL_TIME"
    mpirun "${MPI_ARGS[@]}" $(map_args "$VAL_RANKS") -n "$VAL_RANKS" ./scripts/slhlb_sim --validate heat \
        | tee "$SCRIPT_DIR/results/validation_heat.log" | grep -E "METRIC_HEAT|WALL_TIME"
fi

# ------------------------------------------------------------------------------
# EXPERIMENT 1: Navier-Stokes (lid-driven cavity, Re=100) benchmark
# ------------------------------------------------------------------------------
if run_phase 1; then
    echo ""
    echo ">>> [Phase 1/4] Running Distributed Navier-Stokes Benchmark across $NUM_NODES Nodes..."
    python3 scripts/run_workload1_experiments.py \
        --ranks "${RANKS[@]}" \
        --balancers "${LADDER_BALANCERS[@]}" \
        --trials "$TRIALS" \
        --steps "$STEPS" \
        --workload navier \
        --hostfile "$HOSTFILE" \
        --output "workload1_cluster_comparison.json" \
        --skip-compile

    # Analysis scripts read the historical file names; keep them in sync.
    cp -f workload1_cluster_comparison.json workload1_baremetal_comparison.json 2>/dev/null || true
    cp -f workload1_cluster_comparison.json workload1_baseline_comparison.json 2>/dev/null || true
    cp -f workload1_cluster_comparison_stats.json workload1_baremetal_comparison_stats.json 2>/dev/null || true
    cp -f workload1_cluster_comparison_stats.json workload1_baseline_comparison_stats.json 2>/dev/null || true

    echo ">>> Generating Workload 1 Analysis and Statistics..."
    python3 scripts/analyze_workload1.py
    python3 scripts/plot_workload1_results.py
fi

# ------------------------------------------------------------------------------
# EXPERIMENT 2: Heat equation benchmark (AMR, perturbation events)
# ------------------------------------------------------------------------------
if run_phase 2; then
    echo ""
    echo ">>> [Phase 2/4] Running Distributed AMR Heat Diffusion Benchmark across $NUM_NODES Nodes..."
    python3 scripts/compare_baselines.py \
        --ranks "${RANKS[@]}" \
        --balancers "${LADDER_BALANCERS[@]}" \
        --trials "$TRIALS" \
        --steps "$STEPS" \
        --workload heat \
        --hostfile "$HOSTFILE" \
        --output "baseline_cluster_comparison.json" \
        --skip-compile

    cp -f baseline_cluster_comparison.json baseline_baremetal_comparison.json 2>/dev/null || true
    cp -f baseline_cluster_comparison.json baseline_comparison_raw.json 2>/dev/null || true
    cp -f baseline_cluster_comparison_stats.json baseline_baremetal_comparison_stats.json 2>/dev/null || true
    cp -f baseline_cluster_comparison_stats.json baseline_comparison_stats.json 2>/dev/null || true

    echo ">>> Generating Baseline Analysis and Plots..."
    python3 scripts/analyze_baselines.py
fi

# ------------------------------------------------------------------------------
# EXPERIMENT 3: Distributed Online RL Hot-Swapping Stress Test
# ------------------------------------------------------------------------------
if run_phase 3; then
    echo ""
    echo ">>> [Phase 3/4] Running 100-Step Distributed Online RL Adaptation Stress Run..."
    echo "  -> Executing hybrid-ai at $STRESS_RANKS ranks across the $NUM_NODES nodes for 100 steps..."
    rm -f "$SCRIPT_DIR/results/online_trainer.log"
    mpirun "${MPI_ARGS[@]}" $(map_args "$STRESS_RANKS") -n "$STRESS_RANKS" ./scripts/slhlb_sim \
        --balancer hybrid-ai \
        --workload heat \
        --steps 100 > "$SCRIPT_DIR/results/stress_test_hybrid_ai.log" 2>&1

    # The last trainer may still be running in the background; wait for it.
    flock "$SCRIPT_DIR/results/.online_trainer.lock" true 2>/dev/null || true

    echo "  -> Verifying online training convergence..."
    if [ -f "$SCRIPT_DIR/results/online_trainer.log" ]; then
        echo "  [Online Trainer Log Highlights]:"
        tail -n 15 "$SCRIPT_DIR/results/online_trainer.log"
    fi
fi

# ------------------------------------------------------------------------------
# EXPERIMENT 4: Alpha Approximation Parameter Sweep Across Nodes
# ------------------------------------------------------------------------------
if run_phase 4; then
    echo ""
    echo ">>> [Phase 4/4] Running Distributed Alpha Approximation Sweep across $NUM_NODES Nodes..."
    SWEEP_RANKS=($(printf '%s\n' "$NUM_NODES" "$(( NUM_NODES * 4 ))" "$STRESS_RANKS" | sort -nu))
    python3 scripts/sweep_workload1_alpha.py \
        --ranks "${SWEEP_RANKS[@]}" \
        --alphas 1.0 1.1 1.2 1.5 2.0 \
        --steps "$STEPS" \
        --balancer proposed \
        --workload navier \
        --hostfile "$HOSTFILE" \
        --skip-compile || true
fi

# ------------------------------------------------------------------------------
# EXPERIMENT 5: Strong scaling (fixed domain, D-042)
# ------------------------------------------------------------------------------
if run_phase 5; then
    echo ""
    echo ">>> [Phase 5/6] Strong scaling: fixed 12x12 blocks of 256^2 cells at ${RANK_STR} ranks..."
    python3 scripts/run_paper_experiments.py --mode strong \
        --ranks "${RANKS[@]}" \
        --blocks-per-side 12 --block-cells 256 --max-level 1 \
        --trials "$TRIALS" \
        --steps "$STEPS" \
        --hostfile "$HOSTFILE" || true
fi

# ------------------------------------------------------------------------------
# EXPERIMENT 6: Ablation of the proposed engine (D-045)
# ------------------------------------------------------------------------------
if run_phase 6; then
    echo ""
    ABL_RANKS=($(printf '%s\n' "$(( NUM_NODES * 2 ))" "$(( NUM_NODES * 4 ))" "$(( NUM_NODES * 16 ))" | awk -v m="$TOTAL_SLOTS" '$1 <= m' | sort -nu))
    echo ">>> [Phase 6/6] Ablation at ${ABL_RANKS[*]} ranks..."
    python3 scripts/run_paper_experiments.py --mode ablation \
        --ranks "${ABL_RANKS[@]}" \
        --trials "$TRIALS" \
        --steps "$STEPS" \
        --hostfile "$HOSTFILE" || true
fi

echo ""
echo ">>> [Deep Dive] Generating adaptive-component figures and report (measured data only)..."
python3 scripts/plot_hybrid_ai_deep_dive.py || true
echo ">>> [Paper] Accuracy, strong-scaling and ablation tables..."
python3 scripts/analyze_paper.py || true
rm -rf "$SCRIPT_DIR/results/ref"

# ------------------------------------------------------------------------------
# Summary and Archival
# ------------------------------------------------------------------------------
echo ""
echo "================================================================="
echo "   EXPERIMENTS COMPLETED. PACKAGING CLUSTER ARTIFACTS...         "
echo "================================================================="

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ARCHIVE_NAME="cluster_results_${TIMESTAMP}.tar.gz"

shopt -s nullglob
tar -czf "$SCRIPT_DIR/$ARCHIVE_NAME" results/ analysis/ *.json *.csv cluster_hosts

echo ""
echo "================================================================="
echo "   ALL $NUM_NODES-NODE DISTRIBUTED BENCHMARKS SUCCESSFULLY EXECUTED!"
echo "================================================================="
echo "[*] Results archive created: $SCRIPT_DIR/$ARCHIVE_NAME"
echo "================================================================="
