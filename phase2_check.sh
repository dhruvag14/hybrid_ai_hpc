#!/usr/bin/env bash
# ==============================================================================
# Phase 2 of the "fidelity as a resource" plan (D-062): one error budget spent
# by ratio greedy over both knobs (--approx-kind auto): FP32 first, coarsening
# (or FP32 -> coarse) only where more saving is still bought per unit error.
# For heat and Navier-Stokes at 8 and 16 ranks per node:
#   baseline               no balancing, FP64 (also writes the reference)
#   proposed-{coarse,fp32,auto}  SL-HLB in full with each knob setting
#   apxonly-{coarse,fp32,auto}   approximation forced whenever imbalanced
#   apxonly-auto-b1e-3, -b1e-4   auto with a 10x / 100x smaller error budget
#                                (time-vs-accuracy curve of one budget)
# Seeds 1001, 1002, 1004, 1005: seed 1003's carbon window is clean for the
# whole run, so no approximation would start (D-048, D-060).
#
# Usage (on the master, after deploying the package and running
# cluster_node_setup.sh on every node):   ./phase2_check.sh [TRIALS] [STEPS]
# Output: phase2_results_<timestamp>.tar.gz in this folder (send it back).
# Takes about 25-35 minutes with the defaults (4 trials, 60 steps). No sudo;
# run it in the network regime you want (network_regime.sh) and say which.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

TRIALS=${1:-4}                  # at most 4 (SEEDS)
STEPS=${2:-60}
OUT="$SCRIPT_DIR/results/phase2"
rm -rf "$OUT" && mkdir -p "$OUT"
if [ ! -x scripts/slhlb_sim ]; then echo "[!] scripts/slhlb_sim missing: run cluster_node_setup.sh on every node first"; exit 1; fi

VARIANTS=(
    "baseline|--balancer baseline"
    "proposed-coarse|--balancer proposed --approx-kind coarse"
    "proposed-fp32|--balancer proposed --approx-kind fp32"
    "proposed-auto|--balancer proposed --approx-kind auto"
    "apxonly-coarse|--balancer proposed --ablation apxonly --approx-kind coarse"
    "apxonly-fp32|--balancer proposed --ablation apxonly --approx-kind fp32"
    "apxonly-auto|--balancer proposed --ablation apxonly --approx-kind auto"
    "apxonly-auto-b1e-3|--balancer proposed --ablation apxonly --approx-kind auto --error-budget 0.001"
    "apxonly-auto-b1e-4|--balancer proposed --ablation apxonly --approx-kind auto --error-budget 0.0001"
)
SEEDS=(1001 1002 1004 1005)
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}' | tr -d '%'; }

echo "[*] $NUM_NODES nodes: ${NODES[*]}"
echo "workload,ppr,ranks,variant,trial,seed,wall_time,compute_time,comm_time,shadow_time,throughput,approx_block_steps,err_mean,err_max,final_l2,final_linf,final_ref,migrations,approximations,budget_restores,approx_reverts,avg_cpu_util,carbon_g,steps_coarse,steps_fp32,n_coarse,n_fp32,n_upgrade" > "$OUT/runs.csv"
for W in heat navier; do
    for PPR in 8 16; do
        N=$(( PPR * NUM_NODES ))
        REF="$OUT/ref_${W}_${PPR}.bin"
        # reference: FP64, no balancing (decomposition-independent fields)
        mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim --balancer baseline \
            --workload "$W" --steps "$STEPS" --seed 1000 --ref-out "$REF" < /dev/null > "$OUT/ref_${W}_${PPR}.log" 2>&1
        echo "[*] reference $W @ $N ranks: $(metric METRIC_FINAL_REF "$OUT/ref_${W}_${PPR}.log")"
        for t in $(seq 1 "$TRIALS"); do
            SEED=${SEEDS[$((t - 1))]}
            for V in "${VARIANTS[@]}"; do
                name=${V%%|*}; args=${V#*|}
                log="$OUT/${W}_${PPR}_${name}_$t.log"
                echo -n "[*] $W @ $N ranks ($PPR/node) $name trial $t ... "
                # shellcheck disable=SC2086
                mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim $args \
                    --workload "$W" --steps "$STEPS" --seed "$SEED" --ref-in "$REF" < /dev/null > "$log" 2>&1
                wt=$(metric METRIC_WALL_TIME "$log")
                echo "${wt:-FAIL}"
                echo "$W,$PPR,$N,$name,$t,$SEED,${wt:-},$(metric METRIC_COMPUTE_TIME "$log"),$(metric METRIC_COMM_TIME "$log"),$(metric METRIC_SHADOW_TIME "$log"),$(metric METRIC_THROUGHPUT "$log"),$(metric METRIC_APPROX_BLOCK_STEPS "$log"),$(metric METRIC_APPROX_ERROR_MEAN "$log"),$(metric METRIC_APPROX_ERROR_MAX "$log"),$(metric METRIC_FINAL_L2_ERR "$log"),$(metric METRIC_FINAL_LINF_ERR "$log"),$(metric METRIC_FINAL_REF "$log"),$(metric METRIC_MIGRATIONS "$log"),$(metric METRIC_APPROXIMATIONS "$log"),$(metric METRIC_BUDGET_RESTORES "$log"),$(metric METRIC_APPROX_REVERTS "$log"),$(metric METRIC_AVG_CPU_UTIL "$log"),$(metric METRIC_CARBON_GRAMS_RAPL "$log"),$(metric METRIC_APPROX_STEPS_COARSE "$log"),$(metric METRIC_APPROX_STEPS_FP32 "$log"),$(metric METRIC_APPROX_N_COARSE "$log"),$(metric METRIC_APPROX_N_FP32 "$log"),$(metric METRIC_APPROX_N_UPGRADE "$log")" >> "$OUT/runs.csv"
            done
        done
    done
done

grep -h "\[topology\]" "$OUT"/ref_*.log > "$OUT/network.txt"       # measured at start-up
python3 scripts/phase1_summary.py "$OUT" | tee "$OUT/summary.txt"

TS=$(date +%Y%m%d_%H%M%S)
tar czf "phase2_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" phase2
echo "[✓] Send back: $SCRIPT_DIR/phase2_results_$TS.tar.gz"
