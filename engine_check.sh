#!/usr/bin/env bash
# ==============================================================================
# Engine check (D-061): SL-HLB's plan valuation before and after the fix.
#
# Phase 1 showed SL-HLB migrating up to 75 blocks per run at 16 ranks per
# node, with more off-node halo traffic and a wall time that varied 1.0-2.9 s.
# D-061 values every move with the block that really moves (measured cost),
# the destination core's measured speed (P vs E), the off-node halo time the
# move adds or removes, and the shared network link of each node.
# For heat and Navier-Stokes at 8 and 16 ranks per node:
#   baseline         no balancing
#   diffusion        Cybenko diffusion (reference balancer)
#   migonly-legacy   SL-HLB migration only, pre-D-061 valuation
#   migonly-blocks   SL-HLB migration only, D-061 valuation
#   proposed-legacy  SL-HLB in full, pre-D-061 valuation
#   proposed-blocks  SL-HLB in full, D-061 valuation
#
# Usage (on the master, after deploying the package and running
# cluster_node_setup.sh on every node):   ./engine_check.sh [TRIALS] [STEPS]
# Output: engine_results_<timestamp>.tar.gz in this folder (send it back).
# Takes about 15-25 minutes with the defaults (5 trials, 60 steps). No sudo;
# run it in the network regime you want (network_regime.sh) and say which.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

TRIALS=${1:-5}
STEPS=${2:-60}
OUT="$SCRIPT_DIR/results/engine"
rm -rf "$OUT" && mkdir -p "$OUT"
if [ ! -x scripts/slhlb_sim ]; then echo "[!] scripts/slhlb_sim missing: run cluster_node_setup.sh on every node first"; exit 1; fi

VARIANTS=(
    "baseline|--balancer baseline"
    "diffusion|--balancer diffusion"
    "migonly-legacy|--balancer proposed --ablation migonly --plan-model legacy"
    "migonly-blocks|--balancer proposed --ablation migonly"
    "proposed-legacy|--balancer proposed --plan-model legacy"
    "proposed-blocks|--balancer proposed"
)
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}' | tr -d '%'; }

echo "[*] $NUM_NODES nodes: ${NODES[*]}"
echo "workload,ppr,ranks,variant,trial,seed,wall_time,compute_time,comm_time,shadow_time,throughput,approx_block_steps,err_mean,err_max,final_l2,final_linf,final_ref,migrations,approximations,budget_restores,approx_reverts,avg_cpu_util,carbon_g" > "$OUT/runs.csv"
for W in heat navier; do
    for PPR in 8 16; do
        N=$(( PPR * NUM_NODES ))
        REF="$OUT/ref_${W}_${PPR}.bin"
        # reference: FP64, no balancing (decomposition-independent fields)
        mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim --balancer baseline \
            --workload "$W" --steps "$STEPS" --seed 1000 --ref-out "$REF" < /dev/null > "$OUT/ref_${W}_${PPR}.log" 2>&1
        echo "[*] reference $W @ $N ranks: $(metric METRIC_FINAL_REF "$OUT/ref_${W}_${PPR}.log")"
        for t in $(seq 1 "$TRIALS"); do
            SEED=$((1000 + t))
            for V in "${VARIANTS[@]}"; do
                name=${V%%|*}; args=${V#*|}
                log="$OUT/${W}_${PPR}_${name}_$t.log"
                echo -n "[*] $W @ $N ranks ($PPR/node) $name trial $t ... "
                # shellcheck disable=SC2086
                mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim $args \
                    --workload "$W" --steps "$STEPS" --seed "$SEED" --ref-in "$REF" < /dev/null > "$log" 2>&1
                wt=$(metric METRIC_WALL_TIME "$log")
                echo "${wt:-FAIL}"
                echo "$W,$PPR,$N,$name,$t,$SEED,${wt:-},$(metric METRIC_COMPUTE_TIME "$log"),$(metric METRIC_COMM_TIME "$log"),$(metric METRIC_SHADOW_TIME "$log"),$(metric METRIC_THROUGHPUT "$log"),$(metric METRIC_APPROX_BLOCK_STEPS "$log"),$(metric METRIC_APPROX_ERROR_MEAN "$log"),$(metric METRIC_APPROX_ERROR_MAX "$log"),$(metric METRIC_FINAL_L2_ERR "$log"),$(metric METRIC_FINAL_LINF_ERR "$log"),$(metric METRIC_FINAL_REF "$log"),$(metric METRIC_MIGRATIONS "$log"),$(metric METRIC_APPROXIMATIONS "$log"),$(metric METRIC_BUDGET_RESTORES "$log"),$(metric METRIC_APPROX_REVERTS "$log"),$(metric METRIC_AVG_CPU_UTIL "$log"),$(metric METRIC_CARBON_GRAMS_RAPL "$log")" >> "$OUT/runs.csv"
            done
        done
    done
done

grep -h "\[topology\]" "$OUT"/ref_*.log > "$OUT/network.txt"       # measured at start-up
python3 scripts/phase1_summary.py "$OUT" | tee "$OUT/summary.txt"

TS=$(date +%Y%m%d_%H%M%S)
tar czf "engine_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" engine
echo "[✓] Send back: $SCRIPT_DIR/engine_results_$TS.tar.gz"
