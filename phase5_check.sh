#!/usr/bin/env bash
# ==============================================================================
# Phase 5 of the "fidelity as a resource" plan (D-067): P/E-core-aware
# placement. At start-up every rank times the workload's kernel (all ranks at
# once, so memory contention is included) and the initial Hilbert partition
# gives each rank blocks in proportion to its measured speed (--placement
# speed). The question: with the E-cores 2.8-3.7x slower (D-059), does 16
# ranks per node (P + E) finally beat 8 per node (P only)?
# For heat and Navier-Stokes at 8 and 16 ranks per node:
#   even-none    equal blocks per rank, no balancing (the old baseline)
#   speed-none   speed-weighted blocks, no balancing
#   even-mig     equal blocks, SL-HLB migration only (block model, D-061)
#   speed-mig    speed-weighted blocks + SL-HLB migration only
#   even-fp32    equal blocks, FP32 everywhere (D-066)
#   speed-fp32   speed-weighted blocks, FP32 everywhere
#
# Usage (on the master, after deploying the package):  ./phase5_check.sh [TRIALS] [STEPS]
# Output: phase5_results_<timestamp>.tar.gz in this folder (send it back).
# About 25-35 minutes with the defaults (3 trials, 120 steps). No sudo.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

TRIALS=${1:-3}
STEPS=${2:-120}
SEEDS=(1001 1002 1004 1005 1006)
OUT="$SCRIPT_DIR/results/phase5"
rm -rf "$OUT" && mkdir -p "$OUT"
if [ ! -x scripts/slhlb_sim ]; then echo "[!] scripts/slhlb_sim missing: deploy the package first"; exit 1; fi

VARIANTS=(
    "even-none|--balancer baseline"
    "speed-none|--balancer baseline --placement speed"
    "even-mig|--balancer proposed --ablation migonly"
    "speed-mig|--balancer proposed --ablation migonly --placement speed"
    "even-fp32|--balancer baseline --carbon-fidelity fp32,fp32,fp32"
    "speed-fp32|--balancer baseline --carbon-fidelity fp32,fp32,fp32 --placement speed"
)
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }

echo "[*] $NUM_NODES nodes: ${NODES[*]}"
echo "workload,ppr,variant,trial,seed,wall_time,compute_time,comm_time,migrations,cell_updates,energy_j,carbon_g,slowest_weight" > "$OUT/runs.csv"
for W in heat navier; do
    for PPR in 8 16; do
        N=$(( PPR * NUM_NODES ))
        for t in $(seq 1 "$TRIALS"); do
            SEED=${SEEDS[$((t - 1))]}
            for V in "${VARIANTS[@]}"; do
                name=${V%%|*}; args=${V#*|}
                log="$OUT/${W}_${PPR}_${name}_$t.log"
                echo -n "[*] $W @ $N ranks ($PPR/node) $name seed $SEED ... "
                # shellcheck disable=SC2086
                mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim $args \
                    --workload "$W" --steps "$STEPS" --seed "$SEED" < /dev/null > "$log" 2>&1
                wt=$(metric METRIC_WALL_TIME "$log")
                sw=$(grep -m1 "^PLACEMENT_WEIGHTS" "$log" | tr ' ' '\n' | tail -n +2 | sort -g | head -n 1)
                echo "${wt:-FAIL}${sw:+  slowest rank ${sw}x}"
                echo "$W,$PPR,$name,$t,$SEED,${wt:-},$(metric METRIC_COMPUTE_TIME "$log"),$(metric METRIC_COMM_TIME "$log"),$(metric METRIC_MIGRATIONS "$log"),$(metric METRIC_CELL_UPDATES "$log"),$(metric METRIC_REAL_RAPL_ENERGY_JOULES "$log"),$(metric METRIC_CARBON_GRAMS_RAPL "$log"),${sw:-}" >> "$OUT/runs.csv"
            done
        done
    done
done

python3 scripts/phase5_summary.py "$OUT" | tee "$OUT/summary.txt"

TS=$(date +%Y%m%d_%H%M%S)
tar czf "phase5_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" phase5
echo "[✓] Send back: $SCRIPT_DIR/phase5_results_$TS.tar.gz"
