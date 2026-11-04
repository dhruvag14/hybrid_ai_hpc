#!/usr/bin/env bash
# ==============================================================================
# Phase 4 of the "fidelity as a resource" plan (D-066): carbon-elastic
# fidelity. The fidelity of the whole domain follows the grid's carbon band
# (--carbon-fidelity K_clean,K_mid,K_dirty); energy is measured with RAPL on
# every node every step, carbon = energy x the real UK grid intensity of that
# step. No load balancing (baseline balancer), so only fidelity differs.
# For heat and Navier-Stokes at 8 and 16 ranks per node:
#   fp64          full precision always (the reference policy)
#   fp32          FP32 always
#   el-32         FP64 when clean, FP32 otherwise
#   el-32d        FP32 only when dirty
#   el-c          FP32, coarse when dirty
#   coarse        coarse always (far end: AMR stays at the coarse level, a
#                 lower-resolution run; D-066)
# Heat runs track the guaranteed error bound (--bound; valid without coarse).
# Every seed is a different window of the carbon trace (seed 1003: clean all
# the way), so policies are compared with fp64 on the same seed.
#
# Usage (on the master, after deploying the package):  ./phase4_check.sh [TRIALS] [STEPS]
# Output: phase4_results_<timestamp>.tar.gz in this folder (send it back).
# About 30-40 minutes with the defaults (3 trials, 120 steps). No sudo.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

TRIALS=${1:-3}
STEPS=${2:-120}
SEEDS=(1001 1002 1003 1004 1005)
OUT="$SCRIPT_DIR/results/phase4"
rm -rf "$OUT" && mkdir -p "$OUT"
if [ ! -x scripts/slhlb_sim ]; then echo "[!] scripts/slhlb_sim missing: deploy the package first"; exit 1; fi

VARIANTS=(
    "fp64|"
    "fp32|--carbon-fidelity fp32,fp32,fp32"
    "el-32|--carbon-fidelity fp64,fp32,fp32"
    "el-32d|--carbon-fidelity fp64,fp64,fp32"
    "el-c|--carbon-fidelity fp32,fp32,coarse"
    "coarse|--carbon-fidelity coarse,coarse,coarse"
)
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }

echo "[*] $NUM_NODES nodes: ${NODES[*]}"
echo "workload,ppr,variant,trial,seed,wall_time,energy_j,carbon_g,ci_mean,steps_clean,steps_mid,steps_dirty,e_clean,e_mid,e_dirty,steps_fp32,steps_coarse,final_l2,final_linf,bound_rel,bound_holds,bound_valid,rapl_nodes" > "$OUT/runs.csv"
for W in heat navier; do
    BOUND=""; [ "$W" = heat ] && BOUND="--bound"
    for PPR in 8 16; do
        N=$(( PPR * NUM_NODES ))
        REF="$OUT/ref_${W}_${PPR}.bin"
        mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim --balancer baseline \
            --workload "$W" --steps "$STEPS" --seed 1000 --ref-out "$REF" < /dev/null > "$OUT/ref_${W}_${PPR}.log" 2>&1
        echo "[*] reference $W @ $N ranks: $(metric METRIC_FINAL_REF "$OUT/ref_${W}_${PPR}.log")"
        for t in $(seq 1 "$TRIALS"); do
            SEED=${SEEDS[$((t - 1))]}
            for V in "${VARIANTS[@]}"; do
                name=${V%%|*}; args=${V#*|}
                log="$OUT/${W}_${PPR}_${name}_$t.log"
                echo -n "[*] $W @ $N ranks ($PPR/node) $name seed $SEED ... "
                # shellcheck disable=SC2086
                mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim --balancer baseline $args $BOUND \
                    --workload "$W" --steps "$STEPS" --seed "$SEED" --ref-in "$REF" < /dev/null > "$log" 2>&1
                wt=$(metric METRIC_WALL_TIME "$log")
                echo "${wt:-FAIL}  $(metric METRIC_REAL_RAPL_ENERGY_JOULES "$log") J  $(metric METRIC_CARBON_GRAMS_RAPL "$log") g"
                echo "$W,$PPR,$name,$t,$SEED,${wt:-},$(metric METRIC_REAL_RAPL_ENERGY_JOULES "$log"),$(metric METRIC_CARBON_GRAMS_RAPL "$log"),$(metric METRIC_CARBON_INTENSITY_MEAN "$log"),$(metric METRIC_CARBON_STEPS_CLEAN "$log"),$(metric METRIC_CARBON_STEPS_MID "$log"),$(metric METRIC_CARBON_STEPS_DIRTY "$log"),$(metric METRIC_ENERGY_J_CLEAN "$log"),$(metric METRIC_ENERGY_J_MID "$log"),$(metric METRIC_ENERGY_J_DIRTY "$log"),$(metric METRIC_APPROX_STEPS_FP32 "$log"),$(metric METRIC_APPROX_STEPS_COARSE "$log"),$(metric METRIC_FINAL_L2_ERR "$log"),$(metric METRIC_FINAL_LINF_ERR "$log"),$(metric METRIC_BOUND_REL "$log"),$(metric METRIC_BOUND_HOLDS "$log"),$(metric METRIC_BOUND_VALID "$log"),$(metric METRIC_RAPL_NODES_SAMPLED "$log")" >> "$OUT/runs.csv"
            done
        done
    done
done

python3 scripts/phase4_summary.py "$OUT" | tee "$OUT/summary.txt"

TS=$(date +%Y%m%d_%H%M%S)
tar czf "phase4_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" phase4
echo "[✓] Send back: $SCRIPT_DIR/phase4_results_$TS.tar.gz"
