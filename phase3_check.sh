#!/usr/bin/env bash
# ==============================================================================
# Phase 3 of the "fidelity as a resource" plan (D-065): the guaranteed
# end-to-end error bound of FP32 blocks (heat: proven, max norm; Navier-Stokes:
# accounting figure only, empirical check), tracked online (--bound) and
# compared with the measured error against the FP64 baseline.
# For heat and Navier-Stokes at 8 and 16 ranks per node:
#   baseline          no balancing, FP64 (writes the reference)
#   apxonly-nobound   FP32 forced, no bound tracking (overhead reference)
#   apxonly-fp32      FP32 forced whenever imbalanced, bound tracked
#   proposed-fp32     SL-HLB in full, FP32 knob, bound tracked
#   apxonly-guard     as apxonly-fp32 with --bound-limit 1e-4 (FP32 stops at
#                     half the limit; later refinements can still scale the
#                     bound, see D-065)
# The bound holds for the FP64 run with the same AMR history, so every run's
# METRIC_AMR_HASH is compared with the reference's.
#
# Usage (on the master, after deploying the package and running
# cluster_node_setup.sh on every node):   ./phase3_check.sh [TRIALS] [STEPS]
# Output: phase3_results_<timestamp>.tar.gz in this folder (send it back).
# About 25-35 minutes with the defaults (4 trials, 120 steps). No sudo.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

TRIALS=${1:-4}                  # at most 4 (SEEDS)
STEPS=${2:-120}
SEEDS=(1001 1002 1004 1005)     # 1003: clean carbon window, nothing approximates
OUT="$SCRIPT_DIR/results/phase3"
rm -rf "$OUT" && mkdir -p "$OUT"
if [ ! -x scripts/slhlb_sim ]; then echo "[!] scripts/slhlb_sim missing: run cluster_node_setup.sh on every node first"; exit 1; fi

VARIANTS=(
    "apxonly-nobound|--balancer proposed --ablation apxonly --approx-kind fp32"
    "apxonly-fp32|--balancer proposed --ablation apxonly --approx-kind fp32 --bound"
    "proposed-fp32|--balancer proposed --approx-kind fp32 --bound"
    "apxonly-guard|--balancer proposed --ablation apxonly --approx-kind fp32 --bound-limit 1e-4"
)
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }

echo "[*] $NUM_NODES nodes: ${NODES[*]}"
echo "workload,ppr,variant,trial,seed,wall_time,steps_fp32,final_l2,final_linf,bound_rel,bound_holds,bound_valid,amr_match,tripped_step" > "$OUT/runs.csv"
for W in heat navier; do
    for PPR in 8 16; do
        N=$(( PPR * NUM_NODES ))
        REF="$OUT/ref_${W}_${PPR}.bin"; RLOG="$OUT/ref_${W}_${PPR}.log"
        mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim --balancer baseline \
            --workload "$W" --steps "$STEPS" --seed 1000 --ref-out "$REF" < /dev/null > "$RLOG" 2>&1
        RHASH=$(metric METRIC_AMR_HASH "$RLOG")
        echo "[*] reference $W @ $N ranks: $(metric METRIC_FINAL_REF "$RLOG"), AMR hash $RHASH"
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
                h=$(metric METRIC_AMR_HASH "$log"); m=0; [ -n "$h" ] && [ "$h" = "$RHASH" ] && m=1
                echo "${wt:-FAIL}  bound $(metric METRIC_BOUND_REL "$log")  linf $(metric METRIC_FINAL_LINF_ERR "$log")"
                echo "$W,$PPR,$name,$t,$SEED,${wt:-},$(metric METRIC_APPROX_STEPS_FP32 "$log"),$(metric METRIC_FINAL_L2_ERR "$log"),$(metric METRIC_FINAL_LINF_ERR "$log"),$(metric METRIC_BOUND_REL "$log"),$(metric METRIC_BOUND_HOLDS "$log"),$(metric METRIC_BOUND_VALID "$log"),$m,$(metric METRIC_BOUND_TRIPPED_STEP "$log")" >> "$OUT/runs.csv"
            done
        done
    done
done

python3 scripts/phase3_summary.py "$OUT" | tee "$OUT/summary.txt"

TS=$(date +%Y%m%d_%H%M%S)
tar czf "phase3_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" phase3
echo "[✓] Send back: $SCRIPT_DIR/phase3_results_$TS.tar.gz"
