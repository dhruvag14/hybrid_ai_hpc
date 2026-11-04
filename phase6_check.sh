#!/usr/bin/env bash
# ==============================================================================
# Phase 6 of the "fidelity as a resource" plan (D-068): error-bounded halo
# compression of the messages between nodes (--halo-compress fp32 | q16).
# fp32: half the bytes, error <= 2^-24 |v|; q16: per face and field min, max
# and 16-bit steps, ~1/4 of the bytes, error <= (max - min) / 131070. Messages
# inside a node stay uncompressed (shared memory). Heat runs track the
# guaranteed bound, which includes the compression error of off-node ghosts.
# For heat and Navier-Stokes at 8 and 16 ranks per node:
#   fp64-off     FP64 blocks, no compression (also the reference policy)
#   fp64-fp32    FP64 blocks, FP32 halos between nodes
#   fp64-q16     FP64 blocks, q16 halos between nodes
#   best-off     FP32 blocks + speed placement (best configuration, D-067)
#   best-q16     the same + q16 halos
# Run it once per network regime, after switching the regime on every node
# with network_regime.sh, and pass the regime's name:
#   ./phase6_check.sh fast [TRIALS] [STEPS]
#   ./phase6_check.sh slow [TRIALS] [STEPS]
# Output: phase6_<regime>_results_<timestamp>.tar.gz (send it back).
# About 20-30 minutes per regime with the defaults (3 trials, 120 steps).
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

REGIME=${1:-fast}
TRIALS=${2:-3}
STEPS=${3:-120}
SEEDS=(1001 1002 1004 1005 1006)
OUT="$SCRIPT_DIR/results/phase6_$REGIME"
rm -rf "$OUT" && mkdir -p "$OUT"
if [ ! -x scripts/slhlb_sim ]; then echo "[!] scripts/slhlb_sim missing: deploy the package first"; exit 1; fi

VARIANTS=(
    "fp64-off|"
    "fp64-fp32|--halo-compress fp32"
    "fp64-q16|--halo-compress q16"
    "best-off|--carbon-fidelity fp32,fp32,fp32 --placement speed"
    "best-q16|--carbon-fidelity fp32,fp32,fp32 --placement speed --halo-compress q16"
)
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }

echo "[*] regime '$REGIME', $NUM_NODES nodes: ${NODES[*]}"
echo "regime,workload,ppr,variant,trial,seed,wall_time,comm_time,halo_bytes,halo_raw_bytes,comp_errmax,cell_updates,energy_j,final_l2,final_linf,bound_rel,bound_holds,bound_valid,net_bw_mbps,net_lat_us" > "$OUT/runs.csv"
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
                echo "${wt:-FAIL}  halo $(metric METRIC_HALO_BYTES "$log") B"
                echo "$REGIME,$W,$PPR,$name,$t,$SEED,${wt:-},$(metric METRIC_COMM_TIME "$log"),$(metric METRIC_HALO_BYTES "$log"),$(metric METRIC_HALO_RAW_BYTES "$log"),$(metric METRIC_HALO_COMPRESS_ERRMAX "$log"),$(metric METRIC_CELL_UPDATES "$log"),$(metric METRIC_REAL_RAPL_ENERGY_JOULES "$log"),$(metric METRIC_FINAL_L2_ERR "$log"),$(metric METRIC_FINAL_LINF_ERR "$log"),$(metric METRIC_BOUND_REL "$log"),$(metric METRIC_BOUND_HOLDS "$log"),$(metric METRIC_BOUND_VALID "$log"),$(metric METRIC_NET_BANDWIDTH_MBPS "$log"),$(metric METRIC_NET_LATENCY_US "$log")" >> "$OUT/runs.csv"
            done
        done
    done
done

python3 scripts/phase6_summary.py "$OUT" | tee "$OUT/summary.txt"

TS=$(date +%Y%m%d_%H%M%S)
tar czf "phase6_${REGIME}_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" "phase6_$REGIME"
echo "[✓] Send back: $SCRIPT_DIR/phase6_${REGIME}_results_$TS.tar.gz"
