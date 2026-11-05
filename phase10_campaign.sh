#!/usr/bin/env bash
# ==============================================================================
# Phase 10 (D-080): Navier-Stokes error evidence beyond the final error.
#
# Every run is compared with its FP64 reference every K steps (--series-every),
# so each log holds the error history (lines "SERIES step linf l2 rmax").
#
#   ns12  12 x 12 blocks, 16/node, LONG steps (default 960):
#           fp32            static FP32 everywhere
#           full            FP32 + speed placement + q16 halos
#           pu7-8           FP64, uniform perturbation 1e-7 at step 8
#           pu5-8           FP64, uniform perturbation 1e-5 at step 8 (linearity)
#           pr7-8           FP64, random   perturbation 1e-7 at step 8
#           pu7-mid         FP64, uniform perturbation 1e-7 at step LONG/2
#         The perturbed FP64 runs measure how much the scheme amplifies an
#         error of FP32 size; with the one-step FP32 error of the shadow steps
#         (METRIC_SHADOW_LINF_MAX) they give an estimate of the FP32 error.
#   ns24  24 x 24 blocks, 16/node, LONG/2 steps: fp32, pu7-8
#   ctl   heat and advection-diffusion, 12 x 12, 16/node, LONG steps, FP32
#         with the guaranteed bound: the same error history where a bound
#         exists, for comparison
#
# The seed only selects the carbon window, which fixed fidelity ignores, so
# one run per configuration is enough (the numerics do not change with it).
#
# Usage (on the master, normal network, inside tmux):
#   ./phase10_campaign.sh fast            # ~20-30 min
# Optional 2nd / 3rd argument: LONG steps (default 960), frame interval
# (default 32). Reference frames go to results/phase10_<regime>/*.series
# (a few hundred MB) and are deleted at the end.
# Output: phase10_<regime>_results_<timestamp>.tar.gz (send it back).
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

REGIME=${1:-fast}
LONG=${2:-960}
K=${3:-32}
PPR=16
OUT="$SCRIPT_DIR/results/phase10_$REGIME"
fresh_results_dir "$OUT"   # D-085: new binary -> fresh folder
if [ ! -x scripts/slhlb_sim ]; then echo "[!] scripts/slhlb_sim missing: deploy the package first"; exit 1; fi
if ! grep -aq -- "--sync-every" scripts/slhlb_sim || ! grep -aq METRIC_BOUND_EXCHANGE scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-086 (decisions every step or bound table reduced): deploy and rebuild (make -B) first"; exit 1
fi
if ! grep -aq series-every scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-080 (no --series-every): deploy and rebuild first"; exit 1
fi
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }
N=$(( PPR * NUM_NODES ))

CSV="$OUT/runs.csv"
[ -f "$CSV" ] || echo "regime,exp,workload,mside,ppr,steps,variant,perturb_step,perturb_delta,perturb_mode,wall_time,final_linf,final_l2,shadow_linf_max,shadow_linf_rel,steps_fp32,amr_match,bound_rel,bound_holds,frames,placement" > "$CSV"

ref() {   # ref <workload> <mside> <steps>
    local W=$1 MS=$2 ST=$3 R="$OUT/ref_$1_$2_$3.bin"
    [ -f "$R" ] && return
    env SLHLB_FTZ=1 mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" -x SLHLB_FTZ ./scripts/slhlb_sim \
        --balancer baseline --blocks-per-side "$MS" --workload "$W" --steps "$ST" --seed 1000 \
        --ref-out "$R" --series-every "$K" < /dev/null > "${R%.bin}.log" 2>&1
    echo "[*] reference $W ${MS}x$MS $ST steps: $(metric METRIC_FINAL_REF "${R%.bin}.log") ($(metric METRIC_WALL_TIME "${R%.bin}.log") s)"
}

run() {   # run <exp> <workload> <mside> <steps> <variant> <args...>
    local E=$1 W=$2 MS=$3 ST=$4 V=$5; shift 5
    local log="$OUT/${E}_${W}_${MS}_${V}.log" R="$OUT/ref_${W}_${MS}_${ST}.bin"
    echo -n "[*] $E $W ${MS}x$MS $ST steps $V ... "
    env SLHLB_FTZ=1 mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" -x SLHLB_FTZ ./scripts/slhlb_sim \
        --balancer baseline "$@" --blocks-per-side "$MS" --workload "$W" --steps "$ST" --seed 1001 \
        --ref-in "$R" --series-every "$K" < /dev/null > "$log" 2>&1
    local rh h m=0 p
    rh=$(metric METRIC_AMR_HASH "${R%.bin}.log"); h=$(metric METRIC_AMR_HASH "$log")
    [ -n "$h" ] && [ "$h" = "$rh" ] && m=1
    p=$(grep -m1 "^METRIC_PERTURB:" "$log" | awk '{print $2","$3","$4}')
    echo "$(metric METRIC_WALL_TIME "$log") s, linf $(metric METRIC_FINAL_LINF_ERR "$log"), AMR=$m"
    echo "$REGIME,$E,$W,$MS,$PPR,$ST,$V,${p:-,,},$(metric METRIC_WALL_TIME "$log"),$(metric METRIC_FINAL_LINF_ERR "$log"),$(metric METRIC_FINAL_L2_ERR "$log"),$(metric METRIC_SHADOW_LINF_MAX "$log"),$(metric METRIC_SHADOW_LINF_REL "$log"),$(metric METRIC_APPROX_STEPS_FP32 "$log"),$m,$(metric METRIC_BOUND_REL "$log"),$(metric METRIC_BOUND_HOLDS "$log"),$(grep -c '^SERIES [0-9]* [0-9]' "$log"),$(metric METRIC_PLACEMENT "$log" | cut -d' ' -f1)" >> "$CSV"
}

F32="--carbon-fidelity fp32,fp32,fp32"
echo "[*] phase 10, regime '$REGIME', $N ranks, LONG=$LONG, frames every $K steps"

# ns12
ref navier 12 "$LONG"
run ns12 navier 12 "$LONG" fp32 $F32
run ns12 navier 12 "$LONG" full $F32 --placement speed --halo-compress q16
run ns12 navier 12 "$LONG" pu7-8 --perturb 8:1e-7:u
run ns12 navier 12 "$LONG" pu5-8 --perturb 8:1e-5:u
run ns12 navier 12 "$LONG" pr7-8 --perturb 8:1e-7:r
run ns12 navier 12 "$LONG" pu7-mid --perturb $((LONG / 2)):1e-7:u
rm -f "$OUT"/ref_navier_12_*.bin.series

# ns24
ref navier 24 $((LONG / 2))
run ns24 navier 24 $((LONG / 2)) fp32 $F32
run ns24 navier 24 $((LONG / 2)) pu7-8 --perturb 8:1e-7:u
rm -f "$OUT"/ref_navier_24_*.bin.series

# ctl: monotone workloads with the bound
for W in heat advdiff; do
    ref $W 12 "$LONG"
    run ctl $W 12 "$LONG" fp32-bound $F32 --bound
    run ctl $W 12 "$LONG" pu7-8 --perturb 8:1e-7:u
    rm -f "$OUT"/ref_${W}_12_*.bin.series
done

echo; column -s, -t < "$CSV" | cut -c1-200
TS=$(date +%Y%m%d_%H%M%S)
tar czf "phase10_${REGIME}_results_$TS.tar.gz" --exclude='*.bin' --exclude='*.series' -C "$SCRIPT_DIR/results" "phase10_$REGIME"
echo "[✓] Send back: $SCRIPT_DIR/phase10_${REGIME}_results_$TS.tar.gz"
