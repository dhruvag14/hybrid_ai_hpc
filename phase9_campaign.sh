#!/usr/bin/env bash
# ==============================================================================
# Phase 9 (D-075): extension campaigns for the paper, same 3 nodes, FTZ on.
#
#   x1   strong scaling: 24 x 24 blocks (4x the phase 7 domain), STEPS steps,
#        heat / navier / advdiff at 4, 8 and 16 ranks per node
#   x2   weak scaling: ~12 blocks per rank (12x12 @ 4/node, 17x17 @ 8/node,
#        24x24 @ 16/node), same workloads and variants
#          fp64          FP64, even placement, no balancing (baseline)
#          fp32          static FP32 everywhere, no bound (the plain
#                        mixed-precision baseline)
#          full          FP32 + speed placement + q16 halos between nodes
#          full-elastic  full with carbon-elastic fidelity fp64/fp32/fp32
#                        (+ guaranteed bound for heat / advdiff)
#   x3   certified operation (D-074), 24 x 24, 16/node, heat + advdiff:
#        fp64, full + bound, full + --tolerance 1e-2 / 1e-3 / 1e-4 / 1e-5
#   x3b  as x3 without q16 halos: the tolerance governs FP32 only, so no
#        fixed compression floor (D-076); adds eps 3e-4 and 1e-6
#   x4   advection-diffusion main comparison and bound check at the phase 7
#        configuration (12 x 12, 120 steps, 8 and 16/node, 5 seeds); heat
#        bound re-run (corrected gamma, per-face q16 error, D-073)
#   val  advection-diffusion grid convergence (64^2 .. 512^2), heat, Ghia
#   x5   larger domain (D-081): 48 x 48 blocks (6144^2 base cells), STEPS steps,
#        8 and 16 ranks per node, same workloads and variants as x1
#   x6   long runs (D-081): 24 x 24 blocks, 16 ranks per node, LONG steps
#        (environment variable, default 4 x STEPS = 1200)
#   (x5, x6 are not part of "all": ./phase9_campaign.sh fast x5,x6, ~1 h)
#
# Usage (on the master, normal network):
#   tmux new -s p9
#   ./phase9_campaign.sh fast all          # everything, ~2-2.5 h
#   ./phase9_campaign.sh fast x3,x4,val    # the short ones first, ~25 min
# Optional 3rd / 4th argument: seeds for x1-x3 (default 3), steps for x1-x3
# (default 300).
# Output: phase9_<regime>_results_<timestamp>.tar.gz (send it back).
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

REGIME=${1:-fast}
EXPS=${2:-all}
NSEED=${3:-3}
STEPS=${4:-300}
[ "$EXPS" = all ] && EXPS="x4,val,x3,x3b,x2,x1"
SEEDS=(1001 1002 1003 1004 1005 1006 1007 1008)
OUT="$SCRIPT_DIR/results/phase9_$REGIME"
fresh_results_dir "$OUT"   # D-085: new binary -> fresh folder
if [ ! -x scripts/slhlb_sim ]; then echo "[!] scripts/slhlb_sim missing: deploy the package first"; exit 1; fi
if ! grep -aq -- "--sync-every" scripts/slhlb_sim || ! grep -aq METRIC_BOUND_EXCHANGE scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-086 (decisions every step or bound table reduced): deploy and rebuild (make -B) first"; exit 1
fi
if ! grep -aq advdiff scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-072 (no advdiff): rebuild with make"; exit 1
fi
if ! grep -aq SLHLB_NOSWAP scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-078 (kernel without buffer swap): deploy and rebuild first"; exit 1
fi
has() { case ",$EXPS," in *",$1,"*) return 0 ;; esac; return 1; }
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }

CSV="$OUT/runs.csv"
[ -f "$CSV" ] || echo "regime,exp,workload,ppr,variant,trial,seed,mside,steps,wall_time,compute_time,comm_time,cell_updates,migrations,energy_j,carbon_g,steps_fp32,halo_bytes,final_l2,final_linf,bound_rel,bound_holds,bound_valid,amr_match,placement,tol,tol_met,tol_bound_m0,tol_fp32_on,ftz,net_bw_mbps,net_lat_us" > "$CSV"

ref() {   # ref <workload> <ppr> <mside> <steps>: FP64 reference fields
    local W=$1 PPR=$2 MS=$3 ST=$4 N=$(( $2 * NUM_NODES ))
    local R="$OUT/ref_${W}_${PPR}_${MS}_${ST}.bin"
    if [ ! -f "$R" ]; then
        env SLHLB_FTZ=1 mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" -x SLHLB_FTZ ./scripts/slhlb_sim \
            --balancer baseline --blocks-per-side "$MS" --workload "$W" --steps "$ST" --seed 1000 --ref-out "$R" \
            < /dev/null > "${R%.bin}.log" 2>&1
        echo "[*] reference $W @ $N ranks, ${MS}x$MS, $ST steps: $(metric METRIC_FINAL_REF "${R%.bin}.log") ($(metric METRIC_WALL_TIME "${R%.bin}.log") s)"
    fi
}

run() {   # run <exp> <workload> <ppr> <mside> <steps> <variant> <trial> <args...>
    local E=$1 W=$2 PPR=$3 MS=$4 ST=$5 V=$6 T=$7; shift 7
    local N=$(( PPR * NUM_NODES )) SEED=${SEEDS[$((T - 1))]}
    local log="$OUT/${E}_${W}_${PPR}_${MS}_${V}_$T.log" R="$OUT/ref_${W}_${PPR}_${MS}_${ST}.bin"
    echo -n "[*] $E $W @ $N ranks ($PPR/node) ${MS}x$MS $V seed $SEED ... "
    env SLHLB_FTZ=1 mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" -x SLHLB_FTZ \
        ./scripts/slhlb_sim "$@" --blocks-per-side "$MS" --workload "$W" --steps "$ST" --seed "$SEED" --ref-in "$R" \
        < /dev/null > "$log" 2>&1
    local wt rh h m=0 tol
    wt=$(metric METRIC_WALL_TIME "$log")
    rh=$(metric METRIC_AMR_HASH "${R%.bin}.log"); h=$(metric METRIC_AMR_HASH "$log")
    [ -n "$h" ] && [ "$h" = "$rh" ] && m=1
    tol=$(metric METRIC_TOLERANCE "$log")
    echo "${wt:-FAIL}${tol:+ (tol $tol met $(metric METRIC_TOL_MET "$log"))}"
    echo "$REGIME,$E,$W,$PPR,$V,$T,$SEED,$MS,$ST,${wt:-},$(metric METRIC_COMPUTE_TIME "$log"),$(metric METRIC_COMM_TIME "$log"),$(metric METRIC_CELL_UPDATES "$log"),$(metric METRIC_MIGRATIONS "$log"),$(metric METRIC_REAL_RAPL_ENERGY_JOULES "$log"),$(metric METRIC_CARBON_GRAMS_RAPL "$log"),$(metric METRIC_APPROX_STEPS_FP32 "$log"),$(metric METRIC_HALO_BYTES "$log"),$(metric METRIC_FINAL_L2_ERR "$log"),$(metric METRIC_FINAL_LINF_ERR "$log"),$(metric METRIC_BOUND_REL "$log"),$(metric METRIC_BOUND_HOLDS "$log"),$(metric METRIC_BOUND_VALID "$log"),$m,$(metric METRIC_PLACEMENT "$log" | cut -d' ' -f1),${tol:-},$(metric METRIC_TOL_MET "$log"),$(metric METRIC_TOL_BOUND_REL_M0 "$log"),$(metric METRIC_TOL_FP32_ON_STEP "$log"),$(metric METRIC_FTZ "$log"),$(metric METRIC_NET_BANDWIDTH_MBPS "$log"),$(metric METRIC_NET_LATENCY_US "$log")" >> "$CSV"
}

echo "[*] phase 9, regime '$REGIME', experiments $EXPS, $NSEED seeds, $STEPS steps, $NUM_NODES nodes"
CF="--carbon-fidelity"
FULL="--balancer baseline $CF fp32,fp32,fp32 --placement speed --halo-compress q16"

scaling() {   # scaling <exp> <workload> <ppr> <mside>
    local E=$1 W=$2 PPR=$3 MS=$4 BOUND=""
    [ "$W" != navier ] && BOUND="--bound"
    ref "$W" "$PPR" "$MS" "$STEPS"
    for t in $(seq 1 "$NSEED"); do
        run "$E" "$W" "$PPR" "$MS" "$STEPS" fp64         $t --balancer baseline
        run "$E" "$W" "$PPR" "$MS" "$STEPS" fp32         $t --balancer baseline $CF fp32,fp32,fp32
        run "$E" "$W" "$PPR" "$MS" "$STEPS" full         $t $FULL
        run "$E" "$W" "$PPR" "$MS" "$STEPS" full-elastic $t --balancer baseline $CF fp64,fp32,fp32 --placement speed --halo-compress q16 $BOUND
    done
}

if has x4; then
    for W in advdiff heat; do
        for PPR in 8 16; do
            ref "$W" "$PPR" 12 120
            for t in $(seq 1 "${N4:-5}"); do
                if [ "$W" = advdiff ]; then
                    run x4 "$W" "$PPR" 12 120 fp64         $t --balancer baseline
                    run x4 "$W" "$PPR" 12 120 diffusion    $t --balancer diffusion
                    run x4 "$W" "$PPR" 12 120 slhlb-mig    $t --balancer proposed --ablation migonly
                    run x4 "$W" "$PPR" 12 120 fp32         $t --balancer baseline $CF fp32,fp32,fp32
                    run x4 "$W" "$PPR" 12 120 fp32-speed   $t --balancer baseline $CF fp32,fp32,fp32 --placement speed
                    run x4 "$W" "$PPR" 12 120 full         $t $FULL
                    run x4 "$W" "$PPR" 12 120 full-elastic $t --balancer baseline $CF fp64,fp32,fp32 --placement speed --halo-compress q16 --bound
                fi
                run x4 "$W" "$PPR" 12 120 fp32-bound    $t --balancer baseline $CF fp32,fp32,fp32 --bound
                run x4 "$W" "$PPR" 12 120 fp32q16-bound $t --balancer baseline $CF fp32,fp32,fp32 --halo-compress q16 --bound
            done
        done
    done
fi

if has val; then
    for n in 16 32 64 128; do
        echo -n "[*] validation advdiff $((4 * n))^2 ... "
        mpirun "${MPI_ARGS[@]}" -n 12 ./scripts/slhlb_sim --validate advdiff --blocks-per-side 4 --block-cells "$n" < /dev/null > "$OUT/val_advdiff_$n.log" 2>&1
        grep -E "^METRIC_(GRID|STEPS|ADVDIFF_L2_REL_ERR|ADVDIFF_MAX_ABS_ERR):" "$OUT/val_advdiff_$n.log" | tr '\n' ' '; echo
    done
    for V in heat ghia; do
        echo -n "[*] validation $V ... "
        mpirun "${MPI_ARGS[@]}" -n 12 ./scripts/slhlb_sim --validate "$V" < /dev/null > "$OUT/val_$V.log" 2>&1
        grep -E "^METRIC_(HEAT_L2_REL_ERR|HEAT_MAX_ABS_ERR|GHIA_U_RMS_ERR|GHIA_V_RMS_ERR):" "$OUT/val_$V.log" | tr '\n' ' '; echo
    done
fi

if has x3; then
    for W in heat advdiff; do
        ref "$W" 16 24 "$STEPS"
        for t in $(seq 1 "$NSEED"); do
            run x3 "$W" 16 24 "$STEPS" fp64       $t --balancer baseline
            run x3 "$W" 16 24 "$STEPS" full-bound $t $FULL --bound
            for e in 1e-2 1e-3 1e-4 1e-5; do
                run x3 "$W" 16 24 "$STEPS" "tol-$e" $t $FULL --tolerance "$e"
            done
        done
    done
fi

if has x3b; then   # certified operation on FP32 alone (no q16 floor), D-076
    for W in heat advdiff; do
        ref "$W" 16 24 "$STEPS"
        for t in $(seq 1 "$NSEED"); do
            run x3b "$W" 16 24 "$STEPS" fp64       $t --balancer baseline
            run x3b "$W" 16 24 "$STEPS" full-bound $t --balancer baseline $CF fp32,fp32,fp32 --placement speed --bound
            for e in 1e-2 1e-3 3e-4 1e-4 1e-5 1e-6; do
                run x3b "$W" 16 24 "$STEPS" "tol-$e" $t --balancer baseline $CF fp32,fp32,fp32 --placement speed --tolerance "$e"
            done
        done
    done
fi

if has x2; then
    for W in heat advdiff navier; do
        scaling x2 "$W" 4 12
        scaling x2 "$W" 8 17
        scaling x2 "$W" 16 24
    done
fi

if has x5; then   # larger domain (D-081): 48x48 blocks (4x x1, 16x phase 7); 8 and 16/node only
    for W in heat advdiff navier; do       # (4/node would need 192 blocks per rank, limit 96)
        for PPR in 16 8; do scaling x5 "$W" "$PPR" 48; done
    done
fi

if has x6; then   # long runs (D-081): 24x24 blocks, LONG steps (default 4x STEPS), 16/node
    SAVE=$STEPS; STEPS=${LONG:-$((4 * SAVE))}
    for W in heat advdiff navier; do scaling x6 "$W" 16 24; done
    STEPS=$SAVE
fi

if has x1; then
    for W in heat advdiff navier; do
        for PPR in 16 8 4; do scaling x1 "$W" "$PPR" 24; done
    done
fi

python3 scripts/phase9_tables.py "$OUT" | tee "$OUT/summary.txt"
TS=$(date +%Y%m%d_%H%M%S)
tar czf "phase9_${REGIME}_results_$TS.tar.gz" --exclude="*.bin" -C "$SCRIPT_DIR/results" "phase9_$REGIME"
echo "[✓] Send back: $SCRIPT_DIR/phase9_${REGIME}_results_$TS.tar.gz"
