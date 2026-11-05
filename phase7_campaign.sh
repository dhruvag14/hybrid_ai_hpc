#!/usr/bin/env bash
# ==============================================================================
# Phase 7 (D-070): the paper's campaigns, one code version, FTZ on (D-069),
# fixed domain (12 x 12 blocks, the same problem at 8 and 16 ranks per node:
# strong scaling), 5 seeds, 120 steps.
#
#   e1   main comparison, heat + Navier, 8 and 16 per node:
#          fp64          FP64, even, no balancing (baseline)
#          diffusion     Cybenko diffusion
#          slhlb-mig     SL-HLB migration engine (D-061)
#          fp32          FP32 blocks everywhere (D-066 static)
#          fp32-speed    + speed placement (D-067)
#          full          + q16 halos between nodes (D-068)
#          full-elastic  full with carbon-elastic fidelity fp64/fp32/fp32
#                        (heat: + guaranteed bound, D-065)
#   e2   error bound, heat, 8 and 16 per node: FP32, elastic, FP32 + q16
#   e3   carbon vs accuracy, heat + Navier, 16 per node, speed placement:
#          fp64, fp32, el-32, el-32d, el-c, coarse (D-066)
#   e4   overheads and ablations, 16 per node (first 3 seeds): FTZ off vs on
#        (Navier FP64), bound off vs on (heat FP32), legacy vs block plan
#        model (migration only), calibration time (from the speed runs)
#   val  heat and Ghia validation (accuracy anchor)
#
# Usage (on the master):
#   ./phase7_campaign.sh fast all          # normal network: e1 e2 e3 e4 val
#   ./network_regime.sh slow               # (sudo on every node)
#   ./phase7_campaign.sh slow e1           # slow network: main comparison
#   ./network_regime.sh fast
# Optional 3rd / 4th argument: seeds (default 5), steps (default 120).
# Output: phase7_<regime>_results_<timestamp>.tar.gz (send it back).
# Time: fast all ~75-90 min, slow e1 ~40-50 min.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

REGIME=${1:-fast}
EXPS=${2:-all}
NSEED=${3:-5}
STEPS=${4:-120}
[ "$EXPS" = all ] && EXPS="e1,e2,e3,e4,val"
SEEDS=(1001 1002 1003 1004 1005 1006 1007 1008)
DOMAIN="--blocks-per-side 12"
OUT="$SCRIPT_DIR/results/phase7_$REGIME"
fresh_results_dir "$OUT"   # D-085: new binary -> fresh folder
if [ ! -x scripts/slhlb_sim ]; then echo "[!] scripts/slhlb_sim missing: deploy the package first"; exit 1; fi
has() { case ",$EXPS," in *",$1,"*) return 0 ;; esac; return 1; }
if ! grep -aq -- "--sync-every" scripts/slhlb_sim || ! grep -aq METRIC_BOUND_EXCHANGE scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-086 (decisions every step or bound table reduced): deploy and rebuild (make -B) first"; exit 1
fi
if ! grep -aq SLHLB_NOSWAP scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-078 (kernel without buffer swap): deploy and rebuild first"; exit 1
fi
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }

CSV="$OUT/runs.csv"
[ -f "$CSV" ] || echo "regime,exp,workload,ppr,variant,trial,seed,wall_time,compute_time,comm_time,cell_updates,migrations,energy_j,carbon_g,ci_mean,steps_clean,steps_mid,steps_dirty,steps_fp32,steps_coarse,halo_bytes,final_l2,final_linf,bound_rel,bound_holds,bound_valid,amr_match,placement,calibration_s,ftz,net_bw_mbps,net_lat_us" > "$CSV"

ref() {   # ref <workload> <ppr>: FP64 reference fields for this regime's runs
    local W=$1 PPR=$2 N=$(( $2 * NUM_NODES ))
    local R="$OUT/ref_${W}_${PPR}.bin"
    if [ ! -f "$R" ]; then
        mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim --balancer baseline $DOMAIN \
            --workload "$W" --steps "$STEPS" --seed 1000 --ref-out "$R" < /dev/null > "$OUT/ref_${W}_${PPR}.log" 2>&1
        echo "[*] reference $W @ $N ranks: $(metric METRIC_FINAL_REF "$OUT/ref_${W}_${PPR}.log")"
    fi
}

run() {   # run <exp> <workload> <ppr> <variant> <trial> <env> <args...>
    local E=$1 W=$2 PPR=$3 V=$4 T=$5 ENVS=$6; shift 6
    local N=$(( PPR * NUM_NODES )) SEED=${SEEDS[$((T - 1))]}
    local log="$OUT/${E}_${W}_${PPR}_${V}_$T.log" R="$OUT/ref_${W}_${PPR}.bin"
    echo -n "[*] $E $W @ $N ranks ($PPR/node) $V seed $SEED ... "
    # shellcheck disable=SC2086
    env SLHLB_FTZ=1 $ENVS mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" -x SLHLB_FTZ \
        ./scripts/slhlb_sim "$@" $DOMAIN --workload "$W" --steps "$STEPS" --seed "$SEED" --ref-in "$R" \
        < /dev/null > "$log" 2>&1
    local wt rh h m=0
    wt=$(metric METRIC_WALL_TIME "$log")
    rh=$(metric METRIC_AMR_HASH "$OUT/ref_${W}_${PPR}.log"); h=$(metric METRIC_AMR_HASH "$log")
    [ -n "$h" ] && [ "$h" = "$rh" ] && m=1
    echo "${wt:-FAIL}"
    echo "$REGIME,$E,$W,$PPR,$V,$T,$SEED,${wt:-},$(metric METRIC_COMPUTE_TIME "$log"),$(metric METRIC_COMM_TIME "$log"),$(metric METRIC_CELL_UPDATES "$log"),$(metric METRIC_MIGRATIONS "$log"),$(metric METRIC_REAL_RAPL_ENERGY_JOULES "$log"),$(metric METRIC_CARBON_GRAMS_RAPL "$log"),$(metric METRIC_CARBON_INTENSITY_MEAN "$log"),$(metric METRIC_CARBON_STEPS_CLEAN "$log"),$(metric METRIC_CARBON_STEPS_MID "$log"),$(metric METRIC_CARBON_STEPS_DIRTY "$log"),$(metric METRIC_APPROX_STEPS_FP32 "$log"),$(metric METRIC_APPROX_STEPS_COARSE "$log"),$(metric METRIC_HALO_BYTES "$log"),$(metric METRIC_FINAL_L2_ERR "$log"),$(metric METRIC_FINAL_LINF_ERR "$log"),$(metric METRIC_BOUND_REL "$log"),$(metric METRIC_BOUND_HOLDS "$log"),$(metric METRIC_BOUND_VALID "$log"),$m,$(metric METRIC_PLACEMENT "$log" | cut -d' ' -f1),$(metric METRIC_CALIBRATION_S "$log"),$(metric METRIC_FTZ "$log"),$(metric METRIC_NET_BANDWIDTH_MBPS "$log"),$(metric METRIC_NET_LATENCY_US "$log")" >> "$CSV"
}

echo "[*] phase 7, regime '$REGIME', experiments $EXPS, $NSEED seeds, $STEPS steps, $NUM_NODES nodes"
CF="--carbon-fidelity"

if has e1; then
    for W in heat navier; do
        BOUND=""; [ "$W" = heat ] && BOUND="--bound"
        for PPR in 8 16; do
            ref "$W" "$PPR"
            for t in $(seq 1 "$NSEED"); do
                run e1 "$W" "$PPR" fp64         $t "" --balancer baseline
                run e1 "$W" "$PPR" diffusion    $t "" --balancer diffusion
                run e1 "$W" "$PPR" slhlb-mig    $t "" --balancer proposed --ablation migonly
                run e1 "$W" "$PPR" fp32         $t "" --balancer baseline $CF fp32,fp32,fp32
                run e1 "$W" "$PPR" fp32-speed   $t "" --balancer baseline $CF fp32,fp32,fp32 --placement speed
                run e1 "$W" "$PPR" full         $t "" --balancer baseline $CF fp32,fp32,fp32 --placement speed --halo-compress q16
                run e1 "$W" "$PPR" full-elastic $t "" --balancer baseline $CF fp64,fp32,fp32 --placement speed --halo-compress q16 $BOUND
            done
        done
    done
fi

if has e2; then
    for PPR in 8 16; do
        ref heat "$PPR"
        for t in $(seq 1 "$NSEED"); do
            run e2 heat "$PPR" fp32-bound     $t "" --balancer baseline $CF fp32,fp32,fp32 --bound
            run e2 heat "$PPR" elastic-bound  $t "" --balancer baseline $CF fp64,fp32,fp32 --bound
            run e2 heat "$PPR" fp32q16-bound  $t "" --balancer baseline $CF fp32,fp32,fp32 --halo-compress q16 --bound
        done
    done
fi

if has e3; then
    for W in heat navier; do
        BOUND=""; [ "$W" = heat ] && BOUND="--bound"
        ref "$W" 16
        for t in $(seq 1 "$NSEED"); do
            run e3 "$W" 16 fp64   $t "" --balancer baseline --placement speed $BOUND
            run e3 "$W" 16 fp32   $t "" --balancer baseline --placement speed $CF fp32,fp32,fp32 $BOUND
            run e3 "$W" 16 el-32  $t "" --balancer baseline --placement speed $CF fp64,fp32,fp32 $BOUND
            run e3 "$W" 16 el-32d $t "" --balancer baseline --placement speed $CF fp64,fp64,fp32 $BOUND
            run e3 "$W" 16 el-c   $t "" --balancer baseline --placement speed $CF fp32,fp32,coarse
            run e3 "$W" 16 coarse $t "" --balancer baseline --placement speed $CF coarse,coarse,coarse
        done
    done
fi

if has e4; then
    N4=$(( NSEED < 3 ? NSEED : 3 ))
    for W in heat navier; do ref "$W" 16; done
    for t in $(seq 1 "$N4"); do
        run e4 navier 16 fp64-ftz     $t "SLHLB_FTZ=1" --balancer baseline
        run e4 navier 16 fp64-noftz   $t "SLHLB_FTZ=0" --balancer baseline
        run e4 heat   16 fp32-nobound $t "" --balancer baseline $CF fp32,fp32,fp32
        run e4 heat   16 fp32-bound   $t "" --balancer baseline $CF fp32,fp32,fp32 --bound
        for W in heat navier; do
            run e4 "$W" 16 mig-legacy $t "" --balancer proposed --ablation migonly --plan-model legacy
            run e4 "$W" 16 mig-blocks $t "" --balancer proposed --ablation migonly
        done
    done
fi

if has val; then
    for V in heat ghia; do
        echo -n "[*] validation $V ... "
        mpirun "${MPI_ARGS[@]}" -n 12 ./scripts/slhlb_sim --validate "$V" < /dev/null > "$OUT/val_$V.log" 2>&1
        grep -E "^METRIC_(HEAT_L2_REL_ERR|HEAT_MAX_ABS_ERR|GHIA_U_RMS_ERR|GHIA_V_RMS_ERR|GHIA_U_MAX_ERR|GHIA_V_MAX_ERR|FTZ):" "$OUT/val_$V.log" | tr '\n' ' '; echo
    done
fi

python3 scripts/phase7_tables.py "$OUT" | tee "$OUT/summary.txt"
TS=$(date +%Y%m%d_%H%M%S)
tar czf "phase7_${REGIME}_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" "phase7_$REGIME"
echo "[✓] Send back: $SCRIPT_DIR/phase7_${REGIME}_results_$TS.tar.gz"
