#!/usr/bin/env bash
# ==============================================================================
# Charm++ comparison (D-082): does an established load balancer get more out
# of the E-cores than our speed placement? The same uniform FTCS heat problem
# in Charm++ v8.1.0 (blocks = migratable chares) and in slhlb_sim, same 3
# nodes, same cells (MS x MS blocks of 128^2), 8 and 16 ranks per node
# (16 = P-cores and E-cores).
#
#   charm-fp64     Charm++, default block map, no load balancing
#   charm-greedy0  Charm++, +balancer GreedyLB at AtSync every LBP steps,
#                  PEs assumed equal (Charm++ default)
#   charm-greedy   same, rate-aware (+LBTestPESpeed: object loads scaled by
#                  each PE's measured speed)
#   charm-refine   Charm++, +balancer RefineLB, rate-aware
#   charm-fp32     Charm++, compiled in FP32, no load balancing, no bound
#   charm-metis    Charm++, +balancer MetisLB: graph partition of the measured
#                  communication graph (+LBCommOn), rate-aware        [set comm]
#   charm-recbip   Charm++, +balancer RecBipartLB: recursive bisection of the
#                  communication graph (+LBCommOn), rate-aware        [set comm]
#   slhlb-fp64     slhlb_sim, no AMR (--max-level 0), FP64, even placement
#   slhlb-speed    slhlb_sim, FP64, speed placement
#   slhlb-full     slhlb_sim, FP32 + speed placement + q16 halos
#   slhlb-*-ns     the same with SLHLB_SYNC_EVERY=1000: the per-step global
#                  collectives skipped (D-084 diagnosis)           [set sync]
#
# Usage (on the master, after ./charm_setup.sh; inside tmux):
#   ./charm_campaign.sh fast           # normal network, ~30 min
#   ./charm_campaign.sh slow           # after network_regime.sh slow
#   ./charm_campaign.sh fast 3 300 comm   # D-083: communication-aware
#        balancers (charm-fp64, charm-metis, charm-recbip, slhlb-speed), ~12 min
#   ./charm_campaign.sh fast 3 300 sync   # D-084: cost of our per-step
#        collectives (slhlb-* with and without them, charm-fp64), ~12 min
# Optional 2nd / 3rd / 4th argument: trials (default 3), slhlb steps (default 300;
# Charm++ runs 2x as many steps, since slhlb_sim does 2 substeps per step;
# throughput is cell updates / wall time either way), variant set (base, comm, sync).
# Output: charm_<regime>[_comm|_sync]_results_<timestamp>.tar.gz (send it back).
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

REGIME=${1:-fast}
NTRIAL=${2:-3}
STEPS=${3:-300}
SET=${4:-base}
BC=128
LBP=${LBP:-100}          # Charm++ AtSync period in (Charm++) steps
SEEDS=(1001 1002 1003 1004 1005)
case $SET in
    base) NAME="charm_$REGIME"; VARIANTS="charm-fp64 charm-greedy0 charm-greedy charm-refine charm-fp32 slhlb-fp64 slhlb-speed slhlb-full" ;;
    comm) NAME="charm_${REGIME}_comm"; VARIANTS="charm-fp64 charm-metis charm-recbip slhlb-speed" ;;
    sync) NAME="charm_${REGIME}_sync"; VARIANTS="charm-fp64 slhlb-fp64 slhlb-fp64-ns slhlb-speed slhlb-speed-ns slhlb-full slhlb-full-ns" ;;
    *) echo "[!] unknown variant set '$SET' (base, comm or sync)"; exit 1 ;;
esac
OUT="$SCRIPT_DIR/results/$NAME"
BIN="$SCRIPT_DIR/charm_bench/bin"
fresh_results_dir "$OUT"   # D-085: new binary -> fresh folder
for f in "$BIN/charm_heat_fp64" "$BIN/charm_heat_fp32" scripts/slhlb_sim; do
    [ -x "$f" ] || { echo "[!] $f missing: run ./charm_setup.sh (and deploy) first"; exit 1; }
done
if [ "$SET" = comm ] && ! grep -aq RecBipartLB "$BIN/charm_heat_fp64"; then
    echo "[!] $BIN/charm_heat_fp64 lacks MetisLB/RecBipartLB: deploy and re-run ./charm_setup.sh"; exit 1
fi
if [ "$SET" = sync ] && ! grep -aq SLHLB_SYNC_EVERY scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-084: deploy and rebuild (make -B) first"; exit 1
fi
if ! grep -aq -- "--sync-every" scripts/slhlb_sim || ! grep -aq METRIC_BOUND_EXCHANGE scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-086 (decisions every step or bound table reduced): deploy and rebuild (make -B) first"; exit 1
fi
if ! grep -aq series-every scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-080: deploy and rebuild first"; exit 1
fi
metric() { grep -m1 "^$1:" "$2" | cut -d' ' -f2-; }
metric1() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }

CSV="$OUT/runs.csv"
[ -f "$CSV" ] || echo "regime,code,variant,ppr,trial,mside,ncell,steps,wall_time,cell_updates,throughput,field_max,field_sum,placement,minmax_blocks,ecore_blocks,net_bw_mbps,net_lat_us" > "$CSV"

run() {   # run <variant> <ppr> <mside> <trial>
    local V=$1 PPR=$2 MS=$3 T=$4 N=$(( $2 * NUM_NODES )) SEED=${SEEDS[$(($4 - 1))]}
    local NCELL=$(( $3 * BC )) log="$OUT/${V}_${PPR}_${3}_$T.log" code=${V%%-*}
    echo -n "[*] $V ${MS}x${MS} @ $N ranks ($PPR/node) trial $T ... "
    case $V in
        charm-*)
            local ex=charm_heat_fp64 lbp=0 lb=()
            case $V in
                charm-greedy0) lbp=$LBP; lb=(+balancer GreedyLB) ;;
                charm-greedy) lbp=$LBP; lb=(+balancer GreedyLB +LBTestPESpeed) ;;
                charm-refine) lbp=$LBP; lb=(+balancer RefineLB +LBTestPESpeed) ;;
                charm-metis)  lbp=$LBP; lb=(+balancer MetisLB +LBCommOn +LBTestPESpeed) ;;
                charm-recbip) lbp=$LBP; lb=(+balancer RecBipartLB +LBCommOn +LBTestPESpeed) ;;
                charm-fp32)   ex=charm_heat_fp32 ;;
            esac
            mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" "$BIN/$ex" \
                $NCELL $BC $((2 * STEPS)) 10 $lbp 0.2 "${lb[@]}" < /dev/null > "$log" 2>&1 ;;
        slhlb-*)
            # D-087: the binary's default K (8) unless set: -ns = no per-step
            # collectives (1000); the sync set's comparison runs = K 1 (D-084)
            local K="" SE=""
            case $V in *-ns) SE=1000 ;; *) [ "$SET" = sync ] && SE=1 ;; esac
            case ${V%-ns} in
                slhlb-fp64)  K="--balancer baseline" ;;
                slhlb-speed) K="--balancer baseline --placement speed" ;;
                slhlb-full)  K="--balancer baseline --carbon-fidelity fp32,fp32,fp32 --placement speed --halo-compress q16" ;;
            esac
            env SLHLB_FTZ=1 ${SE:+SLHLB_SYNC_EVERY=$SE} mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" -x SLHLB_FTZ ${SE:+-x SLHLB_SYNC_EVERY} ./scripts/slhlb_sim \
                $K --blocks-per-side $MS --block-cells $BC --max-level 0 --workload heat --steps "$STEPS" --seed "$SEED" \
                < /dev/null > "$log" 2>&1 ;;
    esac
    local wt cu
    wt=$(metric1 METRIC_WALL_TIME "$log"); cu=$(metric1 METRIC_CELL_UPDATES "$log")
    echo "${wt:-FAIL} s"
    echo "$REGIME,$code,$V,$PPR,$T,$MS,$NCELL,$STEPS,${wt:-},${cu:-},$(metric1 METRIC_THROUGHPUT "$log"),$(metric1 METRIC_FIELD_MAX "$log"),$(metric1 METRIC_FIELD_SUM "$log"),$(metric1 METRIC_PLACEMENT "$log"),\"$(metric METRIC_PLACEMENT_MINMAX "$log")\",\"$(metric METRIC_ECORE_BLOCKS "$log")\",$(metric1 METRIC_NET_BANDWIDTH_MBPS "$log"),$(metric1 METRIC_NET_LATENCY_US "$log")" >> "$CSV"
}

echo "[*] Charm++ comparison ($SET), regime '$REGIME', $NTRIAL trials, $NUM_NODES nodes, LB period $LBP"
for MS in 24 48; do
    for PPR in 8 16; do
        for t in $(seq 1 "$NTRIAL"); do
            for V in $VARIANTS; do
                run "$V" "$PPR" "$MS" "$t"
            done
        done
    done
done

python3 - "$CSV" <<'EOF' | tee "$OUT/summary.txt"
import csv, sys
from collections import defaultdict
from statistics import mean
g = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    try:
        g[(r["regime"], int(r["mside"]), int(r["ppr"]), r["variant"])].append(float(r["cell_updates"]) / float(r["wall_time"]))
    except (ValueError, ZeroDivisionError):
        pass
print(f"{'regime':6} {'ms':>3} {'ppr':>3} {'variant':13} {'n':>2} {'Gcell/s':>8} {'vs charm-fp64':>14}")
for (reg, ms, ppr, v), th in sorted(g.items()):
    b = g.get((reg, ms, ppr, "charm-fp64"))
    print(f"{reg:6} {ms:3d} {ppr:3d} {v:13} {len(th):2d} {mean(th) / 1e9:8.3f} {mean(th) / mean(b) if b else float('nan'):13.2f}x")
EOF
TS=$(date +%Y%m%d_%H%M%S)
tar czf "${NAME}_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" "$NAME"
echo "[✓] Send back: $SCRIPT_DIR/${NAME}_results_$TS.tar.gz"
