#!/usr/bin/env bash
# ==============================================================================
# AMReX comparison (D-077): the same uniform FTCS heat problem in AMReX 26.10
# and in slhlb_sim, same 3 nodes, same cells (24 x 24 boxes of 128^2 =
# 3072^2), same ranks per node (4, 8, 16).
#
#   amrex-fp64   AMReX, PRECISION=DOUBLE (MultiFab, ParallelFor, FillBoundary)
#   amrex-fp32   AMReX, PRECISION=FLOAT: the whole program in FP32, fixed at
#                compile time, no error bound
#   slhlb-fp64   slhlb_sim, no AMR (--max-level 0), FP64, even placement
#   slhlb-fp32   slhlb_sim, all blocks FP32 (run-time knob)
#   slhlb-full   slhlb_sim, FP32 + speed placement + q16 halos between nodes
#
# Usage (on the master, after ./amrex_setup.sh; inside tmux):
#   ./amrex_campaign.sh fast           # normal network, ~10 min
#   ./amrex_campaign.sh slow           # after network_regime.sh slow
# Optional 2nd / 3rd argument: trials (default 3), slhlb steps (default 300;
# AMReX runs 2x as many steps, since slhlb_sim does 2 substeps per step;
# throughput is cell updates / wall time either way).
# Output: amrex_<regime>_results_<timestamp>.tar.gz (send it back).
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

REGIME=${1:-fast}
NTRIAL=${2:-3}
STEPS=${3:-300}
MS=24; BC=128; NCELL=$((MS * BC))
SEEDS=(1001 1002 1003 1004 1005)
OUT="$SCRIPT_DIR/results/amrex_$REGIME"
BIN="$SCRIPT_DIR/amrex_bench/bin"
fresh_results_dir "$OUT"   # D-085: new binary -> fresh folder
for f in "$BIN/amrex_heat_fp64" "$BIN/amrex_heat_fp32" scripts/slhlb_sim; do
    [ -x "$f" ] || { echo "[!] $f missing: run ./amrex_setup.sh (and deploy) first"; exit 1; }
done
if ! grep -aq -- "--sync-every" scripts/slhlb_sim || ! grep -aq METRIC_BOUND_EXCHANGE scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-086 (decisions every step or bound table reduced): deploy and rebuild (make -B) first"; exit 1
fi
if ! grep -aq SLHLB_NOSWAP scripts/slhlb_sim; then
    echo "[!] scripts/slhlb_sim predates D-078 (kernel without buffer swap): deploy and rebuild first"; exit 1
fi
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }

CSV="$OUT/runs.csv"
[ -f "$CSV" ] || echo "regime,code,variant,ppr,trial,ncell,steps,wall_time,cell_updates,throughput,field_max,placement,net_bw_mbps,net_lat_us" > "$CSV"

run() {   # run <variant> <ppr> <trial>
    local V=$1 PPR=$2 T=$3 N=$(( $2 * NUM_NODES )) SEED=${SEEDS[$(($3 - 1))]}
    local log="$OUT/${V}_${PPR}_$T.log" code=${V%%-*}
    echo -n "[*] $V @ $N ranks ($PPR/node) trial $T ... "
    case $V in
        amrex-fp64|amrex-fp32)
            mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" "$BIN/amrex_heat_${V#amrex-}" \
                n_cell=$NCELL max_grid_size=$BC nsteps=$((2 * STEPS)) < /dev/null > "$log" 2>&1 ;;
        slhlb-*)
            local K=""
            case $V in
                slhlb-fp64) K="--balancer baseline" ;;
                slhlb-fp32) K="--balancer baseline --carbon-fidelity fp32,fp32,fp32" ;;
                slhlb-full) K="--balancer baseline --carbon-fidelity fp32,fp32,fp32 --placement speed --halo-compress q16" ;;
            esac
            env SLHLB_FTZ=1 mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" -x SLHLB_FTZ ./scripts/slhlb_sim \
                $K --blocks-per-side $MS --block-cells $BC --max-level 0 --workload heat --steps "$STEPS" --seed "$SEED" \
                < /dev/null > "$log" 2>&1 ;;
    esac
    local wt cu
    wt=$(metric METRIC_WALL_TIME "$log"); cu=$(metric METRIC_CELL_UPDATES "$log")
    echo "${wt:-FAIL} s"
    echo "$REGIME,$code,$V,$PPR,$T,$NCELL,$STEPS,${wt:-},${cu:-},$(metric METRIC_THROUGHPUT "$log"),$(metric METRIC_FIELD_MAX "$log"),$(metric METRIC_PLACEMENT "$log" | cut -d' ' -f1),$(metric METRIC_NET_BANDWIDTH_MBPS "$log"),$(metric METRIC_NET_LATENCY_US "$log")" >> "$CSV"
}

echo "[*] AMReX comparison, regime '$REGIME', $NTRIAL trials, ${NCELL}^2 cells, $NUM_NODES nodes"
for PPR in 4 8 16; do
    for t in $(seq 1 "$NTRIAL"); do
        for V in amrex-fp64 amrex-fp32 slhlb-fp64 slhlb-fp32 slhlb-full; do
            run "$V" "$PPR" "$t"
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
        g[(r["regime"], int(r["ppr"]), r["variant"])].append(float(r["cell_updates"]) / float(r["wall_time"]))
    except (ValueError, ZeroDivisionError):
        pass
print(f"{'regime':6} {'ppr':>3} {'variant':12} {'n':>2} {'Gcell/s':>8} {'vs amrex-fp64':>14}")
for (reg, ppr, v), th in sorted(g.items()):
    b = g.get((reg, ppr, "amrex-fp64"))
    print(f"{reg:6} {ppr:3d} {v:12} {len(th):2d} {mean(th) / 1e9:8.3f} {mean(th) / mean(b) if b else float('nan'):13.2f}x")
EOF
TS=$(date +%Y%m%d_%H%M%S)
tar czf "amrex_${REGIME}_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" "amrex_$REGIME"
echo "[✓] Send back: $SCRIPT_DIR/amrex_${REGIME}_results_$TS.tar.gz"
