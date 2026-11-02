#!/usr/bin/env bash
# ==============================================================================
# Phase 0 of the "fidelity as a resource" plan (D-059): two go / no-go checks.
#
#   1. Precision knob: FP32 vs FP64 speed and error of the simulator's own
#      stencils, against the coarsening knob, on every core of every node at
#      once (scripts/bench_precision, one copy per core, --bind-to core).
#   2. Core types: P-core vs E-core speed. 8 copies per node land on the
#      P-cores, 16 per node on P + E cores; each copy reports its core type.
#      Plus the simulator itself (baseline, fixed domain) at 8 and 16 ranks
#      per node: if E-cores were as fast, 16 per node would be ~2x faster.
#
# Usage (on the master, after deploying the package and running
# cluster_node_setup.sh on every node):   ./phase0_check.sh [TRIALS]
# Output: phase0_results_<timestamp>.tar.gz in this folder (send it back).
# Takes about 10-15 minutes. Nothing here needs sudo.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

TRIALS=${1:-3}
OUT="$SCRIPT_DIR/results/phase0"
rm -rf "$OUT" && mkdir -p "$OUT"
for b in scripts/bench_precision scripts/slhlb_sim; do
    if [ ! -x "$b" ]; then echo "[!] $b missing: run 'make all' (cluster_node_setup.sh) on every node first"; exit 1; fi
done

echo "[*] $NUM_NODES nodes: ${NODES[*]}"
lscpu > "$OUT/lscpu_master.txt" 2>&1
for f in /sys/devices/cpu_core/cpus /sys/devices/cpu_atom/cpus; do echo "$f: $(cat $f 2>/dev/null)"; done | tee "$OUT/core_types_master.txt"

# ---------------------------------------------------------------- check 1+2a
HDR=$(./scripts/bench_precision --header)
for PPR in 8 16; do
    N=$(( PPR * NUM_NODES ))
    for t in $(seq 1 "$TRIALS"); do
        echo "[*] precision benchmark: $PPR per node ($N copies), trial $t"
        mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" --report-bindings \
            ./scripts/bench_precision --steps 20 2>>"$OUT/bindings_ppr$PPR.txt" \
            | sed "s/^/$PPR,$t,/" >> "$OUT/bench_raw.csv"
    done
done
{ echo "ppr,trial,$HDR"; cat "$OUT/bench_raw.csv"; } > "$OUT/bench.csv"
rm -f "$OUT/bench_raw.csv"

# ---------------------------------------------------------------- check 2b
# Simulator, no balancing, same fixed domain at both rank counts (12x12
# blocks of 128^2, one AMR level), so only the cores differ.
echo "workload,ppr,ranks,trial,wall_time,avg_cpu_util" > "$OUT/sim.csv"
for W in heat navier; do
    for PPR in 8 16; do
        N=$(( PPR * NUM_NODES ))
        for t in $(seq 1 "$TRIALS"); do
            echo -n "[*] simulator baseline $W @ $N ranks ($PPR per node), trial $t ... "
            mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/slhlb_sim --balancer baseline \
                --workload "$W" --steps 60 --seed $((1000 + t)) --blocks-per-side 12 --block-cells 128 --max-level 1 \
                < /dev/null > "$OUT/sim_${W}_${PPR}_$t.log" 2>&1
            wt=$(grep -m1 "^METRIC_WALL_TIME:" "$OUT/sim_${W}_${PPR}_$t.log" | awk '{print $2}')
            cu=$(grep -m1 "^METRIC_AVG_CPU_UTIL:" "$OUT/sim_${W}_${PPR}_$t.log" | awk '{print $2}' | tr -d '%')
            echo "${wt:-FAIL}"
            echo "$W,$PPR,$N,$t,${wt:-},${cu:-}" >> "$OUT/sim.csv"
        done
    done
done

python3 scripts/phase0_summary.py "$OUT" | tee "$OUT/summary.txt"

TS=$(date +%Y%m%d_%H%M%S)
tar czf "phase0_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" phase0
echo "[✓] Send back: $SCRIPT_DIR/phase0_results_$TS.tar.gz"
