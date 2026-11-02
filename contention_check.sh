#!/usr/bin/env bash
# ==============================================================================
# Memory-contention check (D-061 diagnosis): FP64 / FP32 time per cell of the
# simulator's stencils when 1, 2, 4, 8 and 16 copies run at once on every node
# (scripts/bench_precision, one copy per core, --bind-to core; 8 = all
# P-cores, 16 = P + E). If the time per cell rises with the number of copies
# on the same core type, the kernels are memory-bound and balancing that makes
# more ranks compute at the same time gains less than a per-rank model says.
#
# Usage (on the master, after cluster_node_setup.sh on every node):
#   ./contention_check.sh [TRIALS]
# Output: contention_results_<timestamp>.tar.gz (send it back). ~5 minutes.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

TRIALS=${1:-3}
OUT="$SCRIPT_DIR/results/contention"
rm -rf "$OUT" && mkdir -p "$OUT"
if [ ! -x scripts/bench_precision ]; then echo "[!] scripts/bench_precision missing: run cluster_node_setup.sh on every node first"; exit 1; fi

HDR=$(./scripts/bench_precision --header)
echo "ppr,trial,$HDR" > "$OUT/bench.csv"
for PPR in 1 2 4 8 16; do
    N=$(( PPR * NUM_NODES ))
    for t in $(seq 1 "$TRIALS"); do
        echo "[*] $PPR copies per node ($N in all), trial $t"
        mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" ./scripts/bench_precision --steps 10 --blocks 1 \
            --sizes 128,256,512 2>/dev/null | sed "s/^/$PPR,$t,/" >> "$OUT/bench.csv"
    done
done

python3 - "$OUT/bench.csv" <<'EOF' | tee "$OUT/summary.txt"
import csv, sys
from collections import defaultdict
from statistics import median
g = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    g[(r["workload"], int(r["n"]), r["core_type"], int(r["ppr"]))].append(r)
print("FP64 / FP32 ns per cell (median over copies), by copies per node")
for wl in ("heat", "navier"):
    for n in (128, 256, 512):
        for ct in ("P", "E", "uniform"):
            row = [(p, g[(wl, n, ct, p)]) for p in (1, 2, 4, 8, 16) if g.get((wl, n, ct, p))]
            if not row:
                continue
            cells = "  ".join(f"{p:2d}: {median(float(x['t64_cell_ns']) for x in rs):6.2f} / {median(float(x['t32_cell_ns']) for x in rs):5.2f}"
                              for p, rs in row)
            print(f"{wl:6s} n={n:3d} {ct:7s} {cells}")
EOF

TS=$(date +%Y%m%d_%H%M%S)
tar czf "contention_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" contention
echo "[✓] Send back: $SCRIPT_DIR/contention_results_$TS.tar.gz"
