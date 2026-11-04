#!/usr/bin/env bash
# ==============================================================================
# Anomaly check (D-068): why q16 halos with FP64 blocks make Navier at 16
# ranks per node ~1.6x slower. In phase 6 two E-core ranks of worker 1 (26,
# 27) ran their kernels ~2x slower per cell with q16, on the same cells.
# Suspected: denormal numbers. This run settles it:
#   off          no compression
#   off-ftz      no compression, denormals flushed in hardware (SLHLB_FTZ=1)
#   q16          q16 halos (zero snap on, as deployed)
#   q16-ftz      q16 halos, denormals flushed in hardware
#   q16-nosnap   q16 halos without the zero snap (SLHLB_HALO_NOSNAP=1)
#   fp32         FP32 halos
# Every run counts denormals per block every 8 steps (SLHLB_DENORM_SAMPLE=1)
# and prints a per-block table (kernel ns per cell, denormals in the interior
# and in the ghosts). If q16-ftz is as fast as off-ftz, denormals are the cause.
#
# Usage (on the master, normal network):  ./anomaly_check.sh [TRIALS] [STEPS]
# Output: anomaly_results_<timestamp>.tar.gz. About 5-8 minutes. No sudo.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

TRIALS=${1:-2}
STEPS=${2:-120}
OUT="$SCRIPT_DIR/results/anomaly"
rm -rf "$OUT" && mkdir -p "$OUT"
PPR=16; N=$(( PPR * NUM_NODES ))

VARIANTS=(
    "off||"
    "off-ftz||SLHLB_FTZ=1"
    "q16|--halo-compress q16|"
    "q16-ftz|--halo-compress q16|SLHLB_FTZ=1"
    "q16-nosnap|--halo-compress q16|SLHLB_HALO_NOSNAP=1"
    "fp32|--halo-compress fp32|"
)
metric() { grep -m1 "^$1:" "$2" | awk '{print $2}'; }

echo "variant,trial,wall_time,compute_time,comm_time,denormals_final,ftz,nosnap" > "$OUT/runs.csv"
for t in $(seq 1 "$TRIALS"); do
    for V in "${VARIANTS[@]}"; do
        IFS='|' read -r name args envs <<< "$V"
        log="$OUT/navier_${PPR}_${name}_$t.log"
        echo -n "[*] navier @ $N ranks $name trial $t ... "
        # shellcheck disable=SC2086
        env SLHLB_DENORM_SAMPLE=1 $envs mpirun "${MPI_ARGS[@]}" --map-by ppr:$PPR:node -n "$N" \
            -x SLHLB_DENORM_SAMPLE -x SLHLB_FTZ -x SLHLB_HALO_NOSNAP \
            ./scripts/slhlb_sim --balancer baseline $args --workload navier --steps "$STEPS" --seed $((1000 + t)) \
            < /dev/null > "$log" 2>&1
        wt=$(metric METRIC_WALL_TIME "$log")
        echo "${wt:-FAIL}  ftz $(metric METRIC_FTZ "$log")  denormals $(metric METRIC_DENORMALS_FINAL "$log")"
        echo "$name,$t,${wt:-},$(metric METRIC_COMPUTE_TIME "$log"),$(metric METRIC_COMM_TIME "$log"),$(metric METRIC_DENORMALS_FINAL "$log"),$(metric METRIC_FTZ "$log"),$(metric METRIC_HALO_NOSNAP "$log")" >> "$OUT/runs.csv"
    done
done

python3 - "$OUT" <<'EOF' | tee "$OUT/summary.txt"
import csv, glob, re, sys
from collections import defaultdict
from statistics import mean
out = sys.argv[1]
rows = list(csv.DictReader(open(out + "/runs.csv")))
order = ["off", "off-ftz", "q16", "q16-ftz", "q16-nosnap", "fp32"]
base = mean(float(r["wall_time"]) for r in rows if r["variant"] == "off" and r["wall_time"])
print(f"{'variant':11s} {'wall s':>7s} {'vs off':>6s} {'compute':>8s} {'comm':>7s} {'denormals end':>13s} | ns/cell of ranks 24-31 (E-cores of worker 1)")
for v in order:
    rs = [r for r in rows if r["variant"] == v and r["wall_time"]]
    if not rs:
        continue
    w = mean(float(r["wall_time"]) for r in rs)
    rk = defaultdict(list)
    for f in glob.glob(f"{out}/navier_16_{v}_*.log"):
        for line in open(f):
            if line.startswith("RANKTAB ") and not line.startswith("RANKTAB rank"):
                a = line.split()
                rk[int(a[1])].append(float(a[15]))
    e = " ".join(f"{r}:{mean(rk[r]):.0f}" for r in range(24, 32) if r in rk)
    print(f"{v:11s} {w:7.3f} {base / w:5.2f}x {mean(float(r['compute_time']) for r in rs):8.1f} {mean(float(r['comm_time']) for r in rs):7.1f}"
          f" {mean(float(r['denormals_final'] or 0) for r in rs):13.0f} | {e}")
print("\nSlowest blocks per variant (trial 1): rank, block, n, kernel ns/cell, most denormals sampled interior / ghosts")
for v in order:
    f = f"{out}/navier_16_{v}_1.log"
    try:
        lines = [l.split() for l in open(f) if l.startswith("BLOCKTAB")]
    except OSError:
        continue
    lines.sort(key=lambda a: -float(a[10]))
    top = ", ".join(f"r{a[2]} b{a[6]} n{a[8]} {float(a[10]):.0f}ns dn {a[12]}/{a[14]}" for a in lines[:4])
    tot_i = sum(float(a[12]) for a in lines); tot_g = sum(float(a[14]) for a in lines)
    print(f"  {v:11s} denormals (sum of block maxima) interior {tot_i:.0f} ghosts {tot_g:.0f} | {top}")
EOF

TS=$(date +%Y%m%d_%H%M%S)
tar czf "anomaly_results_$TS.tar.gz" -C "$SCRIPT_DIR/results" anomaly
echo "[✓] Send back: $SCRIPT_DIR/anomaly_results_$TS.tar.gz"
