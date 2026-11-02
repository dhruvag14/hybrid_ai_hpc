#!/usr/bin/env python3
"""Summary of phase0_check.sh (D-059): precision knob and core types.

Usage: python3 scripts/phase0_summary.py results/phase0
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


BENCH_FIELDS = ("host,rank,cpu,core_type,workload,n,t64_cell_ns,t32_cell_ns,tcoarse_cell_ns,speedup32,saved32,"
                "savedcoarse,err32_1,errcoarse_1,err32_10,errcoarse_10,ratio32_10,ratiocoarse_10")


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase0")
    lines = (out / "bench.csv").read_text().splitlines()
    if lines and lines[0].rstrip(",") == "ppr,trial":
        # archives from before the header fix: the header line came out empty
        lines[0] = "ppr,trial," + BENCH_FIELDS
    rows = list(csv.DictReader(lines))
    if not rows:
        print("no benchmark rows")
        return

    print("== Check 1: FP32 vs FP64 vs coarsening (all copies, median)")
    print(f"{'workload':8s} {'n':>4s} {'ppr':>3s} {'FP32 speed-up':>13s} {'saved FP32':>10s} {'saved coarse':>12s}"
          f" {'err FP32 (10 st)':>16s} {'err coarse (10 st)':>18s}")
    g = defaultdict(list)
    for r in rows:
        g[(r["workload"], int(r["n"]), int(r["ppr"]))].append(r)
    for (wl, n, ppr), rs in sorted(g.items()):
        f = lambda k: median(float(x[k]) for x in rs)
        print(f"{wl:8s} {n:4d} {ppr:3d} {f('speedup32'):12.2f}x {f('saved32'):10.2f} {f('savedcoarse'):12.2f}"
              f" {f('err32_10'):16.2e} {f('errcoarse_10'):18.2e}")

    print("\n== Check 2a: speed per core type (FP64 ns per cell update, lower is faster)")
    c = defaultdict(list)
    for r in rows:
        c[(r["workload"], int(r["n"]), int(r["ppr"]), r["core_type"])].append(float(r["t64_cell_ns"]))
    for (wl, n, ppr, ct), v in sorted(c.items()):
        print(f"{wl:8s} n={n:4d} {ppr:2d}/node  {ct:7s} copies={len(v):3d}  mean {mean(v):6.3f} ns")
    print("\n   E / P speed ratio at 16 per node (P time / E time; 1.0 = equal):")
    for wl in sorted({r["workload"] for r in rows}):
        for n in sorted({int(r["n"]) for r in rows}):
            p, e = c.get((wl, n, 16, "P")), c.get((wl, n, 16, "E"))
            if p and e:
                print(f"   {wl:8s} n={n:4d}: {mean(p) / mean(e):.2f}")

    sim = list(csv.DictReader((out / "sim.csv").open()))
    print("\n== Check 2b: simulator, no balancing, fixed domain (wall time s)")
    s = defaultdict(list)
    for r in sim:
        if r["wall_time"]:
            s[(r["workload"], int(r["ppr"]))].append(float(r["wall_time"]))
    for wl in sorted({k[0] for k in s}):
        t8, t16 = s.get((wl, 8)), s.get((wl, 16))
        if t8 and t16:
            print(f"   {wl:8s} 8/node {mean(t8):7.2f}  16/node {mean(t16):7.2f}  speed-up {mean(t8) / mean(t16):.2f}x"
                  f" (2.00x if E-cores matched P-cores)")

    print("\nGo / no-go: FP32 >= 1.3x and error below coarsening -> precision knob;"
          " E/P speed ratio <= 0.8 -> core-type-aware placement.")


if __name__ == "__main__":
    main()
