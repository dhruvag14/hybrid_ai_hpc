#!/usr/bin/env python3
"""Summary of phase5_check.sh (D-067): speed-weighted placement on P + E cores.

Usage: python3 scripts/phase5_summary.py results/phase5
Per workload: wall time (mean, 95 % CI) of every variant at 8 and 16 ranks
per node, energy, migrations and the slowest calibrated rank (speed relative
to the fastest). The default domain grows with the rank count (about 3
blocks per rank: 9 x 9 at 24 ranks, 12 x 12 at 48), so across rank counts the
comparison is throughput (cell updates per second) and energy per cell, as a
ratio to even-none at 8 per node (P-cores only).
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57}
ORDER = ["even-none", "speed-none", "even-mig", "speed-mig", "even-fp32", "speed-fp32"]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def ci(v):
    return T95.get(len(v) - 1, 1.96) * stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase5")
    rows = list(csv.DictReader((out / "runs.csv").open()))
    g = defaultdict(list)
    for r in rows:
        if f(r["wall_time"]) is not None:
            g[(r["workload"], int(r["ppr"]), r["variant"])].append(r)
    for wl in sorted({k[0] for k in g}):
        thr = lambda r: f(r["cell_updates"]) / f(r["wall_time"])
        ref = [thr(r) for r in g.get((wl, 8, "even-none"), [])]
        rm = mean(ref) if ref else None
        print(f"\n== {wl}: throughput vs even-none at 8 ranks per node (P-cores only, {rm:.3e} cells/s)" if rm else f"\n== {wl}")
        print(f"{'ppr':>3s} {'variant':11s} {'n':>2s} {'wall s':>8s} {'+-95%':>6s} {'thr vs 8/even':>13s} {'wall vs same ppr':>16s}"
              f" {'nJ/cell':>8s} {'mig':>5s} {'compute s':>9s} {'comm s':>7s} {'slowest':>7s}")
        for ppr in (8, 16):
            base = [f(r["wall_time"]) for r in g.get((wl, ppr, "even-none"), [])]
            bm = mean(base) if base else None
            for v in ORDER:
                rs = g.get((wl, ppr, v), [])
                if not rs:
                    continue
                w = [f(r["wall_time"]) for r in rs]
                m = lambda k: mean(f(r[k]) or 0.0 for r in rs)
                sw = [f(r["slowest_weight"]) for r in rs if f(r["slowest_weight"]) is not None]
                th = mean(thr(r) for r in rs)
                nj = mean((f(r["energy_j"]) or 0.0) / f(r["cell_updates"]) * 1e9 for r in rs)
                print(f"{ppr:3d} {v:11s} {len(w):2d} {mean(w):8.3f} {ci(w):6.3f}"
                      f" {(th / rm) if rm else 0:12.2f}x {(bm / mean(w)) if bm else 0:15.2f}x"
                      f" {nj:8.1f} {m('migrations'):5.1f} {m('compute_time'):9.2f} {m('comm_time'):7.1f}"
                      f" {mean(sw) if sw else float('nan'):7.2f}")
    fails = [r for r in rows if f(r["wall_time"]) is None]
    if fails:
        print(f"\n[!] {len(fails)} failed runs")
    print("\nslowest: calibrated speed of the slowest rank relative to the fastest (speed placement only).")


if __name__ == "__main__":
    main()
