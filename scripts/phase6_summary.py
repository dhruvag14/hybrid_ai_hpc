#!/usr/bin/env python3
"""Summary of phase6_check.sh (D-068): error-bounded halo compression between nodes.

Usage: python3 scripts/phase6_summary.py results/phase6_<regime>
Per workload and ranks per node: wall time (mean, 95 % CI), speed-up over
fp64-off, communication time, bytes actually sent vs uncompressed, largest
compression error, end-to-end error and (heat) the guaranteed bound.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57}
ORDER = ["fp64-off", "fp64-fp32", "fp64-q16", "best-off", "best-q16"]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def ci(v):
    return T95.get(len(v) - 1, 1.96) * stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase6_fast")
    rows = [r for r in csv.DictReader((out / "runs.csv").open())]
    g = defaultdict(list)
    for r in rows:
        if f(r["wall_time"]) is not None:
            g[(r["workload"], int(r["ppr"]), r["variant"])].append(r)
    if rows:
        bw = [f(r["net_bw_mbps"]) for r in rows if f(r["net_bw_mbps"])]
        lat = [f(r["net_lat_us"]) for r in rows if f(r["net_lat_us"])]
        print(f"regime '{rows[0]['regime']}': measured network {mean(bw) if bw else 0:.1f} MB/s, {mean(lat) if lat else 0:.1f} us")
    for wl in sorted({k[0] for k in g}):
        for ppr in sorted({k[1] for k in g if k[0] == wl}):
            base = [f(r["wall_time"]) for r in g.get((wl, ppr, "fp64-off"), [])]
            bm = mean(base) if base else None
            print(f"\n== {wl}, {ppr} ranks per node")
            print(f"{'variant':10s} {'n':>2s} {'wall s':>8s} {'+-95%':>6s} {'speed-up':>8s} {'comm s':>7s} {'halo MB':>8s}"
                  f" {'raw MB':>7s} {'comp err':>9s} {'linf':>9s} {'bound':>9s} {'holds':>5s} {'nJ/cell':>8s}")
            for v in ORDER:
                rs = g.get((wl, ppr, v), [])
                if not rs:
                    continue
                w = [f(r["wall_time"]) for r in rs]
                m = lambda k: mean(f(r[k]) or 0.0 for r in rs)
                bnd = [f(r["bound_rel"]) for r in rs if r["bound_valid"] == "1" and f(r["bound_rel"]) is not None]
                hold = sum(r["bound_holds"] == "1" for r in rs if r["bound_valid"] == "1")
                nj = mean((f(r["energy_j"]) or 0.0) / f(r["cell_updates"]) * 1e9 for r in rs)
                print(f"{v:10s} {len(w):2d} {mean(w):8.3f} {ci(w):6.3f} {(bm / mean(w)) if bm else 0:7.2f}x"
                      f" {m('comm_time'):7.1f} {m('halo_bytes') / 1e6:8.1f} {m('halo_raw_bytes') / 1e6:7.1f} {m('comp_errmax'):9.1e}"
                      f" {m('final_linf'):9.1e} {(mean(bnd) if bnd else float('nan')):9.1e}"
                      f" {(f'{hold}/{len(bnd)}' if bnd else '-'):>5s} {nj:8.1f}")
    fails = [r for r in rows if f(r["wall_time"]) is None]
    if fails:
        print(f"\n[!] {len(fails)} failed runs")
    print("\nhalo MB: bytes actually sent, compressed messages counted compressed; raw MB: those compressed messages uncompressed;"
          " comp err: largest absolute compression error of a halo value; bound: heat only, includes"
          " the compression error of ghosts from another node.")


if __name__ == "__main__":
    main()
