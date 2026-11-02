#!/usr/bin/env python3
"""Summary of phase1_check.sh (D-060), engine_check.sh (D-061) and phase2_check.sh (D-062).

Usage: python3 scripts/phase1_summary.py results/phase1   (or results/engine, results/phase2)
Per workload and ranks per node: wall time (mean, 95 % CI), speed-up over the
FP64 baseline, compute time, approximate block-steps, per-step shadow error
and end-to-end error against the FP64 baseline's final fields.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}
ORDER = ["baseline", "proposed-coarse", "proposed-fp32", "proposed-auto", "apxonly-coarse", "apxonly-fp32",
         "apxonly-auto", "apxonly-auto-b1e-3", "apxonly-auto-b1e-4"]


def ci(v):
    if len(v) < 2:
        return 0.0
    return T95.get(len(v) - 1, 1.96) * stdev(v) / math.sqrt(len(v))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase1")
    rows = list(csv.DictReader((out / "runs.csv").open()))
    g = defaultdict(list)
    for r in rows:
        g[(r["workload"], int(r["ppr"]), r["variant"])].append(r)
    fails = [r for r in rows if fnum(r["wall_time"]) is None]
    for wl in sorted({k[0] for k in g}):
        for ppr in sorted({k[1] for k in g if k[0] == wl}):
            base = [fnum(r["wall_time"]) for r in g.get((wl, ppr, "baseline"), []) if fnum(r["wall_time"]) is not None]
            bm = mean(base) if base else None
            print(f"\n== {wl}, {ppr} ranks per node")
            print(f"{'variant':16s} {'n':>2s} {'wall s':>8s} {'+-95%':>7s} {'speed-up':>8s} {'compute s':>9s}"
                  f" {'comm s':>7s} {'mig':>5s} {'apx blk-st':>10s} {'step err mean':>13s} {'step err max':>12s} {'final L2':>9s} {'final Linf':>10s}")
            seen = [r["variant"] for r in rows if r["workload"] == wl and int(r["ppr"]) == ppr]
            for v in [x for x in ORDER if x in seen] + [x for x in dict.fromkeys(seen) if x not in ORDER]:
                rs = [r for r in g.get((wl, ppr, v), []) if fnum(r["wall_time"]) is not None]
                if not rs:
                    continue
                w = [fnum(r["wall_time"]) for r in rs]
                m = lambda k: mean(fnum(r[k]) or 0.0 for r in rs)
                mx = lambda k: max(fnum(r[k]) or 0.0 for r in rs)
                sp = f"{bm / mean(w):7.3f}x" if bm else "     -"
                print(f"{v:16s} {len(w):2d} {mean(w):8.3f} {ci(w):7.3f} {sp:>8s} {m('compute_time'):9.2f}"
                      f" {m('comm_time'):7.1f} {m('migrations'):5.1f} {m('approx_block_steps'):10.0f} {m('err_mean'):13.2e} {mx('err_max'):12.2e}"
                      f" {m('final_l2'):9.2e} {mx('final_linf'):10.2e}")
    if fails:
        print(f"\n[!] {len(fails)} failed runs:", ", ".join(f"{r['workload']}/{r['ppr']}/{r['variant']}/{r['trial']}" for r in fails))
    net = out / "network.txt"
    if net.is_file():
        print("\nNetwork (measured at start-up):")
        print(net.read_text().strip())
    print("\nFinal L2 / Linf: relative to the FP64 baseline's final fields (end-to-end error)."
          " Speed-up: baseline wall / variant wall.")


if __name__ == "__main__":
    main()
