#!/usr/bin/env python3
"""Summary of phase3_check.sh (D-065): guaranteed FP32 error bound vs measured error.

Usage: python3 scripts/phase3_summary.py results/phase3
Per workload, ranks per node and variant: runs where the bound is valid
(heat, no coarse blocks, r <= 1/4), runs where it holds (measured max-norm
error <= bound), runs with the reference's AMR history, mean / max measured
error, mean bound and how far above the measured error it lies.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase3")
    rows = list(csv.DictReader((out / "runs.csv").open()))
    g = defaultdict(list)
    for r in rows:
        g[(r["workload"], int(r["ppr"]), r["variant"])].append(r)
    print(f"{'workload':8s} {'ppr':>3s} {'variant':14s} {'n':>2s} {'valid':>5s} {'holds':>5s} {'AMR=':>4s}"
          f" {'linf mean':>10s} {'linf max':>9s} {'bound mean':>10s} {'bound/linf':>10s} {'wall s':>7s} {'FP32 blk-st':>11s} {'trip':>5s}")
    for (wl, ppr, v), rs in sorted(g.items()):
        ok = [r for r in rs if f(r["wall_time"]) is not None]
        lin = [f(r["final_linf"]) for r in ok if f(r["final_linf"]) is not None]
        bnd = [f(r["bound_rel"]) for r in ok if f(r["bound_rel"]) is not None]
        ratio = [b / l for b, l in zip(bnd, lin) if l and l > 0]
        trips = [r["tripped_step"] for r in ok if r["tripped_step"] not in ("", "-1")]
        print(f"{wl:8s} {ppr:3d} {v:14s} {len(ok):2d} {sum(r['bound_valid'] == '1' for r in ok):5d}"
              f" {sum(r['bound_holds'] == '1' for r in ok):5d} {sum(r['amr_match'] == '1' for r in ok):4d}"
              f" {mean(lin) if lin else 0:10.2e} {max(lin) if lin else 0:9.2e} {mean(bnd) if bnd else 0:10.2e}"
              f" {mean(ratio) if ratio else 0:10.0f} {mean(f(r['wall_time']) for r in ok) if ok else 0:7.3f}"
              f" {mean(f(r['steps_fp32']) or 0 for r in ok) if ok else 0:11.0f} {','.join(trips) or '-':>5s}")
    fails = [r for r in rows if f(r["wall_time"]) is None]
    if fails:
        print(f"\n[!] {len(fails)} failed runs")
    print("\nvalid: heat, no coarse blocks, r <= 1/4 (the theorem's conditions); holds: measured max-norm"
          " error <= bound; AMR=: same AMR history as the FP64 reference (the theorem compares with that"
          " run). Navier-Stokes: bound = accounting figure only, no guarantee.")


if __name__ == "__main__":
    main()
