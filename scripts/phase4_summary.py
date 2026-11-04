#!/usr/bin/env python3
"""Summary of phase4_check.sh (D-066): carbon-elastic fidelity, carbon vs accuracy.

Usage: python3 scripts/phase4_summary.py results/phase4
Every seed is its own window of the carbon trace, so each policy is compared
with fp64 on the same seed (paired ratios), then averaged over seeds.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ORDER = ["fp64", "fp32", "el-32", "el-32d", "el-c", "coarse"]
KNOBS = {"fp64": "fp64/fp64/fp64", "fp32": "fp32/fp32/fp32", "el-32": "fp64/fp32/fp32",
         "el-32d": "fp64/fp64/fp32", "el-c": "fp32/fp32/coarse", "coarse": "coarse/coarse/coarse"}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase4")
    rows = list(csv.DictReader((out / "runs.csv").open()))
    by = defaultdict(dict)                       # (wl, ppr, seed) -> variant -> row
    for r in rows:
        by[(r["workload"], int(r["ppr"]), r["seed"])][r["variant"]] = r
    print("Seeds (carbon window): steps clean / mid / dirty, mean intensity gCO2/kWh")
    seen = set()
    for (wl, ppr, seed), vs in sorted(by.items()):
        r = vs.get("fp64")
        if r and seed not in seen:
            seen.add(seed)
            print(f"  seed {seed}: {r['steps_clean']} / {r['steps_mid']} / {r['steps_dirty']}, {r['ci_mean']}")
    for wl in sorted({k[0] for k in by}):
        for ppr in sorted({k[1] for k in by if k[0] == wl}):
            print(f"\n== {wl}, {ppr} ranks per node (ratios to fp64 on the same seed, mean over seeds)")
            print(f"{'policy':8s} {'knobs c/m/d':22s} {'n':>2s} {'time':>6s} {'energy':>7s} {'carbon':>7s}"
                  f" {'linf':>9s} {'L2':>9s} {'bound':>9s} {'holds':>5s} {'carbon g':>9s} {'J':>8s}")
            seeds = [s for (w, p, s) in by if w == wl and p == ppr]
            for v in ORDER:
                tr, er, cr, lin, l2, bnd, hold, cg, ej = [], [], [], [], [], [], 0, [], []
                for s in seeds:
                    vs = by[(wl, ppr, s)]
                    r, b = vs.get(v), vs.get("fp64")
                    if not r or not b or f(r["wall_time"]) is None or f(b["wall_time"]) is None:
                        continue
                    tr.append(f(r["wall_time"]) / f(b["wall_time"]))
                    if f(r["energy_j"]) and f(b["energy_j"]):
                        er.append(f(r["energy_j"]) / f(b["energy_j"]))
                    if f(r["carbon_g"]) and f(b["carbon_g"]):
                        cr.append(f(r["carbon_g"]) / f(b["carbon_g"]))
                    lin.append(f(r["final_linf"]) or 0.0); l2.append(f(r["final_l2"]) or 0.0)
                    if f(r["bound_rel"]) is not None and r["bound_valid"] == "1":
                        bnd.append(f(r["bound_rel"])); hold += r["bound_holds"] == "1"
                    if f(r["carbon_g"]) is not None: cg.append(f(r["carbon_g"]))
                    if f(r["energy_j"]) is not None: ej.append(f(r["energy_j"]))
                if not tr:
                    continue
                m = lambda x: mean(x) if x else float("nan")
                bs = f"{m(bnd):9.1e}" if bnd else "        -"
                hs = f"{hold}/{len(bnd)}" if bnd else "  -"
                print(f"{v:8s} {KNOBS[v]:22s} {len(tr):2d} {m(tr):6.3f} {m(er):7.3f} {m(cr):7.3f}"
                      f" {m(lin):9.1e} {m(l2):9.1e} {bs} {hs:>5s} {m(cg):9.5f} {m(ej):8.1f}")
    fails = [r for r in rows if f(r["wall_time"]) is None]
    if fails:
        print(f"\n[!] {len(fails)} failed runs")
    print("\ntime / energy / carbon: ratio to fp64 on the same seed (< 1 = saving); linf / L2: end-to-end"
          " error against the FP64 reference; bound: guaranteed max-norm bound (heat, no coarse).")


if __name__ == "__main__":
    main()
