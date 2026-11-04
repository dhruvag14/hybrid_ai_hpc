#!/usr/bin/env python3
"""Tables of the phase 9 extension campaigns (D-075).

Usage: python3 scripts/phase9_tables.py results/phase9_fast
Prints every table and writes CSV / LaTeX into <folder>/tables/. Same
statistics as phase7_tables.py (paired by seed, 95 % t intervals, * = the
interval of the mean log-ratio excludes 0). Throughput = cell updates / wall
time, so runs of different domains compare.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase7_tables import Table, ci, f, fmt_ratio, paired, sci  # noqa: E402

SCAL = ["fp64", "fp32", "full", "full-elastic"]


def thr(r):
    w, c = f(r["wall_time"]), f(r["cell_updates"])
    return c / w if w and c else None


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase9_fast")
    p = folder / "runs.csv"
    rows = [r for r in csv.DictReader(p.open()) if f(r["wall_time"]) is not None] if p.is_file() else []
    if not rows:
        print("no runs")
        return
    for r in rows:
        r["thr"] = thr(r)
    g = defaultdict(list)
    for r in rows:
        g[(r["exp"], r["workload"], int(r["ppr"]), int(r["mside"]))].append(r)
    tables = []

    # ---- x1 / x2: scaling, throughput and paired speed-up over fp64
    for exp, what in (("x1", "strong scaling, 24x24 blocks"), ("x2", "weak scaling, ~12 blocks per rank"),
                      ("x5", "larger domain, 48x48 blocks"), ("x6", "long runs, 24x24 blocks")):
        t = Table(f"{exp}_scaling", f"{exp.upper()} {what}: throughput (Mcell/s), speed-up paired with fp64",
                  ["workload", "variant", "ppr", "blocks", "n", "Mcell/s", "±95%", "speed-up", "energy", "linf", "bound", "holds"])
        for (e, wl, ppr, ms), rs in sorted(g.items(), key=lambda k: (k[0][0], k[0][1], k[0][2])):
            if e != exp:
                continue
            for v in SCAL:
                vr = [r for r in rs if r["variant"] == v]
                if not vr:
                    continue
                th = [r["thr"] / 1e6 for r in vr if r["thr"]]
                sp, s1, _ = paired(rs, "fp64", v, "wall_time", inverse=True)
                en, s2, _ = paired(rs, "fp64", v, "energy_j")
                bnd = [f(r["bound_rel"]) for r in vr if r["bound_valid"] == "1" and f(r["bound_rel"]) is not None]
                hold = sum(r["bound_holds"] == "1" for r in vr if r["bound_valid"] == "1")
                t.add(wl, v, ppr, f"{ms}x{ms}", len(vr), f"{mean(th):.1f}", f"{ci(th):.1f}", fmt_ratio(sp, s1),
                      fmt_ratio(en, s2), sci(mean(f(r["final_linf"]) or 0 for r in vr)),
                      sci(mean(bnd)) if bnd else "-", f"{hold}/{len(bnd)}" if bnd else "-")
        if t.rows:
            tables.append(t)
        # scaling efficiency relative to 4/node
        t = Table(f"{exp}_efficiency", f"{exp.upper()} {what}: throughput relative to 4 ranks/node (ideal: ranks ratio for strong, 1 per rank for weak)",
                  ["workload", "variant", "4/node Mcell/s", "8/node x", "16/node x"])
        for wl in ("heat", "advdiff", "navier"):
            for v in SCAL:
                base = {}
                for (e, w2, ppr, ms), rs in g.items():
                    if e == exp and w2 == wl:
                        th = [r["thr"] for r in rs if r["variant"] == v and r["thr"]]
                        if th:
                            base[ppr] = mean(th)
                if 4 in base:
                    t.add(wl, v, f"{base[4] / 1e6:.1f}", f"{base[8] / base[4]:.2f}" if 8 in base else "-",
                          f"{base[16] / base[4]:.2f}" if 16 in base else "-")
        if t.rows:
            tables.append(t)

    # ---- x3 / x3b: certified operation (x3 with q16 halos, x3b FP32 only)
    for X, what in (("x3", "with q16 halos"), ("x3b", "FP32 only, no q16")):
        t = Table(f"{X}_tolerance", f"{X.upper()} certified operation (--tolerance eps, 24x24, 16/node, {what}): FP32 share, met eps, speed-up paired with fp64",
                  ["workload", "variant", "n", "FP32 share", "first FP32 step", "met", "end bound/M0", "linf", "speed-up", "energy"])
        for (e, wl, ppr, ms), rs in sorted(g.items()):
            if e != X:
                continue
            steps = int(rs[0]["steps"])
            order = ["fp64", "full-bound"] + sorted({r["variant"] for r in rs if r["variant"].startswith("tol-")},
                                                   key=lambda s: -float(s[4:]))
            for v in order:
                vr = [r for r in rs if r["variant"] == v]
                if not vr:
                    continue
                # steps_fp32 counts block-substeps after the warm-up (2 substeps
                # per step, 3 warm-up steps: STEPS_PER_CYCLE, WARMUP_STEPS)
                share = mean((f(r["steps_fp32"]) or 0.0) / (ms * ms * 2 * max(steps - 3, 1)) for r in vr)
                sp, s1, _ = paired(rs, "fp64", v, "wall_time", inverse=True)
                en, s2, _ = paired(rs, "fp64", v, "energy_j")
                on = [f(r["tol_fp32_on"]) for r in vr if f(r["tol_fp32_on"]) is not None]
                met = sum(r["tol_met"] == "1" for r in vr) if v.startswith("tol-") else None
                tb = [f(r["tol_bound_m0"]) for r in vr if f(r["tol_bound_m0"]) is not None]
                t.add(wl, v, len(vr), f"{100 * share:.0f}%", f"{mean(on):.0f}" if on else "-",
                      f"{met}/{len(vr)}" if met is not None else "-", sci(mean(tb)) if tb else "-",
                      sci(mean(f(r["final_linf"]) or 0 for r in vr)), fmt_ratio(sp, s1), fmt_ratio(en, s2))
        if t.rows:
            tables.append(t)


    # ---- x4: advdiff main comparison + bound check
    for (e, wl, ppr, ms), rs in sorted(g.items()):
        if e != "x4" or wl != "advdiff":
            continue
        t = Table(f"x4_{wl}_{ppr}", f"X4 {wl}, {ppr} ranks/node, 12x12, 120 steps (paired with fp64)",
                  ["variant", "n", "wall s", "±95%", "speed-up", "energy", "linf", "migr."])
        for v in ["fp64", "diffusion", "slhlb-mig", "fp32", "fp32-speed", "full", "full-elastic"]:
            vr = [r for r in rs if r["variant"] == v]
            if not vr:
                continue
            w = [f(r["wall_time"]) for r in vr]
            sp, s1, _ = paired(rs, "fp64", v, "wall_time", inverse=True)
            en, s2, _ = paired(rs, "fp64", v, "energy_j")
            t.add(v, len(w), f"{mean(w):.3f}", f"{ci(w):.3f}", fmt_ratio(sp, s1), fmt_ratio(en, s2),
                  sci(mean(f(r["final_linf"]) or 0 for r in vr)), f"{mean(f(r['migrations']) or 0 for r in vr):.1f}")
        tables.append(t)
    t = Table("x4_bound", "X4 guaranteed bound (D-073: gamma 1+35r heat, upwind advdiff, per-face q16 error)",
              ["workload", "variant", "ppr", "n", "valid", "holds", "AMR=", "linf mean", "bound mean", "bound/linf"])
    for (e, wl, ppr, ms), rs in sorted(g.items()):
        if e != "x4":
            continue
        for v in sorted({r["variant"] for r in rs if r["bound_valid"] != ""}):
            vr = [r for r in rs if r["variant"] == v]
            lin = [f(r["final_linf"]) or 0.0 for r in vr]
            bnd = [f(r["bound_rel"]) for r in vr if f(r["bound_rel"]) is not None]
            rat = [b / l for b, l in zip(bnd, lin) if l > 0]
            t.add(wl, v, ppr, len(vr), sum(r["bound_valid"] == "1" for r in vr), sum(r["bound_holds"] == "1" for r in vr),
                  sum(r["amr_match"] == "1" for r in vr), sci(mean(lin)), sci(mean(bnd) if bnd else None),
                  f"{mean(rat):.0f}" if rat else "-")
    if t.rows:
        tables.append(t)

    for tb in tables:
        tb.show()
        tb.save(folder / "tables")


if __name__ == "__main__":
    main()
