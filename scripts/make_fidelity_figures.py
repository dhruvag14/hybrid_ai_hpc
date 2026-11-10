#!/usr/bin/env python3
"""
make_fidelity_figures.py
========================
Figures (PDF), LaTeX tables and number macros for the "fidelity as a
resource" paper (paper/fidelity_paper.tex), computed only from measured data
in paper/data/:

  phase7/runs_fast.csv, runs_slow.csv   the campaigns of D-070 (FTZ, 5 seeds)
  phase0/bench.csv                      P- vs E-core kernel benchmark (D-059)
  anomaly/*.ranktab, runs.csv           denormal diagnosis (D-069)
  phase9/runs.csv, val_*.log            extension campaigns (D-075, D-076)

Outputs: paper/figures/fid_*.pdf and paper/generated/fid_*.tex.
Statistics as in scripts/phase7_tables.py: means over seeds, ratios paired by
seed, 95 % t intervals of the mean log-ratio. Do not type numbers into the
paper: every number in the text comes from generated/fid_numbers.tex.

Usage: python3 scripts/make_fidelity_figures.py
"""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "paper" / "data"
FIG = ROOT / "paper" / "figures"
GEN = ROOT / "paper" / "generated"
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31}

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "legend.frameon": False})


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def ci(v):
    return T95.get(len(v) - 1, 1.96) * stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0


def load(name):
    p = DATA / "phase7" / name
    return [r for r in csv.DictReader(p.open()) if f(r["wall_time"]) is not None]


ROWS = load("runs_fast.csv") + load("runs_slow.csv")
G = defaultdict(list)
for r in ROWS:
    G[(r["regime"], r["exp"], r["workload"], int(r["ppr"]))].append(r)


def paired(rs, ref, var, key, inverse=False):
    """(ratio, lo, hi, significant, n): var/ref (inverse: ref/var), paired by seed."""
    by = defaultdict(dict)
    for r in rs:
        by[r["seed"]][r["variant"]] = r
    lr = []
    for vs in by.values():
        a, b = vs.get(var), vs.get(ref)
        if not a or not b:
            continue
        x, y = f(a[key]), f(b[key])
        if x and y and x > 0 and y > 0:
            lr.append(math.log(y / x) if inverse else math.log(x / y))
    if not lr:
        return None
    m, c = mean(lr), ci(lr)
    return math.exp(m), math.exp(m - c), math.exp(m + c), len(lr) > 1 and abs(m) > c, len(lr)


macros = {}


def mac(name, value):
    macros[name] = value


SETTINGS = [(reg, wl, ppr) for reg in ("fast", "slow") for wl in ("heat", "navier") for ppr in (8, 16)]
SET_LABEL = {("fast", "heat", 8): "H8", ("fast", "heat", 16): "H16", ("fast", "navier", 8): "N8", ("fast", "navier", 16): "N16"}
VARIANTS = [("diffusion", "Diffusion"), ("slhlb-mig", "Migration engine"), ("fp32", "FP32 blocks"),
            ("fp32-speed", "+ speed placement"), ("full", "+ q16 halos (full)"), ("full-elastic", "full, carbon-elastic")]

# ------------------------------------------------------------------ E1
e1 = {}
for s in SETTINGS:
    rs = G.get((s[0], "e1", s[1], s[2]), [])
    for v, _ in VARIANTS:
        e1[(s, v)] = (paired(rs, "fp64", v, "wall_time", inverse=True), paired(rs, "fp64", v, "energy_j"))

bw0 = {reg: mean(f(r["net_bw_mbps"]) for r in ROWS if r["regime"] == reg and f(r["net_bw_mbps"])) for reg in ("fast", "slow")}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), sharey=True)
colors = ["#9e9e9e", "#bdbdbd", "#6baed6", "#3182bd", "#08519c", "#74c476"]
for ax, reg, title in zip(axes, ("fast", "slow"), (f"normal network ({bw0['fast']:.0f} MB/s)", f"slow network ({bw0['slow']:.1f} MB/s)")):
    groups = [s for s in SETTINGS if s[0] == reg]
    w = 0.13
    for k, (v, lab) in enumerate(VARIANTS):
        xs, ys, lo, hi = [], [], [], []
        for gi, s in enumerate(groups):
            sp = e1[(s, v)][0]
            if sp is None:
                continue
            xs.append(gi + (k - 2.5) * w); ys.append(sp[0]); lo.append(sp[0] - sp[1]); hi.append(sp[2] - sp[0])
        ax.bar(xs, ys, w, color=colors[k], label=lab, yerr=[lo, hi], error_kw={"lw": 0.5, "capsize": 1})
    ax.axhline(1.0, color="k", lw=0.6)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{'heat' if s[1] == 'heat' else 'NS'} {s[2]}/node" for s in groups])
    ax.set_title(title, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(0.09, 2.6)
    ax.set_yticks([0.125, 0.25, 0.5, 1, 1.5, 2])
    ax.set_yticklabels(["0.125", "0.25", "0.5", "1", "1.5", "2"])
    ax.grid(axis="y", lw=0.3, alpha=0.5)
axes[0].set_ylabel("speed-up over FP64 (paired)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(FIG / "fid_e1.pdf")
plt.close(fig)

# E1 table: speed-up (energy) per setting
cols = [f"{'N' if s[0] == 'fast' else 'S'}-{'H' if s[1] == 'heat' else 'NS'}{s[2]}" for s in SETTINGS]
with (GEN / "fid_tab_e1.tex").open("w") as fh:
    fh.write("% generated by scripts/make_fidelity_figures.py\n")
    fh.write("\\begin{tabular}{l" + "r" * len(SETTINGS) + "}\n\\toprule\n")
    fh.write(" & \\multicolumn{4}{c}{normal network} & \\multicolumn{4}{c}{slow network} \\\\\n")
    fh.write("\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n")
    fh.write("configuration & " + " & ".join(("heat " if s[1] == "heat" else "NS ") + str(s[2]) for s in SETTINGS) + " \\\\\n\\midrule\n")
    for v, lab in VARIANTS:
        cells = []
        for s in SETTINGS:
            sp, en = e1[(s, v)]
            if sp is None:
                cells.append("--")
                continue
            star = "" if sp[3] else "$^\\circ$"
            cells.append(f"{sp[0]:.2f}{star}")
        fh.write(lab.replace("+", "$+$") + " & " + " & ".join(cells) + " \\\\\n")
    fh.write("\\midrule\n")
    for v, lab in [("full", "full: energy")]:
        cells = []
        for s in SETTINGS:
            en = e1[(s, v)][1]
            cells.append("--" if en is None else f"{en[0]:.2f}")
        fh.write(lab + " & " + " & ".join(cells) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

full_sp = [e1[(s, "full")][0][0] for s in SETTINGS]
full_en = [e1[(s, "full")][1][0] for s in SETTINGS if e1[(s, "full")][1]]
mac("FullSpMin", f"{min(full_sp):.2f}"); mac("FullSpMax", f"{max(full_sp):.2f}")
mac("FullEnMin", f"{min(full_en):.2f}"); mac("FullEnMax", f"{max(full_en):.2f}")
mac("FullEnSaveMax", f"{100 * (1 - min(full_en)):.0f}"); mac("FullEnSaveMin", f"{100 * (1 - max(full_en)):.0f}")
fast_sp = [e1[(s, "full")][0][0] for s in SETTINGS if s[0] == "fast"]
slow_sp = [e1[(s, "full")][0][0] for s in SETTINGS if s[0] == "slow"]
mac("FullSpFastMin", f"{min(fast_sp):.2f}"); mac("FullSpFastMax", f"{max(fast_sp):.2f}")
mac("FullSpSlowMin", f"{min(slow_sp):.2f}"); mac("FullSpSlowMax", f"{max(slow_sp):.2f}")
fp32_slow = [e1[(s, "fp32")][0][0] for s in SETTINGS if s[0] == "slow"]
mac("FPSlowMin", f"{min(fp32_slow):.2f}"); mac("FPSlowMax", f"{max(fp32_slow):.2f}")
fp32_fast = [e1[(s, "fp32")][0][0] for s in SETTINGS if s[0] == "fast"]
mac("FPFastMin", f"{min(fp32_fast):.2f}"); mac("FPFastMax", f"{max(fp32_fast):.2f}")
diff_slow8 = [e1[(s, "diffusion")][0][0] for s in SETTINGS if s[0] == "slow" and s[2] == 8]
mac("DiffSlowMin", f"{min(diff_slow8):.2f}"); mac("DiffSlowMax", f"{max(diff_slow8):.2f}")
mig8 = [e1[(s, "slhlb-mig")][0][0] for s in SETTINGS if s[2] == 8]
mig16 = [e1[(s, "slhlb-mig")][0][0] for s in SETTINGS if s[2] == 16]
mac("MigEightMin", f"{min(mig8):.2f}"); mac("MigEightMax", f"{max(mig8):.2f}")
mac("MigSixteenMin", f"{min(mig16):.2f}"); mac("MigSixteenMax", f"{max(mig16):.2f}")
sp_ns16 = e1[(("fast", "navier", 16), "fp32-speed")][0][0]; fp_ns16 = e1[(("fast", "navier", 16), "fp32")][0][0]
mac("PlaceNSFP", f"{fp_ns16:.2f}"); mac("PlaceNSSpeed", f"{sp_ns16:.2f}")
mac("PlaceNSGain", f"{100 * (sp_ns16 / fp_ns16 - 1):.0f}")
lin_full = [f(r["final_linf"]) for r in ROWS if r["exp"] == "e1" and r["variant"] == "full"]
lin_fp32 = [f(r["final_linf"]) for r in ROWS if r["exp"] == "e1" and r["variant"] == "fp32"]
mac("FullLinfMax", f"{max(lin_full):.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}")
mac("FPLinfMax", f"{max(lin_fp32):.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}")
mac("RunsTotal", str(len(ROWS)))

# strong scaling: 16 vs 8 per node, same domain
sc = {}
for reg in ("fast", "slow"):
    for wl in ("heat", "navier"):
        a = [f(r["wall_time"]) for r in G.get((reg, "e1", wl, 8), []) if r["variant"] == "full"]
        b = [f(r["wall_time"]) for r in G.get((reg, "e1", wl, 16), []) if r["variant"] == "full"]
        sc[(reg, wl)] = mean(a) / mean(b)
mac("ScaleFastMin", f"{min(sc[('fast', w)] for w in ('heat', 'navier')):.2f}")
mac("ScaleFastMax", f"{max(sc[('fast', w)] for w in ('heat', 'navier')):.2f}")
mac("ScaleSlowMin", f"{min(sc[('slow', w)] for w in ('heat', 'navier')):.2f}")
mac("ScaleSlowMax", f"{max(sc[('slow', w)] for w in ('heat', 'navier')):.2f}")
bw = {reg: mean(f(r["net_bw_mbps"]) for r in ROWS if r["regime"] == reg and f(r["net_bw_mbps"])) for reg in ("fast", "slow")}
lat = {reg: mean(f(r["net_lat_us"]) for r in ROWS if r["regime"] == reg and f(r["net_lat_us"])) for reg in ("fast", "slow")}
mac("BwFast", f"{bw['fast']:.0f}"); mac("BwSlow", f"{bw['slow']:.1f}")
mac("LatFast", f"{lat['fast']:.0f}"); mac("LatSlow", f"{lat['slow']:.0f}")

# ------------------------------------------------------------------ E2 bound
e2 = [r for r in ROWS if r["exp"] == "e2"]
valid = sum(r["bound_valid"] == "1" for r in e2); holds = sum(r["bound_holds"] == "1" for r in e2)
amr = sum(r["amr_match"] == "1" for r in e2)
mac("BoundRuns", str(len(e2))); mac("BoundValid", str(valid)); mac("BoundHolds", str(holds)); mac("BoundAMR", str(amr))
ratios = defaultdict(list)
fig, ax = plt.subplots(figsize=(3.4, 2.3))
mk = {"fp32-bound": ("o", "FP32 blocks"), "elastic-bound": ("s", "carbon-elastic"), "fp32q16-bound": ("^", "FP32 + q16 halos")}
for v, (m, lab) in mk.items():
    xs = [f(r["final_linf"]) for r in e2 if r["variant"] == v]
    ys = [f(r["bound_rel"]) for r in e2 if r["variant"] == v]
    ratios[v] = [y / x for x, y in zip(xs, ys) if x and x > 0]
    ax.scatter(xs, ys, marker=m, s=14, label=lab, facecolors="none", edgecolors="k" if m == "o" else ("#3182bd" if m == "s" else "#e6550d"), linewidths=0.7)
lim = [1e-7, 1e-2]
ax.plot(lim, lim, "k--", lw=0.6)
ax.text(2e-7, 4e-7, "bound = measured", fontsize=6, rotation=33)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("measured max-norm error (end to end)"); ax.set_ylabel("guaranteed bound")
ax.legend(fontsize=6.5, loc="lower right")
ax.grid(lw=0.3, alpha=0.5)
fig.tight_layout(); fig.savefig(FIG / "fid_bound.pdf"); plt.close(fig)
mac("BoundRatioFP", f"{mean(ratios['fp32-bound']):.0f}")
mac("BoundRatioEl", f"{mean(ratios['elastic-bound']):.0f}")
mac("BoundRatioQ", f"{mean(ratios['fp32q16-bound']):.0f}")
mac("BoundFPmean", f"{mean(f(r['bound_rel']) for r in e2 if r['variant'] == 'fp32-bound'):.1e}".replace("e-0", "\\times10^{-") + "}")

# ------------------------------------------------------------------ E3 carbon vs accuracy
POL = [("fp64", "FP64 always", "o"), ("el-32d", "FP32 when dirty", "v"), ("el-32", "FP64 when clean", "s"),
       ("fp32", "FP32 always", "D"), ("el-c", "FP32, coarse when dirty", "^"), ("coarse", "coarse always", "x")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25))
e3tab = []
for ax, wl in zip(axes, ("heat", "navier")):
    rs = G.get(("fast", "e3", wl, 16), [])
    for v, lab, m in POL:
        c = paired(rs, "fp64", v, "carbon_g")
        lin = [f(r["final_linf"]) or 0.0 for r in rs if r["variant"] == v]
        if c is None or not lin:
            continue
        x = max(mean(lin), 1e-9)
        ax.errorbar([x], [c[0]], yerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt=m, ms=4, mfc="none", color="k", lw=0.6, capsize=1.5)
        ax.annotate(lab, (x, c[0]), xytext=(4, 3), textcoords="offset points", fontsize=6)
        e = paired(rs, "fp64", v, "energy_j"); t = paired(rs, "fp64", v, "wall_time")
        bnd = [f(r["bound_rel"]) for r in rs if r["variant"] == v and r["bound_valid"] == "1" and f(r["bound_rel"])]
        e3tab.append((wl, v, lab, t, e, c, mean(lin), mean(bnd) if bnd else None))
    ax.set_xscale("log"); ax.set_xlim(5e-10, 3)
    ax.set_xlabel("end-to-end max-norm error (FP64 drawn at $10^{-9}$)")
    ax.set_title("heat" if wl == "heat" else "Navier--Stokes", fontsize=8)
    ax.grid(lw=0.3, alpha=0.5)
axes[0].set_ylabel("carbon / FP64 (paired)")
fig.tight_layout(); fig.savefig(FIG / "fid_carbon.pdf"); plt.close(fig)

with (GEN / "fid_tab_carbon.tex").open("w") as fh:
    fh.write("% generated by scripts/make_fidelity_figures.py\n")
    fh.write("\\begin{tabular}{llrrrrr}\n\\toprule\nworkload & policy (clean/mid/dirty) & time & energy & carbon & error & bound \\\\\n\\midrule\n")
    for wl, v, lab, t, e, c, lin, b in e3tab:
        g = lambda x: "--" if x is None else f"{x[0]:.2f}{'' if x[3] else '$^\\circ$'}"
        fh.write(f"{'heat' if wl == 'heat' else 'NS'} & {lab} & {g(t)} & {g(e)} & {g(c)} & "
                 f"{'0' if lin == 0 else f'{lin:.1e}'} & {'--' if b is None else f'{b:.1e}'} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
cg = {(wl, v): c for wl, v, lab, t, e, c, lin, b in e3tab}
mac("CarbonFPHeat", f"{100 * (1 - cg[('heat', 'fp32')][0]):.0f}")
mac("CarbonFPNS", f"{100 * (1 - cg[('navier', 'fp32')][0]):.0f}")
mac("CarbonElHeat", f"{100 * (1 - cg[('heat', 'el-32')][0]):.0f}")
mac("CarbonElNS", f"{100 * (1 - cg[('navier', 'el-32')][0]):.0f}")

# ------------------------------------------------------------------ E4 overheads
e4 = G.get(("fast", "e4", "heat", 16), []) + G.get(("fast", "e4", "navier", 16), [])
b = paired(G.get(("fast", "e4", "heat", 16), []), "fp32-nobound", "fp32-bound", "wall_time")
z = paired(G.get(("fast", "e4", "navier", 16), []), "fp64-noftz", "fp64-ftz", "wall_time")
mac("BoundOverhead", f"{100 * (b[0] - 1):.0f}")
mac("FTZWall", f"{z[0]:.2f}")
cal = [f(r["calibration_s"]) for r in ROWS if (f(r["calibration_s"]) or 0) > 0]
mac("CalibMs", f"{1000 * mean(cal):.0f}")
e4h = G.get(("fast", "e4", "heat", 16), []); e4n = G.get(("fast", "e4", "navier", 16), [])
rows4 = [("bound tracking (heat, FP32)", paired(e4h, "fp32-nobound", "fp32-bound", "wall_time"), "with / without"),
         ("flush to zero (NS, FP64)", paired(e4n, "fp64-noftz", "fp64-ftz", "wall_time"), "on / off"),
         ("block cost model, heat", paired(e4h, "mig-legacy", "mig-blocks", "wall_time"), "block / average-block"),
         ("block cost model, NS", paired(e4n, "mig-legacy", "mig-blocks", "wall_time"), "block / average-block")]
with (GEN / "fid_tab_e4.tex").open("w") as fh:
    fh.write("% generated by scripts/make_fidelity_figures.py\n")
    fh.write("\\begin{tabular}{llr}\n\\toprule\nablation (16 ranks/node) & comparison & wall-time ratio \\\\\n\\midrule\n")
    for lab, r, cmp_ in rows4:
        fh.write(f"{lab} & {cmp_} & {r[0]:.2f}{'' if r[3] else '$^' + chr(92) + 'circ$'} \\\\\n")
    fh.write(f"speed calibration at start-up & per run & {1000 * mean(cal):.0f}\\,ms \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
src = list((ROOT / "src").glob("*.[ch]")) + list((ROOT / "src").glob("*.cpp"))
mac("SrcLines", f"{sum(len(x.read_text(encoding='utf-8', errors='ignore').splitlines()) for x in src):,}")

# ------------------------------------------------------------------ phase 0: P vs E cores
b0 = [r for r in csv.DictReader((DATA / "phase0" / "bench.csv").open()) if r["ppr"] == "16"]
pe = {}
for wl in ("heat", "navier"):
    for ct in ("P", "E"):
        rs = [r for r in b0 if r["workload"] == wl and r["core_type"] == ct]
        pe[(wl, ct)] = (median(float(r["t64_cell_ns"]) for r in rs), median(float(r["t32_cell_ns"]) for r in rs))
with (GEN / "fid_tab_cores.tex").open("w") as fh:
    fh.write("% generated by scripts/make_fidelity_figures.py\n")
    fh.write("\\begin{tabular}{lrrrr}\n\\toprule\nkernel, core & FP64 ns/cell & FP32 ns/cell & FP32 speed-up & speed vs P \\\\\n\\midrule\n")
    for wl in ("heat", "navier"):
        for ct in ("P", "E"):
            d, s = pe[(wl, ct)]
            fh.write(f"{'heat' if wl == 'heat' else 'NS'}, {ct}-core & {d:.2f} & {s:.2f} & {d / s:.2f} & {pe[(wl, 'P')][0] / d:.2f} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
sp32 = [pe[k][0] / pe[k][1] for k in pe]
mac("FPCoreMin", f"{min(sp32):.1f}"); mac("FPCoreMax", f"{max(sp32):.1f}")
mig_moves = [f(r["migrations"]) for r in ROWS if r["exp"] == "e1" and r["variant"] == "diffusion"]
mac("DiffMovesMax", f"{max(mig_moves):,.0f}")
mac("EPHeat", f"{pe[('heat', 'P')][0] / pe[('heat', 'E')][0]:.2f}")
mac("EPNS", f"{pe[('navier', 'P')][0] / pe[('navier', 'E')][0]:.2f}")
mac("ESlowMin", f"{pe[('heat', 'E')][0] / pe[('heat', 'P')][0]:.1f}")
mac("ESlowMax", f"{pe[('navier', 'E')][0] / pe[('navier', 'P')][0]:.1f}")

# ------------------------------------------------------------------ denormals (D-069)
an = list(csv.DictReader((DATA / "anomaly" / "runs.csv").open()))
aw = {v: mean(float(r["wall_time"]) for r in an if r["variant"] == v) for v in ("off", "off-ftz", "q16", "q16-ftz")}
ac = {v: mean(float(r["compute_time"]) for r in an if r["variant"] == v) for v in ("off", "off-ftz")}
mac("DenWallQ", f"{aw['q16']:.2f}"); mac("DenWallQF", f"{aw['q16-ftz']:.2f}"); mac("DenWallOffF", f"{aw['off-ftz']:.2f}")
mac("DenWallOff", f"{aw['off']:.2f}")
mac("DenKernelCut", f"{100 * (1 - ac['off-ftz'] / ac['off']):.0f}")
rk = {}
for v in ("off", "off-ftz", "q16", "q16-ftz"):
    for line in (DATA / "anomaly" / f"navier_16_{v}_1.ranktab").open():
        if line.startswith("RANKTAB ") and not line.startswith("RANKTAB rank"):
            a = line.split()
            rk[(v, int(a[1]))] = float(a[15])
worst = max(range(24, 32), key=lambda r: rk[("off", r)])
mac("DenRank", str(worst)); mac("DenRankOff", f"{rk[('off', worst)]:.0f}"); mac("DenRankFTZ", f"{rk[('off-ftz', worst)]:.0f}")
mac("DenRankX", f"{rk[('off', worst)] / rk[('off-ftz', worst)]:.1f}")
fig, ax = plt.subplots(figsize=(3.4, 1.9))
ranks = list(range(24, 32)); w = 0.2
for k, (v, lab, c) in enumerate([("off", "IEEE", "#9e9e9e"), ("off-ftz", "FTZ", "#3182bd"), ("q16", "q16, IEEE", "#fdae6b"), ("q16-ftz", "q16, FTZ", "#e6550d")]):
    ax.bar([r + (k - 1.5) * w for r in ranks], [rk[(v, r)] for r in ranks], w, label=lab, color=c)
ax.set_xticks(ranks); ax.set_xlabel("rank (E-cores of worker 1)"); ax.set_ylabel("kernel ns / cell")
ax.legend(fontsize=6.5, ncol=2); ax.grid(axis="y", lw=0.3, alpha=0.5)
fig.tight_layout(); fig.savefig(FIG / "fid_denormal.pdf"); plt.close(fig)

# ------------------------------------------------------------------ validation
for line in (DATA / "phase7" / "val_heat.log").open():
    if line.startswith("METRIC_HEAT_L2_REL_ERR:"):
        mac("ValHeat", f"{float(line.split()[1]):.1e}".replace("e-0", "\\times10^{-") + "}")
for line in (DATA / "phase7" / "val_ghia.log").open():
    if line.startswith("METRIC_GHIA_U_RMS_ERR:"):
        mac("ValGhiaU", line.split()[1])
    if line.startswith("METRIC_GHIA_V_RMS_ERR:"):
        mac("ValGhiaV", line.split()[1])

# ------------------------------------------------------------------ phase 9 (D-075, D-076)
def tsci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


P9 = [r for r in csv.DictReader((DATA / "phase9" / "runs.csv").open()) if f(r["wall_time"]) is not None]
G9 = defaultdict(list)
for r in P9:
    G9[(r["exp"], r["workload"], int(r["ppr"]), int(r["mside"]))].append(r)
mac("RunsNine", str(len(P9)))
mac("RunsAll", f"{len(ROWS) + len(P9):,}")
WLN = {"heat": "heat", "advdiff": "adv.-diff.", "navier": "NS"}

# x4: advection-diffusion at the phase 7 configuration
x4 = {(v, p): (paired(G9[("x4", "advdiff", p, 12)], "fp64", v, "wall_time", inverse=True),
               paired(G9[("x4", "advdiff", p, 12)], "fp64", v, "energy_j"))
      for p in (8, 16) for v in ("fp32", "full", "slhlb-mig", "diffusion", "full-elastic")}
for v, k in (("full", "AdvFull"), ("fp32", "AdvFP")):
    mac(k + "SpMin", f"{min(x4[(v, p)][0][0] for p in (8, 16)):.2f}")
    mac(k + "SpMax", f"{max(x4[(v, p)][0][0] for p in (8, 16)):.2f}")
mac("AdvFullEnMin", f"{min(x4[('full', p)][1][0] for p in (8, 16)):.2f}")
mac("AdvFullEnMax", f"{max(x4[('full', p)][1][0] for p in (8, 16)):.2f}")
mac("AdvMigEight", f"{x4[('slhlb-mig', 8)][0][0]:.2f}"); mac("AdvMigSixteen", f"{x4[('slhlb-mig', 16)][0][0]:.2f}")
mac("AdvDiffEight", f"{x4[('diffusion', 8)][0][0]:.2f}"); mac("AdvDiffSixteen", f"{x4[('diffusion', 16)][0][0]:.2f}")
mac("AdvElMin", f"{min(x4[('full-elastic', p)][0][0] for p in (8, 16)):.2f}")
mac("AdvElMax", f"{max(x4[('full-elastic', p)][0][0] for p in (8, 16)):.2f}")
lin_adv = [f(r["final_linf"]) for r in P9 if r["exp"] == "x4" and r["workload"] == "advdiff" and r["variant"] == "full"]
mac("AdvLinfMax", tsci(max(lin_adv)))

# x4 bound: heat (corrected gamma) and advdiff
b4 = [r for r in P9 if r["exp"] == "x4" and r["bound_valid"] != ""]
mac("BoundRunsNine", str(len(b4)))
mac("BoundHoldsNine", str(sum(r["bound_valid"] == "1" and r["bound_holds"] == "1" and r["amr_match"] == "1" for r in b4)))
rat9 = defaultdict(list)
for r in b4:
    x, y = f(r["final_linf"]), f(r["bound_rel"])
    if x and y:
        rat9[(r["workload"], r["variant"])].append(y / x)
mac("AdvBoundRatioFP", f"{mean(rat9[('advdiff', 'fp32-bound')]):.0f}")
mac("AdvBoundRatioQ", f"{mean(rat9[('advdiff', 'fp32q16-bound')]):.0f}")
mac("HeatBoundRatioNine", f"{mean(rat9[('heat', 'fp32-bound')]):.0f}")
mac("HeatBoundRatioQNine", f"{mean(rat9[('heat', 'fp32q16-bound')]):.0f}")

fig, ax = plt.subplots(figsize=(3.4, 2.3))
e2 = [r for r in ROWS if r["exp"] == "e2"]
mk = [("e2", "heat", "fp32-bound", "o", "k", "heat, FP32 (phase 7)"),
      ("e2", "heat", "fp32q16-bound", "^", "k", "heat, FP32 + q16"),
      ("x4", "advdiff", "fp32-bound", "o", "#e6550d", "adv.-diff., FP32"),
      ("x4", "advdiff", "fp32q16-bound", "^", "#e6550d", "adv.-diff., FP32 + q16")]
for ex, wl, v, m, c, lab in mk:
    src = e2 if ex == "e2" else b4
    pts = [(f(r["final_linf"]), f(r["bound_rel"])) for r in src if r["workload"] == wl and r["variant"] == v]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=m, s=14, label=lab, facecolors="none", edgecolors=c, linewidths=0.7)
lim = [1e-7, 1e-2]
ax.plot(lim, lim, "k--", lw=0.6)
ax.text(2e-7, 4e-7, "bound = measured", fontsize=6, rotation=33)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("measured max-norm error (end to end)"); ax.set_ylabel("guaranteed bound")
ax.legend(fontsize=6, loc="lower right"); ax.grid(lw=0.3, alpha=0.5)
fig.tight_layout(); fig.savefig(FIG / "fid_bound.pdf"); plt.close(fig)

# x1 / x2: large domain, scaling
SV = [("fp32", "FP32"), ("full", "full"), ("full-elastic", "elastic")]
SCOLS = [("x1", 4, 24), ("x1", 8, 24), ("x1", 16, 24), ("x2", 4, 12), ("x2", 8, 17),
         ("x5", 8, 48), ("x5", 16, 48), ("x6", 16, 24)]   # D-081: x5 48x48, x6 long runs
thr = lambda r: f(r["cell_updates"]) / f(r["wall_time"])
with (GEN / "fid_tab_scale.tex").open("w") as fh:
    fh.write("% generated by scripts/make_fidelity_figures.py\n")
    fh.write("\\begin{tabular}{llrrrrrrrr}\n\\toprule\n & & \\multicolumn{3}{c}{$24^2$} & $12^2$ & $17^2$ & \\multicolumn{2}{c}{$48^2$} & long \\\\\n")
    fh.write("\\cmidrule(lr){3-5}\\cmidrule(lr){6-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-10}\n")
    fh.write("workload & ranks/node & 4 & 8 & 16 & 4 & 8 & 8 & 16 & 16 \\\\\n\\midrule\n")
    for wl in ("heat", "advdiff", "navier"):
        cells = [f"{mean(thr(r) for r in G9[(e, wl, p, m)] if r['variant'] == 'fp64') / 1e9:.2f}" for e, p, m in SCOLS]
        fh.write(f"{WLN[wl]} & FP64 Gc/s & " + " & ".join(cells) + " \\\\\n")
        for v, lab in SV:
            cells = []
            for e, p, m in SCOLS:
                sp = paired(G9[(e, wl, p, m)], "fp64", v, "wall_time", inverse=True)
                cells.append(f"{sp[0]:.2f}{'' if sp[3] else '$^' + chr(92) + 'circ$'}")
            fh.write(f" & {lab} & " + " & ".join(cells) + " \\\\\n")
        if wl != "navier":
            cells = []
            for e, p, m in SCOLS:
                bb = [f(r["bound_rel"]) for r in G9[(e, wl, p, m)] if r["variant"] == "full-elastic" and r["bound_valid"] == "1"]
                m_, e_ = f"{mean(bb):.0e}".split("e")
                cells.append(f"{m_}e{int(e_)}")
            fh.write(" & bound$/M_0$ & " + " & ".join(cells) + " \\\\\n")
        fh.write("\\midrule\n" if wl != "navier" else "")
    fh.write("\\bottomrule\n\\end{tabular}\n")
x1sp = {(wl, v, p): paired(G9[("x1", wl, p, 24)], "fp64", v, "wall_time", inverse=True)[0]
        for wl in ("heat", "advdiff", "navier") for v in ("fp32", "full", "full-elastic") for p in (4, 8, 16)}
mac("BigFPMin", f"{min(x1sp[(w, 'fp32', p)] for w in ('heat', 'advdiff') for p in (4, 8, 16)):.2f}")
mac("BigFPMax", f"{max(x1sp[(w, 'fp32', p)] for w in ('heat', 'advdiff') for p in (4, 8, 16)):.2f}")
mac("BigFPNSMin", f"{min(x1sp[('navier', 'fp32', p)] for p in (4, 8, 16)):.2f}")
mac("BigFPNSMax", f"{max(x1sp[('navier', 'fp32', p)] for p in (4, 8, 16)):.2f}")
mac("BigElMin", f"{min(x1sp[(w, 'full-elastic', p)] for w in ('heat', 'advdiff', 'navier') for p in (4, 8, 16)):.2f}")
mac("BigElMax", f"{max(x1sp[(w, 'full-elastic', p)] for w in ('heat', 'advdiff', 'navier') for p in (4, 8, 16)):.2f}")
mac("BigFPHeatFour", f"{x1sp[('heat', 'fp32', 4)]:.2f}"); mac("BigFPHeatSixteen", f"{x1sp[('heat', 'fp32', 16)]:.2f}")
t64 = {(wl, p): mean(thr(r) for r in G9[("x1", wl, p, 24)] if r["variant"] == "fp64") for wl in ("heat", "advdiff", "navier") for p in (4, 16)}
mac("FlatMin", f"{min(t64[(w, 16)] / t64[(w, 4)] for w in ('heat', 'advdiff', 'navier')):.2f}")
mac("FlatMax", f"{max(t64[(w, 16)] / t64[(w, 4)] for w in ('heat', 'advdiff', 'navier')):.2f}")
bnd = lambda e, wl, p, m: mean(f(r["bound_rel"]) for r in G9[(e, wl, p, m)] if r["variant"] == "full-elastic" and r["bound_valid"] == "1")
mac("BigBoundHeat", tsci(bnd("x1", "heat", 16, 24))); mac("BigBoundAdv", tsci(bnd("x1", "advdiff", 16, 24)))
mac("VacBoundHeat", f"{bnd('x2', 'heat', 4, 12):.2f}"); mac("VacBoundAdv", f"{bnd('x2', 'advdiff', 4, 12):.1f}")
mac("BigSteps", next(r["steps"] for r in P9 if r["exp"] == "x1"))
mac("BigHoldsAll", "yes" if all(r["bound_holds"] == "1" for r in P9 if r["bound_valid"] == "1") else "no")
mac("BigBoundRuns", str(sum(r["bound_valid"] == "1" for r in P9)))

# D-081: x5 (48x48 blocks, 8 and 16/node) and x6 (24x24, 16/node, long runs)
WL3 = ("heat", "advdiff", "navier")
sp5 = {(wl, v, p): paired(G9[("x5", wl, p, 48)], "fp64", v, "wall_time", inverse=True)
       for wl in WL3 for v in ("fp32", "full", "full-elastic") for p in (8, 16)}
mac("HugeFPMin", f"{min(sp5[(w, 'fp32', p)][0] for w in ('heat', 'advdiff') for p in (8, 16)):.2f}")
mac("HugeFPMax", f"{max(sp5[(w, 'fp32', p)][0] for w in ('heat', 'advdiff') for p in (8, 16)):.2f}")
mac("HugeFPNSMin", f"{min(sp5[('navier', 'fp32', p)][0] for p in (8, 16)):.2f}")
mac("HugeFPNSMax", f"{max(sp5[('navier', 'fp32', p)][0] for p in (8, 16)):.2f}")
mac("HugeElMin", f"{min(sp5[(w, 'full-elastic', p)][0] for w in WL3 for p in (8, 16)):.2f}")
mac("HugeElMax", f"{max(sp5[(w, 'full-elastic', p)][0] for w in WL3 for p in (8, 16)):.2f}")
t5 = {(wl, v, p): mean(thr(r) for r in G9[("x5", wl, p, 48)] if r["variant"] == v)
      for wl in WL3 for v in ("fp64", "full") for p in (8, 16)}
mac("HugeFlatMin", f"{min(t5[(w, 'fp64', 16)] / t5[(w, 'fp64', 8)] for w in WL3):.2f}")
mac("HugeFlatMax", f"{max(t5[(w, 'fp64', 16)] / t5[(w, 'fp64', 8)] for w in WL3):.2f}")
mac("HugeEcoreMin", f"{min(t5[(w, 'full', 16)] / t5[(w, 'full', 8)] for w in WL3):.2f}")
mac("HugeEcoreMax", f"{max(t5[(w, 'full', 16)] / t5[(w, 'full', 8)] for w in WL3):.2f}")
pl5 = {(wl, p): paired(G9[("x5", wl, p, 48)], "fp32", "full", "wall_time", inverse=True) for wl in WL3 for p in (8, 16)}
mac("HugePlaceMin", f"{min(pl5[(w, 16)][0] for w in WL3):.2f}")
mac("HugePlaceMax", f"{max(pl5[(w, 16)][0] for w in WL3):.2f}")
mac("HugePlaceSig", "yes" if all(pl5[(w, 16)][3] for w in WL3) else "no")
mac("HugePlaceEightMin", f"{min(pl5[(w, 8)][0] for w in WL3):.2f}")
mac("HugePlaceEightMax", f"{max(pl5[(w, 8)][0] for w in WL3):.2f}")
mac("HugeBlocksRank", str(48 * 48 // 48))
sp6 = {(wl, v): paired(G9[("x6", wl, 16, 24)], "fp64", v, "wall_time", inverse=True)
       for wl in WL3 for v in ("fp32", "full", "full-elastic")}
for v, nm in (("fp32", "FP"), ("full", "Full"), ("full-elastic", "El")):
    mac(f"Long{nm}Min", f"{min(sp6[(w, v)][0] for w in WL3):.2f}")
    mac(f"Long{nm}Max", f"{max(sp6[(w, v)][0] for w in WL3):.2f}")
    mac(f"Short{nm}Min", f"{min(x1sp[(w, v, 16)] for w in WL3):.2f}")
    mac(f"Short{nm}Max", f"{max(x1sp[(w, v, 16)] for w in WL3):.2f}")
mac("LongSteps", next(r["steps"] for r in P9 if r["exp"] == "x6"))
mac("HugeSteps", next(r["steps"] for r in P9 if r["exp"] == "x5"))
mac("LongBoundHeat", tsci(bnd("x6", "heat", 16, 24))); mac("LongBoundAdv", tsci(bnd("x6", "advdiff", 16, 24)))
mac("HugeBoundHeat", tsci(bnd("x5", "heat", 16, 48))); mac("HugeBoundAdv", tsci(bnd("x5", "advdiff", 16, 48)))
x56 = [r for r in P9 if r["exp"] in ("x5", "x6")]
mac("XFiveSixRuns", str(len(x56)))
mac("XFiveSixAmr", "yes" if all(r["amr_match"] == "1" for r in x56 if r["variant"] != "fp64") else "no")
mac("XFiveSixHolds", "yes" if all(r["bound_holds"] == "1" for r in x56 if r["bound_valid"] == "1") else "no")
mac("LongLinfMax", tsci(max(f(r["final_linf"]) for r in x56 if r["exp"] == "x6" and r["workload"] != "navier")))
mac("WallMax", f"{max(f(r['wall_time']) for r in P9):.0f}")

# x3b: certified operation (FP32 only); x3: same with q16 halos
EPS = ["1e-2", "1e-3", "3e-4", "1e-4", "1e-5", "1e-6"]
EPSLAB = {"1e-2": "$10^{-2}$", "1e-3": "$10^{-3}$", "3e-4": "$3\\times10^{-4}$", "1e-4": "$10^{-4}$",
          "1e-5": "$10^{-5}$", "1e-6": "$10^{-6}$", "full-bound": "none (all FP32)"}


def share(r):
    return (f(r["steps_fp32"]) or 0.0) / (int(r["mside"]) ** 2 * 2 * max(int(r["steps"]) - 3, 1))


tol = {}
for wl in ("heat", "advdiff"):
    rs = G9[("x3b", wl, 16, 24)]
    for e in EPS + ["full-bound"]:
        v = e if e == "full-bound" else "tol-" + e
        vr = [r for r in rs if r["variant"] == v]
        tol[(wl, e)] = dict(share=mean(share(r) for r in vr), sp=paired(rs, "fp64", v, "wall_time", inverse=True),
                            bound=mean(f(r["bound_rel"] if e == "full-bound" else r["tol_bound_m0"]) for r in vr))
with (GEN / "fid_tab_tol.tex").open("w") as fh:
    fh.write("% generated by scripts/make_fidelity_figures.py\n")
    fh.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{heat} & \\multicolumn{3}{c}{adv.-diff.} \\\\\n")
    fh.write("\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n$\\varepsilon$ & FP32 & speed-up & bound & FP32 & speed-up & bound \\\\\n\\midrule\n")
    for e in EPS + ["full-bound"]:
        cells = []
        for wl in ("heat", "advdiff"):
            t = tol[(wl, e)]
            cells += [f"{100 * t['share']:.0f}\\,\\%", f"{t['sp'][0]:.2f}{'' if t['sp'][3] else '$^' + chr(92) + 'circ$'}",
                      f"{t['bound']:.1e}".replace("e-0", "e-")]
        fh.write(("\\midrule\n" if e == "full-bound" else "") + EPSLAB[e] + " & " + " & ".join(cells) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
tb = [r for r in P9 if r["exp"] == "x3b" and r["variant"].startswith("tol-")]
mac("TolRuns", str(len(tb))); mac("TolMet", str(sum(r["tol_met"] == "1" for r in tb)))
mac("TolHeatShareLoose", f"{100 * tol[('heat', '1e-2')]['share']:.0f}"); mac("TolAdvShareLoose", f"{100 * tol[('advdiff', '1e-2')]['share']:.0f}")
mac("TolHeatSpLoose", f"{tol[('heat', '1e-2')]['sp'][0]:.2f}"); mac("TolAdvSpLoose", f"{tol[('advdiff', '1e-2')]['sp'][0]:.2f}")
mac("TolHeatBoundLoose", tsci(tol[("heat", "1e-2")]["bound"]))
mac("TolHeatShareMid", f"{100 * tol[('heat', '1e-3')]['share']:.0f}"); mac("TolHeatSpMid", f"{tol[('heat', '1e-3')]['sp'][0]:.2f}")
mac("TolAllHeat", tsci(tol[("heat", "full-bound")]["bound"])); mac("TolAllAdv", tsci(tol[("advdiff", "full-bound")]["bound"]))
mac("TolTightBound", tsci(max(tol[(w, "1e-6")]["bound"] for w in ("heat", "advdiff"))))
mac("QFloorHeat", tsci(mean(f(r["tol_bound_m0"]) for r in G9[("x3", "heat", 16, 24)] if r["variant"] == "tol-1e-3")))
mac("QFloorAdv", tsci(mean(f(r["tol_bound_m0"]) for r in G9[("x3", "advdiff", 16, 24)] if r["variant"] == "tol-1e-3")))

mac("TolAllHeatSp", f"{tol[('heat', 'full-bound')]['sp'][0]:.2f}")
ab = [r for r in ROWS + P9 if r.get("bound_valid") == "1"]
mac("BoundAllRuns", str(len(ab)))
mac("BoundAllHold", "yes" if all(r["bound_holds"] == "1" for r in ab) else "no")
mac("AdvShortBound", tsci(mean(f(r["bound_rel"]) for r in G9[("x4", "advdiff", 8, 12)] if r["variant"] == "full-elastic")))
mac("AdvVacBoundX", f"{bnd('x2', 'advdiff', 4, 12) / mean(f(r['bound_rel']) for r in G9[('x4', 'advdiff', 8, 12)] if r['variant'] == 'full-elastic'):,.0f}")

# scaling 4 -> 8 ranks per node (P-cores only)
t648 = {(wl, p): mean(thr(r) for r in G9[("x1", wl, p, 24)] if r["variant"] == "fp64") for wl in ("heat", "advdiff", "navier") for p in (4, 8)}
mac("FlatEightMin", f"{min(t648[(w, 8)] / t648[(w, 4)] for w in ('heat', 'advdiff', 'navier')):.2f}")
mac("FlatEightMax", f"{max(t648[(w, 8)] / t648[(w, 4)] for w in ('heat', 'advdiff', 'navier')):.2f}")
cmh = paired(e4h, "mig-legacy", "mig-blocks", "wall_time")
mac("CostModelHeat", f"{cmh[0]:.2f}")

# AMReX comparison (D-077/D-078): uniform 3072^2 heat, same cluster, paired by trial
AX = []
for reg in ("fast", "slow"):
    p = DATA / "amrex" / f"runs_{reg}.csv"
    AX += [r for r in csv.DictReader(p.open()) if f(r["wall_time"]) and f(r["cell_updates"])]
AXG = defaultdict(list)
for r in AX:
    AXG[(r["regime"], int(r["ppr"]))].append(r)


def axratio(reg, ppr, var, ref="amrex-fp64"):
    """throughput var / ref, paired by trial (the variants of one trial ran back to back)."""
    by = defaultdict(dict)
    for r in AXG[(reg, ppr)]:
        by[r["trial"]][r["variant"]] = f(r["cell_updates"]) / f(r["wall_time"])
    lr = [math.log(v[var] / v[ref]) for v in by.values() if var in v and ref in v]
    m, c = mean(lr), ci(lr)
    return math.exp(m), len(lr) > 1 and abs(m) > c


AXV = [("amrex-fp32", "AMReX FP32"), ("slhlb-fp64", "ours, FP64"), ("slhlb-fp32", "ours, FP32 blocks"),
       ("slhlb-full", "ours, full")]
AXC = [(reg, p) for reg in ("fast", "slow") for p in (4, 8, 16)]
with (GEN / "fid_tab_amrex.tex").open("w") as fh:
    fh.write("% generated by scripts/make_fidelity_figures.py\n")
    fh.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{normal network} & \\multicolumn{3}{c}{slow network} \\\\\n")
    fh.write("\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nranks/node & 4 & 8 & 16 & 4 & 8 & 16 \\\\\n\\midrule\n")
    cells = [f"{mean(f(r['cell_updates']) / f(r['wall_time']) for r in AXG[c] if r['variant'] == 'amrex-fp64') / 1e9:.2f}" for c in AXC]
    fh.write("AMReX FP64, Gcell/s & " + " & ".join(cells) + " \\\\\n\\midrule\n")
    for v, lab in AXV:
        cells = []
        for reg, p in AXC:
            x, sig = axratio(reg, p, v)
            cells.append(f"{x:.2f}{'' if sig else '$^' + chr(92) + 'circ$'}")
        fh.write(lab + " & " + " & ".join(cells) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
ax = {(reg, p, v): axratio(reg, p, v)[0] for reg, p in AXC for v, _ in AXV}
rng = lambda v, reg, ps=(4, 8, 16): (min(ax[(reg, p, v)] for p in ps), max(ax[(reg, p, v)] for p in ps))
mac("AmxRuns", str(len(AX))); mac("AmxTrials", str(len({r["trial"] for r in AX})))
mac("AmxCells", next(r["ncell"] for r in AX))
mac("AmxOursPMin", f"{rng('slhlb-fp64', 'fast', (4, 8))[0]:.2f}"); mac("AmxOursPMax", f"{rng('slhlb-fp64', 'fast', (4, 8))[1]:.2f}")
mac("AmxOursSixteen", f"{ax[('fast', 16, 'slhlb-fp64')]:.2f}")
mac("AmxFPMin", f"{rng('amrex-fp32', 'fast')[0]:.2f}"); mac("AmxFPMax", f"{rng('amrex-fp32', 'fast')[1]:.2f}")
mac("AmxFPSlowMin", f"{rng('amrex-fp32', 'slow')[0]:.2f}"); mac("AmxFPSlowMax", f"{rng('amrex-fp32', 'slow')[1]:.2f}")
mac("AmxOursFPMin", f"{rng('slhlb-fp32', 'fast')[0]:.2f}"); mac("AmxOursFPMax", f"{rng('slhlb-fp32', 'fast')[1]:.2f}")
mac("AmxFullMin", f"{rng('slhlb-full', 'fast')[0]:.2f}"); mac("AmxFullMax", f"{rng('slhlb-full', 'fast')[1]:.2f}")
mac("AmxFullSlowFour", f"{ax[('slow', 4, 'slhlb-full')]:.2f}"); mac("AmxFullSlowEight", f"{ax[('slow', 8, 'slhlb-full')]:.2f}")
mac("AmxFullSlowSixteen", f"{ax[('slow', 16, 'slhlb-full')]:.2f}")
mac("AmxOwnFPMin", f"{min(axratio('fast', p, 'slhlb-fp32', 'slhlb-fp64')[0] for p in (4, 8, 16)):.2f}")
mac("AmxOwnFPMax", f"{max(axratio('fast', p, 'slhlb-fp32', 'slhlb-fp64')[0] for p in (4, 8, 16)):.2f}")

# Charm++ comparison (D-082): uniform heat, Charm++ load balancers vs speed placement, paired by trial
CH = [dict(r, src="charm") for r in csv.DictReader((DATA / "charm" / "runs.csv").open()) if f(r["wall_time"]) and f(r["cell_updates"])]
# D-083: communication-aware balancers, a separate campaign with its own no-LB reference ("...-c" variants)
CHC2 = [dict(r, src="charm_comm") for r in csv.DictReader((DATA / "charm_comm" / "runs.csv").open())
        if f(r["wall_time"]) and f(r["cell_updates"])]
for r in CHC2:
    if r["variant"] in ("charm-fp64", "slhlb-speed"):
        r["variant"] += "-c"
CH += CHC2
CHG = defaultdict(list)
for r in CH:
    CHG[(int(r["mside"]), int(r["ppr"]))].append(r)
CHC = [(24, 8), (24, 16), (48, 8), (48, 16)]


def chratio(c, var, ref="charm-fp64"):
    by = defaultdict(dict)
    for r in CHG[c]:
        by[r["trial"]][r["variant"]] = f(r["cell_updates"]) / f(r["wall_time"])
    lr = [math.log(v[var] / v[ref]) for v in by.values() if var in v and ref in v]
    m, c_ = mean(lr), ci(lr)
    return math.exp(m), len(lr) > 1 and abs(m) > c_


def chcounts(r):
    """blocks per PE at the end of a Charm++ run, from its log."""
    v = r["variant"][:-2] if r["variant"].endswith("-c") else r["variant"]
    log = DATA / r["src"] / f"{v}_{r['ppr']}_{r['mside']}_{r['trial']}.log"
    for line in log.open(errors="replace"):
        if line.startswith("METRIC_PLACEMENT_COUNTS:"):
            return [int(x) for x in line.split()[1].split(",")]
    return []


COMMV = ("charm-metis", "charm-recbip")
CHV = [("charm-greedy0", "GreedyLB"), ("charm-greedy", "GreedyLB, rate-aware"), ("charm-refine", "RefineLB, rate-aware"),
       ("charm-metis", "MetisLB, comm., rate-aware"), ("charm-recbip", "RecBipartLB, comm., rate-aware"),
       ("charm-fp32", "Charm++ FP32"), ("slhlb-fp64", "ours, FP64"), ("slhlb-speed", "ours, FP64, speed"),
       ("slhlb-full", "ours, full")]
with (GEN / "fid_tab_charm.tex").open("w") as fh:
    fh.write("% generated by scripts/make_fidelity_figures.py\n")
    fh.write("\\begin{tabular}{lrrrr}\n\\toprule\n & \\multicolumn{2}{c}{$24^2$ blocks} & \\multicolumn{2}{c}{$48^2$ blocks} \\\\\n")
    fh.write("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nranks/node & 8 & 16 & 8 & 16 \\\\\n\\midrule\n")
    cells = [f"{mean(f(r['cell_updates']) / f(r['wall_time']) for r in CHG[c] if r['variant'] == 'charm-fp64') / 1e9:.2f}" for c in CHC]
    fh.write("Charm++ FP64, Gcell/s & " + " & ".join(cells) + " \\\\\n\\midrule\n")
    for v, lab in CHV:
        cells = []
        for c in CHC:
            x, sig = chratio(c, v, "charm-fp64-c" if v in COMMV else "charm-fp64")
            cells.append(f"{x:.2f}{'' if sig else '$^' + chr(92) + 'circ$'}")
        fh.write(lab + " & " + " & ".join(cells) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
chx = {(c, v): chratio(c, v, "charm-fp64-c" if v in COMMV else "charm-fp64")[0] for c in CHC for v, _ in CHV}
mac("ChmCommMin", f"{min(chx[(c, v)] for c in CHC for v in COMMV):.2f}")
mac("ChmCommMax", f"{max(chx[(c, v)] for c in CHC for v in COMMV):.2f}")
cm = [chcounts(r) for r in CH if r["variant"] in COMMV]
mac("ChmCommPEMin", str(min(min(x) for x in cm))); mac("ChmCommPEMax", str(max(max(x) for x in cm)))
mac("ChmCommRuns", str(len(CHC2)))
# repeatability: the no-LB reference of the two campaigns
mac("ChmRepeatMax", f"{100 * max(abs(chratio(c, 'charm-fp64-c')[0] - 1) for c in CHC):.0f}")
crng = lambda vs, cs: (min(chx[(c, v)] for c in cs for v in vs), max(chx[(c, v)] for c in cs for v in vs))
P8, P16 = [c for c in CHC if c[1] == 8], [c for c in CHC if c[1] == 16]
mac("ChmRuns", str(len(CH))); mac("ChmTrials", str(len({r["trial"] for r in CH})))
mac("ChmOursPMin", f"{crng(['slhlb-fp64'], P8)[0]:.2f}"); mac("ChmOursPMax", f"{crng(['slhlb-fp64'], P8)[1]:.2f}")
mac("ChmOursSixMin", f"{crng(['slhlb-fp64'], P16)[0]:.2f}"); mac("ChmOursSixMax", f"{crng(['slhlb-fp64'], P16)[1]:.2f}")
mac("ChmGreedyMin", f"{crng(['charm-greedy0', 'charm-greedy'], CHC)[0]:.2f}")
mac("ChmGreedyMax", f"{crng(['charm-greedy0', 'charm-greedy'], CHC)[1]:.2f}")
mac("ChmRefineMin", f"{crng(['charm-refine'], CHC)[0]:.2f}"); mac("ChmRefineMax", f"{crng(['charm-refine'], CHC)[1]:.2f}")
mac("ChmFullMin", f"{crng(['slhlb-full'], CHC)[0]:.2f}"); mac("ChmFullMax", f"{crng(['slhlb-full'], CHC)[1]:.2f}")
mac("ChmFPBigMin", f"{crng(['charm-fp32'], [(48, 8), (48, 16)])[0]:.2f}")
mac("ChmFPBigMax", f"{crng(['charm-fp32'], [(48, 8), (48, 16)])[1]:.2f}")
mac("ChmFullBigMin", f"{crng(['slhlb-full'], [(48, 8), (48, 16)])[0]:.2f}")
mac("ChmFullBigMax", f"{crng(['slhlb-full'], [(48, 8), (48, 16)])[1]:.2f}")
mac("ChmFPCache", f"{chx[((24, 8), 'charm-fp32')]:.2f}")
th = lambda c, v: mean(f(r["cell_updates"]) / f(r["wall_time"]) for r in CHG[c] if r["variant"] == v)
mac("ChmFlatMin", f"{min(th((m, 16), 'charm-fp64') / th((m, 8), 'charm-fp64') for m in (24, 48)):.2f}")
mac("ChmFlatMax", f"{max(th((m, 16), 'charm-fp64') / th((m, 8), 'charm-fp64') for m in (24, 48)):.2f}")
mac("ChmOwnFlatMin", f"{min(th((m, 16), 'slhlb-fp64') / th((m, 8), 'slhlb-fp64') for m in (24, 48)):.2f}")
mac("ChmOwnFlatMax", f"{max(th((m, 16), 'slhlb-fp64') / th((m, 8), 'slhlb-fp64') for m in (24, 48)):.2f}")
mac("ChmSpeedSixMin", f"{min(chratio(c, 'slhlb-speed')[0] for c in P16):.2f}")   # D-087: vs Charm++ FP64
mac("ChmSpeedSixMax", f"{max(chratio(c, 'slhlb-speed')[0] for c in P16):.2f}")
mac("ChmSpeedMin", f"{min(chratio(c, 'slhlb-speed', 'slhlb-fp64')[0] for c in P16):.2f}")
mac("ChmSpeedMax", f"{max(chratio(c, 'slhlb-speed', 'slhlb-fp64')[0] for c in P16):.2f}")
gr16 = [r for r in CH if r["variant"] in ("charm-greedy0", "charm-greedy") and r["ppr"] == "16"]
ecs = [int(r["ecore_blocks"].split()[0]) / int(r["ecore_blocks"].split()[2]) for r in gr16]
mac("ChmGreedyEcoreMin", f"{100 * min(ecs):.0f}"); mac("ChmGreedyEcoreMax", f"{100 * max(ecs):.0f}")
gr = [r for r in CH if r["variant"] in ("charm-greedy0", "charm-greedy")]
mac("ChmGreedyEmptyMax", str(max(sum(1 for x in chcounts(r) if x == 0) for r in gr)))
mac("ChmGreedyEmptyRuns", str(sum(1 for r in gr if 0 in chcounts(r))))
mac("ChmGreedyRuns", str(len(gr)))
# D-084: the cost of our per-step global collectives (SLHLB_SYNC_EVERY=1000 = "-ns" variants)
SY = [r for r in csv.DictReader((DATA / "charm_sync" / "runs.csv").open()) if f(r["wall_time"]) and f(r["cell_updates"])]
SYG = defaultdict(list)
for r in SY:
    SYG[(int(r["mside"]), int(r["ppr"]))].append(r)


def syratio(c, var, ref="charm-fp64"):
    by = defaultdict(dict)
    for r in SYG[c]:
        by[r["trial"]][r["variant"]] = f(r["cell_updates"]) / f(r["wall_time"])
    return math.exp(mean(math.log(v[var] / v[ref]) for v in by.values() if var in v and ref in v))


def syms(c, v):
    """wall time saved per step by skipping the collectives, ms (paired by trial)."""
    by = defaultdict(dict)
    for r in SYG[c]:
        by[r["trial"]][r["variant"]] = (f(r["wall_time"]), int(r["steps"]))
    return mean(1e3 * (x[v][0] - x[v + "-ns"][0]) / x[v][1] for x in by.values() if v in x and v + "-ns" in x)


mac("SyncRuns", str(len(SY)))
mac("SyncFPSixMin", f"{min(syratio((m, 16), 'slhlb-fp64') for m in (24, 48)):.2f}")
mac("SyncFPSixMax", f"{max(syratio((m, 16), 'slhlb-fp64') for m in (24, 48)):.2f}")
mac("SyncNsSmall", f"{syratio((24, 16), 'slhlb-fp64-ns'):.2f}"); mac("SyncNsBig", f"{syratio((48, 16), 'slhlb-fp64-ns'):.2f}")
mac("SyncNsSpeedSmall", f"{syratio((24, 16), 'slhlb-speed-ns'):.2f}")
mac("SyncNsEight", f"{syratio((24, 8), 'slhlb-fp64-ns'):.2f}")
mac("SyncFullGainMin", f"{min(syratio(c, 'slhlb-full-ns', 'slhlb-full') for c in SYG):.2f}")
mac("SyncFullGainMax", f"{max(syratio(c, 'slhlb-full-ns', 'slhlb-full') for c in SYG):.2f}")
mac("SyncFullNsSmall", f"{syratio((24, 8), 'slhlb-full-ns'):.2f}")
mss = [syms(c, v) for c in SYG for v in ("slhlb-fp64", "slhlb-full")]
mac("SyncMsMin", f"{min(mss):.1f}"); mac("SyncMsMax", f"{max(mss):.1f}")
mac("SyncMsEightSmall", f"{syms((24, 8), 'slhlb-fp64'):.1f}"); mac("SyncMsSixteenBig", f"{syms((48, 16), 'slhlb-fp64'):.1f}")
mac("ChmRefineMoved", "no" if all(len(set(chcounts(r))) == 1 for r in CH if r["variant"] == "charm-refine") else "yes")
mac("ChmFieldSame", "yes" if all(len({r["field_max"] for r in CH if r["code"] == "charm" and r["variant"] != "charm-fp32"
                                       and r["mside"] == m}) == 1 for m in ("24", "48")) else "no")

# phase 10 (D-080): Navier-Stokes error history, amplification, estimate
P10 = DATA / "phase10"
R10 = {(r["exp"], r["workload"], r["variant"]): r for r in csv.DictReader((P10 / "runs.csv").open())}


def ser10(exp, wl, ms, v):
    out = []
    for line in (P10 / f"{exp}_{wl}_{ms}_{v}.log").open():
        q = line.split()
        if q[:1] == ["SERIES"] and len(q) == 5:
            out.append((int(q[1]), float(q[2]), float(q[4])))      # step, linf / rmax, rmax
    return out


def amp10(exp, wl, ms, v):
    r = R10[(exp, wl, v)]
    s0, dl = int(r["perturb_step"]), float(r["perturb_delta"])
    return max(l * rm / dl for s, l, rm in ser10(exp, wl, ms, v) if s > s0)


CASES10 = [("ns12", "navier", 12, "fp32"), ("ns24", "navier", 24, "fp32"), ("ctl", "heat", 12, "fp32-bound"),
           ("ctl", "advdiff", 12, "fp32-bound")]
PERT10 = {"ns12": ["pu7-8", "pu5-8", "pr7-8", "pu7-mid"], "ns24": ["pu7-8"], "ctl": ["pu7-8"]}
est10 = {}
for exp, wl, ms, v in CASES10:
    A = {p: amp10(exp, wl, ms, p) for p in PERT10[exp]}
    Astar = max(A.values())
    d = float(R10[(exp, wl, v)]["shadow_linf_max"])
    s = ser10(exp, wl, ms, v)
    rat = [Astar * 2 * st * d / (l * rm) for st, l, rm in s]          # 2 PDE steps per step
    est10[(exp, wl)] = dict(A=A, Astar=Astar, d=d, s=s, rat=rat)
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for (exp, wl, ms, v), c, lab in zip(CASES10[:3], ("#08519c", "#6baed6", "#e6550d"),
                                    ("NS $12^2$", "NS $24^2$", "heat $12^2$")):
    e = est10[(exp, wl)]
    st = [x[0] for x in e["s"]]
    ax.plot(st, [x[1] for x in e["s"]], color=c, lw=1.0, label=f"{lab}, measured")
    ax.plot(st, [e["Astar"] * 2 * x[0] * e["d"] / x[2] for x in e["s"]], color=c, lw=0.8, ls="--")
sf = ser10("ns12", "navier", 12, "full")
ax.plot([x[0] for x in sf], [x[1] for x in sf], color="#08519c", lw=0.6, ls=":", label="NS $12^2$, q16 halos")
ax.plot([], [], color="k", lw=0.8, ls="--", label="estimate")
ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("max-norm error / max $|T|$")
ax.legend(fontsize=5.5, ncol=2, loc="lower right"); ax.grid(lw=0.3, alpha=0.5)
fig.tight_layout(); fig.savefig(FIG / "fid_ns.pdf"); plt.close(fig)
ns = [est10[("ns12", "navier")], est10[("ns24", "navier")]]
mac("NsSteps", R10[("ns12", "navier", "fp32")]["steps"]); mac("NsStepsBig", R10[("ns24", "navier", "fp32")]["steps"])
mac("NsFinal", tsci(ns[0]["s"][-1][1])); mac("NsFinalBig", tsci(ns[1]["s"][-1][1]))
mac("NsFirst", tsci(ns[0]["s"][0][1])); mac("NsFirstStep", str(ns[0]["s"][0][0]))
mac("NsAmpMax", f"{max(e['Astar'] for e in ns):.2f}"); mac("NsAmpRand", f"{ns[0]['A']['pr7-8']:.2f}")
mac("NsAmpMid", f"{ns[0]['A']['pu7-mid']:.2f}")
mac("NsLinear", f"{amp10('ns12', 'navier', 12, 'pu5-8') / amp10('ns12', 'navier', 12, 'pu7-8'):.3f}")
mac("NsLocal", tsci(max(float(R10[(e, 'navier', 'fp32')]['shadow_linf_rel']) for e in ('ns12', 'ns24'))))
mac("NsEstMin", f"{min(min(e['rat']) for e in ns):.0f}"); mac("NsEstMax", f"{max(max(e['rat']) for e in ns):.0f}")
mac("NsEstFinal", f"{ns[0]['rat'][-1]:.0f}")
hc = est10[("ctl", "heat")]; ac = est10[("ctl", "advdiff")]
mac("CtlEstMin", f"{min(min(hc['rat']), min(ac['rat'])):.0f}"); mac("CtlEstMax", f"{max(max(hc['rat']), max(ac['rat'])):.0f}")
mac("CtlAmp", f"{max(hc['Astar'], ac['Astar']):.2f}")
mac("CtlBoundHeat", tsci(float(R10[("ctl", "heat", "fp32-bound")]["bound_rel"])))
mac("CtlBoundAdv", tsci(float(R10[("ctl", "advdiff", "fp32-bound")]["bound_rel"])))
mac("CtlMeasHeat", tsci(hc["s"][-1][1]))
mac("CtlBoundHolds", "yes" if all(R10[("ctl", w, "fp32-bound")]["bound_holds"] == "1" for w in ("heat", "advdiff")) else "no")
mac("NsFullFinal", tsci(sf[-1][1]))
mac("NsFullEst", f"{ns[0]['Astar'] * 2 * sf[-1][0] * ns[0]['d'] / (sf[-1][1] * sf[-1][2]):.1f}")
mac("NsAmrAll", "yes" if all(r["amr_match"] == "1" for r in R10.values()) else "no")
mac("NsRuns", str(len(R10)))

# advection-diffusion validation
va = {}
for n in (16, 32, 64, 128):
    for line in (DATA / "phase9" / f"val_advdiff_{n}.log").open():
        if line.startswith("METRIC_ADVDIFF_L2_REL_ERR:"):
            va[4 * n] = float(line.split()[1])
mac("ValAdvCoarse", f"{va[64]:.3f}"); mac("ValAdvFine", f"{va[512]:.3f}")
mac("ValAdvOrderLo", f"{math.log2(va[64] / va[128]):.2f}"); mac("ValAdvOrderHi", f"{math.log2(va[256] / va[512]):.2f}")

with (GEN / "fid_numbers.tex").open("w") as fh:
    fh.write("% generated by scripts/make_fidelity_figures.py -- do not edit\n")
    for k, v in sorted(macros.items()):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(macros)} macros, figures fid_e1/fid_bound/fid_carbon/fid_denormal, tables fid_tab_e1/carbon/cores/e4/scale/tol")
for k, v in sorted(macros.items()):
    print(f"  {k} = {v}")
