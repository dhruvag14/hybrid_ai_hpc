#!/usr/bin/env python3
"""
make_paper_figures.py
=====================
Figures (PDF, vector) and LaTeX tables for the paper, computed only from the
measured result files in paper/data/:

  fast_2026-10-28/  college network (65 us, 87 MB/s), final code (v7)
  slow_2026-10-23/  D-Link 100 Mbit/s switch (300 us, 10.8 MB/s), v6 code
                    before D-048/D-049/D-050 (see paper, threats to validity)

Outputs: paper/figures/*.pdf and paper/generated/*.tex (tables and \\newcommand
macros with the numbers quoted in the text).

Usage: python3 scripts/make_paper_figures.py
"""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "paper" / "data"
FIG = ROOT / "paper" / "figures"
GEN = ROOT / "paper" / "generated"
FAST, SLOW = DATA / "fast_2026-10-28", DATA / "slow_2026-10-23"
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45}
MIGRATION = ["zoltan", "zoltan-h3", "diffusion", "diffusion-h3", "greedy", "greedy-h3"]
# Validated categorical palette (fixed order); identity also carried by hatch/marker and legend.
COL = {"proposed": "#2a78d6", "hybrid-ai": "#eb6834", "best migration": "#1baf7a", "baseline": "#eda100"}
HATCH = {"proposed": "//", "hybrid-ai": "..", "best migration": "xx", "baseline": ""}
MARK = {"proposed": "s", "hybrid-ai": "^", "best migration": "o", "baseline": "D"}
NAME = {"proposed": "SL-HLB (analytic)", "hybrid-ai": "SL-HLB-RL", "best migration": "best migration baseline",
        "baseline": "no balancing"}
INK, MUTED, GRID = "#1f1f1d", "#6b6b66", "#e6e5e0"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "serif"})


def load(path):
    return json.loads(path.read_text())


def walls(rows):
    return [float(x["wall_time"]) for x in rows if isinstance(x.get("wall_time"), (int, float))]


def mci(v):
    """mean and 95 % half-width (t-distribution)."""
    if len(v) < 2:
        return mean(v), 0.0
    return mean(v), T95.get(len(v), 2.0) * stdev(v) / math.sqrt(len(v))


def speedup(base_rows, rows):
    """Speed-up vs baseline with a 95 % CI (delta method on the two means)."""
    bw, bh = mci(walls(base_rows))
    w, h = mci(walls(rows))
    s = bw / w
    rel = math.sqrt((bh / bw) ** 2 + (h / w) ** 2)
    sig = (w + h < bw - bh) or (w - h > bw + bh)
    return s, s * rel, sig


def m(rows, k):
    v = [float(x[k]) for x in rows if isinstance(x.get(k), (int, float))]
    return mean(v) if v else float("nan")


def ladder(root, wl):
    f = "workload1_cluster_comparison.json" if wl == "navier" else "baseline_cluster_comparison.json"
    d = load(root / f)
    return d["results"], d["metadata"]["rank_counts"]


def best_migration(res, r):
    """Fastest migration baseline variant at rank count r (by mean wall time)."""
    cands = [(mean(walls(res[f"{b}_{r}ranks"])), b) for b in MIGRATION if res.get(f"{b}_{r}ranks")]
    return min(cands)[1] if cands else None


def style(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ------------------------------------------------------------------ figures
PREVIEW = None          # set by --preview DIR: also write PNG copies there


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f"{name}.png", dpi=170)

def fig_ladder(numbers):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    series = ["proposed", "hybrid-ai", "best migration"]
    for ax, wl in zip(axes, ["navier", "heat"]):
        res, ranks = ladder(FAST, wl)
        width = 0.26
        for si, s in enumerate(series):
            xs, ys, es = [], [], []
            for ri, r in enumerate(ranks):
                b = best_migration(res, r) if s == "best migration" else s
                sp, e, _ = speedup(res[f"baseline_{r}ranks"], res[f"{b}_{r}ranks"])
                xs.append(ri + (si - 1) * width); ys.append(sp); es.append(e)
            ax.bar(xs, ys, width * 0.92, yerr=es, color=COL[s], hatch=HATCH[s], edgecolor="white", linewidth=0.4,
                   error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK}, label=NAME[s])
        ax.axhline(1.0, color=INK, linewidth=0.8, linestyle="--")
        ax.set_xticks(range(len(ranks)))
        ax.set_xticklabels([str(r) for r in ranks])
        ax.set_xlabel("MPI ranks (3 nodes, ≤16 per node)")
        ax.set_ylabel("speed-up vs no balancing")
        ax.set_title("Navier–Stokes (lid-driven cavity)" if wl == "navier" else "Heat equation (AMR)")
        style(ax)
    axes[0].legend(frameon=False, loc="upper left", ncol=1)
    fig.tight_layout()
    save(fig, "fig_ladder")
    plt.close(fig)


def fig_regime():
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.9), sharex=True)
    for ci, (root, label) in enumerate([(SLOW, "100 Mbit/s switch (300 µs, 10.8 MB/s)"),
                                        (FAST, "college network (65 µs, 87 MB/s)")]):
        for ri, wl in enumerate(["navier", "heat"]):
            ax = axes[ri][ci]
            res, ranks = ladder(root, wl)
            ranks = [r for r in ranks if r <= 48]
            for s in ["proposed", "hybrid-ai", "best migration"]:
                ys = []
                for r in ranks:
                    b = best_migration(res, r) if s == "best migration" else s
                    ys.append(speedup(res[f"baseline_{r}ranks"], res[f"{b}_{r}ranks"])[0])
                ax.plot(range(len(ranks)), ys, color=COL[s], marker=MARK[s], markersize=5, linewidth=1.6, label=NAME[s],
                        markeredgecolor="white", markeredgewidth=0.6)
            ax.axhline(1.0, color=INK, linewidth=0.8, linestyle="--")
            ax.set_xticks(range(len(ranks)))
            ax.set_xticklabels([str(r) for r in ranks])
            ax.set_ylim(0, max(2.0, ax.get_ylim()[1]))
            if ri == 0:
                ax.set_title(label)
            if ci == 0:
                ax.set_ylabel(("Navier–Stokes" if wl == "navier" else "Heat") + "\nspeed-up vs no balancing")
            if ri == 1:
                ax.set_xlabel("MPI ranks")
            style(ax)
    axes[0][0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_regime")
    plt.close(fig)


def fig_tradeoff(numbers):
    d = load(FAST / "ablation.json")["results"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6))
    curve = [("budget-off", "off"), ("budget-0.05", "0.05"), ("proposed", "0.01"), ("budget-0.002", "0.002")]
    for ax, r in zip(axes, [6, 12]):
        base = d[f"navier|baseline|{r}"]
        pts = []
        for lab, txt in curve:
            rows = d[f"navier|{lab}|{r}"]
            sp, e, _ = speedup(base, rows)
            pts.append((m(rows, "final_l2_err"), sp, e, txt))
        numbers[f"tradeoff{r}"] = pts                     # order: off, 0.05, 0.01, 0.002
        line = sorted(pts)
        ax.errorbar([p[0] for p in line], [p[1] for p in line], yerr=[p[2] for p in line], color=COL["proposed"],
                    marker="s", markersize=5, linewidth=1.6, capsize=2, elinewidth=0.6,
                    label="SL-HLB with error budget B (labels: B)")
        for x, y, _, txt in pts:
            ax.annotate(txt, (x, y), textcoords="offset points", xytext=(6, -2), fontsize=6.5, color=INK,
                        ha="left", va="top")
        mo = d[f"navier|migonly|{r}"]
        sp, e, _ = speedup(base, mo)
        lo = min(p[0] for p in pts) / 4
        ax.errorbar([lo], [sp], yerr=[e], color=COL["best migration"], marker="o", markersize=5, capsize=2,
                    elinewidth=0.6, linestyle="none", label="migration only (no error; drawn at left edge)")
        ax.axhline(1.0, color=INK, linewidth=0.8, linestyle="--")
        ax.set_xscale("log")
        ax.set_xlim(lo / 2, max(p[0] for p in pts) * 4)
        ax.set_xlabel("final relative L2 error vs full-resolution run")
        ax.set_ylabel("speed-up vs no balancing")
        ax.set_title(f"Navier–Stokes, {r} ranks", pad=3)
        style(ax)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "fig_tradeoff")
    plt.close(fig)


def fig_strong(numbers):
    d = load(FAST / "strong_scaling.json")
    res, meta = d["results"], d["metadata"]
    ranks = sorted(meta["rank_counts"])
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.9), sharex=True)
    for ax, wl in zip(axes, ["navier", "heat"]):
        for s in ["baseline", "proposed", "hybrid-ai"]:
            ts = [mean(walls(res[f"{wl}|{s}|{r}"])) for r in ranks]
            ref = mean(walls(res[f"{wl}|baseline|{ranks[0]}"]))
            ax.plot(range(len(ranks)), [ref / t for t in ts], color=COL[s], marker=MARK[s], markersize=5, linewidth=1.6,
                    label=NAME[s], markeredgecolor="white", markeredgewidth=0.6)
            numbers[f"strong_{wl}_{s}"] = [ref / t for t in ts]
        ax.plot(range(len(ranks)), [r / ranks[0] for r in ranks], color=MUTED, linewidth=0.8, linestyle=":",
                label="ideal")
        ax.set_xticks(range(len(ranks)))
        ax.set_xticklabels([str(r) for r in ranks])
        ax.set_ylim(0, 4.5)
        ax.set_ylabel(f"speed-up vs {ranks[0]} ranks")
        ax.set_title("Navier–Stokes" if wl == "navier" else "Heat equation")
        style(ax)
    axes[1].set_xlabel("MPI ranks (fixed 12×12 blocks of 256² cells)")
    axes[0].legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, "fig_strong")
    plt.close(fig)


def fig_comm(numbers):
    d = load(FAST / "ablation.json")
    res, ranks = d["results"], sorted(d["metadata"]["rank_counts"])
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
    for ax, wl in zip(axes, ["navier", "heat"]):
        width = 0.36
        for si, (new, old, txt) in enumerate([("baseline", "baseline-legacycomm", "no balancing"),
                                              ("proposed", "legacycomm", "SL-HLB (analytic)")]):
            xs, ys, es = [], [], []
            for ri, r in enumerate(ranks):
                sp, e, sig = speedup(res[f"{wl}|{old}|{r}"], res[f"{wl}|{new}|{r}"])
                xs.append(ri + (si - 0.5) * width); ys.append(sp); es.append(e)
                numbers[f"comm_{wl}_{new}_{r}"] = (sp, e, sig)
            key = "baseline" if new == "baseline" else "proposed"
            ax.bar(xs, ys, width * 0.92, yerr=es, color=COL[key], hatch=HATCH[key], edgecolor="white", linewidth=0.4,
                   error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK}, label=txt)
        ax.axhline(1.0, color=INK, linewidth=0.8, linestyle="--")
        ax.set_xticks(range(len(ranks)))
        ax.set_xticklabels([str(r) for r in ranks])
        ax.set_ylabel("new vs old comm.")
        ax.set_title("Navier–Stokes" if wl == "navier" else "Heat equation")
        ax.set_ylim(0.6, 1.6)
        style(ax)
    axes[1].set_xlabel("MPI ranks")
    axes[0].legend(frameon=False, loc="upper right", ncol=2)
    fig.tight_layout()
    save(fig, "fig_comm")
    plt.close(fig)


def fig_rl(numbers):
    rows = list(csv.DictReader(open(FAST / "online_learning_history.csv")))
    rw = [float(x["mean_reward"]) for x in rows]
    en = [float(x["entropy"]) for x in rows]
    k = 8
    sm = [mean(rw[max(0, i - k + 1):i + 1]) for i in range(len(rw))]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)
    axes[0].plot(range(1, len(rw) + 1), rw, color=GRID, linewidth=0.8)
    axes[0].plot(range(1, len(sm) + 1), sm, color=COL["hybrid-ai"], linewidth=1.6, label=f"moving mean ({k})")
    axes[0].set_ylabel("mean reward per update")
    axes[1].plot(range(1, len(en) + 1), en, color=COL["hybrid-ai"], linewidth=1.6)
    axes[1].axhline(math.log(3), color=MUTED, linewidth=0.8, linestyle=":")
    axes[1].set_ylabel("policy entropy (nats)")
    for ax in axes:
        style(ax)
    axes[1].set_xlabel("online training update (whole campaign)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_rl")
    plt.close(fig)
    q = max(1, len(rw) // 4)
    numbers["rl"] = dict(n=len(rw), q1=mean(rw[:q]), q4=mean(rw[-q:]), e0=en[0], e1=en[-1])


# ------------------------------------------------------------------ tables
def fmt_sp(sp, e, sig):
    return f"{sp:.2f}{'$^{*}$' if sig else ''} $\\pm$ {e:.2f}"


def tab_ladder():
    lines = [r"\begin{tabular}{rlll}", r"\toprule",
             r"Ranks & SL-HLB (analytic) & SL-HLB-RL & best migration baseline \\", r"\midrule"]
    for wl, title in [("navier", "Navier--Stokes"), ("heat", "Heat equation")]:
        res, ranks = ladder(FAST, wl)
        lines.append(rf"\multicolumn{{4}}{{l}}{{\emph{{{title}}}}} \\")
        for r in ranks:
            b = best_migration(res, r)
            cells = [fmt_sp(*speedup(res[f"baseline_{r}ranks"], res[f"{x}_{r}ranks"])) for x in ("proposed", "hybrid-ai", b)]
            cells[2] += f" ({b.replace('-h3', ', H=3')})"
            lines.append(f"{r} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_ladder.tex").write_text("\n".join(lines) + "\n")


def tab_ablation():
    d = load(FAST / "ablation.json")["results"]
    variants = [("proposed", "full SL-HLB"), ("migonly", "migration only"), ("apxonly", "approximation only"),
                ("nogate", "no noise gate"), ("noguard", "no error limit / budget"), ("nocarbon", "no carbon budget"),
                ("oldcarbon", r"old $\alpha$-cap governor")]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Variant & \multicolumn{2}{c}{Navier, 12 ranks} & \multicolumn{2}{c}{Heat, 48 ranks} \\",
             r" & speed-up & final $L_2$ & speed-up & final $L_2$ \\", r"\midrule"]
    for v, txt in variants:
        cells = []
        for wl, r in [("navier", 12), ("heat", 48)]:
            sp, e, sig = speedup(d[f"{wl}|baseline|{r}"], d[f"{wl}|{v}|{r}"])
            l2 = m(d[f"{wl}|{v}|{r}"], "final_l2_err")
            cells += [f"{sp:.2f}{'$^{*}$' if sig else ''}", "0 (exact)" if l2 == 0 else f"{l2:.1e}".replace("e-0", "e-")]
        lines.append(f"{txt} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_ablation.tex").write_text("\n".join(lines) + "\n")


def tab_carbon():
    d = load(FAST / "ablation.json")
    res, ranks = d["results"], sorted(d["metadata"]["rank_counts"])
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"Cell & Governor & coarse block-steps & clean share & CO$_2$ (mg) \\", r"\midrule"]
    for wl in ("navier", "heat"):
        for r in ranks:
            for v, txt in [("proposed", "carbon budget"), ("nocarbon", "none"), ("oldcarbon", r"$\alpha$ cap")]:
                rows = res[f"{wl}|{v}|{r}"]
                c, mid, dty = (m(rows, f"approx_block_steps_{b}") for b in ("clean", "mid", "dirty"))
                tot = c + mid + dty
                lines.append(f"{'N' if wl == 'navier' else 'H'}{r} & {txt} & {tot:.0f} & "
                             f"{(c / tot * 100 if tot else 0):.0f}\\,\\% & {m(rows, 'carbon_grams_rapl') * 1000:.1f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (GEN / "tab_carbon.tex").write_text("\n".join(lines) + "\n")


def sci(x):
    """LaTeX for a relative error: per cent above 1e-3, else a x 10^k."""
    if x >= 1e-3:
        return f"{x * 100:.3g}\\,\\%"
    mant, exp = f"{x:.1e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def macros(numbers):
    out = []

    def cmd(name, val):
        out.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    ghia = list(csv.DictReader(open(FAST / "ghia_validation.csv")))
    du = [float(x["simulated"]) - float(x["ghia"]) for x in ghia if x["profile"].startswith("u")]
    dv = [float(x["simulated"]) - float(x["ghia"]) for x in ghia if x["profile"].startswith("v")]
    cmd("GhiaU", f"{math.sqrt(mean([e * e for e in du])):.4f}")
    cmd("GhiaV", f"{math.sqrt(mean([e * e for e in dv])):.4f}")
    for r in (6, 12):
        for k, key in enumerate(["Off", "Big", "Def", "Small"]):
            l2, sp, e, _ = numbers[f"tradeoff{r}"][k]
            cmd(f"Trade{key}Sp{'Six' if r == 6 else 'Twelve'}", f"{sp:.2f}")
            cmd(f"Trade{key}Err{'Six' if r == 6 else 'Twelve'}", sci(l2))
    for wl in ("navier", "heat"):
        ws = "Nav" if wl == "navier" else "Heat"
        for new in ("baseline", "proposed"):
            for r in (6, 12, 48):
                sp, e, sig = numbers[f"comm_{wl}_{new}_{r}"]
                cmd(f"Comm{ws}{'Base' if new == 'baseline' else 'Prop'}{ {6: 'Six', 12: 'Twelve', 48: 'FortyEight'}[r] }",
                    f"{(sp - 1) * 100:+.0f}\\,\\%")
        for s in ("baseline", "proposed", "hybrid-ai"):
            v = numbers[f"strong_{wl}_{s}"]
            cmd(f"Strong{ws}{ {'baseline': 'Base', 'proposed': 'Prop', 'hybrid-ai': 'RL'}[s] }Max", f"{max(v):.2f}")
    rl = numbers["rl"]
    cmd("RLUpdates", rl["n"]); cmd("RLRewardFirst", f"{rl['q1']:.1f}"); cmd("RLRewardLast", f"{rl['q4']:.1f}")
    cmd("RLEntropyFirst", f"{rl['e0']:.2f}"); cmd("RLEntropyLast", f"{rl['e1']:.2f}")
    (GEN / "numbers.tex").write_text("% generated by scripts/make_paper_figures.py; do not edit\n" + "\n".join(out) + "\n")


def main():
    global PREVIEW
    import sys
    if "--preview" in sys.argv:
        PREVIEW = sys.argv[sys.argv.index("--preview") + 1]
    FIG.mkdir(parents=True, exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    numbers = {}
    fig_ladder(numbers)
    fig_regime()
    fig_tradeoff(numbers)
    fig_strong(numbers)
    fig_comm(numbers)
    fig_rl(numbers)
    tab_ladder()
    tab_ablation()
    tab_carbon()
    macros(numbers)
    print("figures:", ", ".join(sorted(p.name for p in FIG.glob("*.pdf"))))
    print("generated:", ", ".join(sorted(p.name for p in GEN.glob("*.tex"))))


if __name__ == "__main__":
    main()
