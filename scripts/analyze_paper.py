#!/usr/bin/env python3
"""
analyze_paper.py
================
Paper tables and figures from the measured results (no modelled values):

  * end-to-end accuracy (final fields vs the full-resolution baseline run)
    for every balancer in the two ladders (workload1_/baseline_cluster_comparison.json)
  * strong scaling: time, speed-up and parallel efficiency (strong_scaling.json)
  * ablation and the accuracy/speed trade-off (ablation.json)

Writes analysis/PAPER_EXPERIMENTS.md and results/figures/fig_strong_scaling.png,
fig_accuracy_tradeoff.png. Missing inputs are reported as "not available".
"""

import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
OUT = ROOT / "analysis" / "PAPER_EXPERIMENTS.md"
# Fixed categorical order (validated palette slots 1-3); identity also carried by markers and legends.
COLORS = {"baseline": "#2a78d6", "proposed": "#eb6834", "hybrid-ai": "#1baf7a"}
MARKERS = {"baseline": "o", "proposed": "s", "hybrid-ai": "^"}


def load(name):
    p = ROOT / name
    return json.loads(p.read_text()) if p.exists() else None


def vals(rows, k):
    return [float(x[k]) for x in rows if isinstance(x.get(k), (int, float))]


def mn(rows, k):
    v = vals(rows, k)
    return mean(v) if v else None


def f(x, fmt="{:.2f}"):
    return fmt.format(x) if x is not None else "n/a"


def accuracy_section(lines):
    lines.append("## 1. End-to-end accuracy of the balancer ladder\n")
    lines.append("Final-field error against the baseline run of the same rank count and trial "
                 "(relative L2 over all cells; heat: T, Navier: u, v). Migration-only balancers "
                 "should be exactly 0 (the solution does not depend on the decomposition).\n")
    for fname, wl in [("workload1_cluster_comparison.json", "Navier"), ("baseline_cluster_comparison.json", "Heat")]:
        d = load(fname)
        if not d:
            lines.append(f"{wl}: not available.\n")
            continue
        res, ranks = d["results"], d["metadata"]["rank_counts"]
        labels = [b for b in d["metadata"]["balancers"] if b != "baseline"]
        lines.append(f"### {wl}\n")
        lines.append("| Ranks | " + " | ".join(f"{b} speed-up / L2" for b in labels) + " |")
        lines.append("|---:|" + "---:|" * len(labels))
        for r in ranks:
            bt = mn(res.get(f"baseline_{r}ranks", []), "wall_time")
            cells = []
            for b in labels:
                rows = res.get(f"{b}_{r}ranks", [])
                t, l2 = mn(rows, "wall_time"), mn(rows, "final_l2_err")
                sp = bt / t if bt and t else None
                cells.append(f"{f(sp)} / {f(l2, '{:.1e}')}")
            lines.append(f"| {r} | " + " | ".join(cells) + " |")
        lines.append("")
        best_config_table(lines, res, ranks, labels)


def best_config_table(lines, res, ranks, labels):
    """Migration baselines in their best configuration (D-043): for each base
    balancer, the faster of its hysteresis variants (e.g. greedy, greedy-h3)
    at each rank count, with the variant named."""
    bases = {}
    for l in labels:
        base = l.rsplit("-h", 1)[0] if l.rsplit("-h", 1)[-1].isdigit() else l
        bases.setdefault(base, []).append(l)
    multi = {b: v for b, v in bases.items() if len(v) > 1}
    if not multi:
        return
    lines.append("Best configuration per migration baseline (fastest variant; speed-up vs baseline):\n")
    lines.append("| Ranks | " + " | ".join(multi) + " |")
    lines.append("|---:|" + "---:|" * len(multi))
    for r in ranks:
        bt = mn(res.get(f"baseline_{r}ranks", []), "wall_time")
        cells = []
        for base, variants in multi.items():
            times = {v: mn(res.get(f"{v}_{r}ranks", []), "wall_time") for v in variants}
            times = {v: t for v, t in times.items() if t}
            if not times or not bt:
                cells.append("n/a")
                continue
            v = min(times, key=times.get)
            cells.append(f"{bt / times[v]:.2f} ({v})")
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    lines.append("")


def strong_section(lines):
    lines.append("## 2. Strong scaling (fixed domain)\n")
    d = load("strong_scaling.json")
    if not d:
        lines.append("Not available (strong_scaling.json missing).\n")
        return
    meta, res = d["metadata"], d["results"]
    ranks = sorted(meta["rank_counts"])
    lines.append(f"Domain fixed at {meta.get('blocks_per_side')} × {meta.get('blocks_per_side')} blocks of "
                 f"{meta.get('block_cells', 128)}² cells, max level {meta.get('max_level', 2)}; "
                 f"{meta['steps_per_trial']} steps, {meta['trials_per_config']} trials. Speed-up S = T(r₀)/T(r), "
                 f"efficiency E = S × r₀ / r, r₀ = {ranks[0]}.\n")
    fig, axes = plt.subplots(len(meta["workloads"]), 2, figsize=(10, 3.6 * len(meta["workloads"])), squeeze=False)
    for wi, wl in enumerate(meta["workloads"]):
        lines.append(f"### {wl}\n")
        lines.append("| Balancer | " + " | ".join(f"{r} ranks" for r in ranks) + " |")
        lines.append("|---|" + "---:|" * len(ranks))
        for b in ["baseline", "proposed", "hybrid-ai"]:
            ts = [mn(res.get(f"{wl}|{b}|{r}", []), "wall_time") for r in ranks]
            if ts[0] is None:
                continue
            sp = [ts[0] / t if t else None for t in ts]
            ef = [s * ranks[0] / r if s else None for s, r in zip(sp, ranks)]
            l2 = [mn(res.get(f"{wl}|{b}|{r}", []), "final_l2_err") for r in ranks]
            lines.append(f"| {b} time (s) | " + " | ".join(f(t, "{:.3f}") for t in ts) + " |")
            lines.append(f"| {b} speed-up | " + " | ".join(f(s) for s in sp) + " |")
            lines.append(f"| {b} efficiency | " + " | ".join(f(e) for e in ef) + " |")
            if b != "baseline":
                lines.append(f"| {b} final L2 | " + " | ".join(f(x, "{:.1e}") for x in l2) + " |")
            xs = [r for r, s in zip(ranks, sp) if s is not None]
            axes[wi][0].plot(xs, [s for s in sp if s is not None], color=COLORS[b], marker=MARKERS[b],
                             markersize=8, linewidth=2, label=b)
            axes[wi][1].plot(xs, [e for e in ef if e is not None], color=COLORS[b], marker=MARKERS[b],
                             markersize=8, linewidth=2, label=b)
        lines.append("")
        axes[wi][0].plot(ranks, [r / ranks[0] for r in ranks], color="#8a8a85", linewidth=1, linestyle="--", label="ideal")
        axes[wi][0].set_title(f"{wl}: speed-up vs {ranks[0]} ranks")
        axes[wi][1].set_title(f"{wl}: parallel efficiency")
        for ax in axes[wi]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(ranks)
            ax.set_xticklabels([str(r) for r in ranks])
            ax.set_xlabel("MPI ranks")
            ax.grid(True, color="#e6e5e0", linewidth=0.8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.legend(frameon=False)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_strong_scaling.png", dpi=150)
    plt.close(fig)
    lines.append("Figure: `results/figures/fig_strong_scaling.png`.\n")


def ablation_section(lines):
    lines.append("## 3. Ablation and accuracy/speed trade-off\n")
    d = load("ablation.json")
    if not d:
        lines.append("Not available (ablation.json missing).\n")
        return
    meta, res = d["metadata"], d["results"]
    labels = meta["configs"]
    rks = sorted(meta["rank_counts"])
    fig, axes = plt.subplots(len(meta["workloads"]), len(rks), figsize=(5.6 * len(rks), 4.2 * len(meta["workloads"])), squeeze=False)
    for wi, wl in enumerate(meta["workloads"]):
        for ri, r in enumerate(rks):
            base = res.get(f"{wl}|baseline|{r}", [])
            bt, be = mn(base, "wall_time"), mn(base, "real_rapl_energy_joules")
            lines.append(f"### {wl}, {r} ranks\n")
            lines.append("| Variant | wall (s) | cv % | speed-up | energy vs baseline | CO₂ (g) | final L2 | migrations | "
                         "approximations | coarse block-steps clean / mid / dirty | gated |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            pts = []
            for l in labels:
                rows = res.get(f"{wl}|{l}|{r}", [])
                w = vals(rows, "wall_time")
                if not w:
                    continue
                t, e, l2 = mean(w), mn(rows, "real_rapl_energy_joules"), mn(rows, "final_l2_err")
                cv = stdev(w) / t * 100 if len(w) > 1 else 0.0
                sp = bt / t if bt else None
                de = (e - be) / be * 100 if e is not None and be else None
                bands = " / ".join(f(mn(rows, f"approx_block_steps_{b}"), "{:.0f}") for b in ("clean", "mid", "dirty"))
                lines.append(f"| {l} | {t:.3f} | {cv:.1f} | {f(sp)} | {f(de, '{:+.1f} %')} | "
                             f"{f(mn(rows, 'carbon_grams_rapl'), '{:.4f}')} | {f(l2, '{:.1e}')} | "
                             f"{f(mn(rows, 'migrations'), '{:.1f}')} | {f(mn(rows, 'approximations'), '{:.1f}')} | "
                             f"{bands} | {f(mn(rows, 'noise_gated'), '{:.1f}')} |")
                if l != "baseline" and sp is not None and l2 is not None:
                    pts.append((l, l2, sp))
            lines.append("")
            ax = axes[wi][ri]
            nonzero = [l2 for _, l2, _ in pts if l2 > 0]
            x0 = (min(nonzero) / 10.0) if nonzero else 1e-6     # position of "exactly 0"
            for k, (l, l2, sp) in enumerate(sorted(pts, key=lambda p: (p[1], p[2]))):
                x = l2 if l2 > 0 else x0
                ax.scatter([x], [sp], s=64, color=COLORS["proposed"], marker="s", edgecolor="#fcfcfb", linewidth=2, zorder=3)
                ax.annotate(l, (x, sp), textcoords="offset points", xytext=(7, 7 if k % 2 == 0 else -11),
                            fontsize=8, color="#3d3d3a")
            ax.axhline(1.0, color="#8a8a85", linewidth=1, linestyle="--")
            ax.axvline(x0 * 3.0, color="#e6e5e0", linewidth=1)
            ax.set_xscale("log")
            ticks = [x0] + [10.0 ** e for e in range(-12, 1) if (nonzero and min(nonzero) <= 10.0 ** e <= max(nonzero) * 10)]
            ax.set_xticks(ticks)
            ax.set_xticklabels(["0 (exact)"] + [f"1e{e}" for e in range(-12, 1)
                                                if (nonzero and min(nonzero) <= 10.0 ** e <= max(nonzero) * 10)])
            ax.set_xlabel("final relative L2 error vs full resolution")
            ax.set_ylabel("speed-up vs baseline")
            ax.set_title(f"{wl}, {r} ranks: accuracy / speed")
            ax.grid(True, color="#e6e5e0", linewidth=0.8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_accuracy_tradeoff.png", dpi=150)
    plt.close(fig)
    lines.append("Figure: `results/figures/fig_accuracy_tradeoff.png` (variants with no measurable error sit at \"0 (exact)\").\n")


def main():
    lines = ["# Paper Experiments (measured)\n",
             "Generated by `scripts/analyze_paper.py` from the run's JSON files. "
             "Every number is a mean over the trials that completed.\n"]
    accuracy_section(lines)
    strong_section(lines)
    ablation_section(lines)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"Wrote: {OUT}")


if __name__ == "__main__":
    main()
