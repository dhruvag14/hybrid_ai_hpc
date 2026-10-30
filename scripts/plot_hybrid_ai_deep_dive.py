#!/usr/bin/env python3
"""
plot_hybrid_ai_deep_dive.py
===========================
Figures and a report on the adaptive components, computed ONLY from the
run's own measured results (no default or fallback numbers):

1. results/figures/fig_hybrid_ai_actions.png
   hybrid-ai decisions per rank count (migrate / approximate / no action)
2. results/figures/fig_approx_error.png
   measured approximation error (shadow steps) for proposed and hybrid-ai
3. results/figures/fig_online_learning.png
   online-learning history: mean reward and loss per training trigger
4. analysis/hybrid_ai_deep_dive_report.md

Missing data is reported as "not available", never filled in. (The previous
version inserted constant values such as a 14.8 % PINN share and fixed
"observed" residuals; removed 2026-10-22, DECISION_LOG D-034.)
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
STATS = {
    "navier": [ROOT / "workload1_cluster_comparison_stats.json", ROOT / "workload1_baremetal_comparison_stats.json"],
    "heat": [ROOT / "baseline_cluster_comparison_stats.json", ROOT / "baseline_baremetal_comparison_stats.json"],
}
OUT_DIR = ROOT / "results" / "figures"
REPORT_FILE = ROOT / "analysis" / "hybrid_ai_deep_dive_report.md"
HISTORY_FILE = ROOT / "results" / "online_learning_history.csv"


def load_stats(workload: str) -> dict:
    for p in STATS[workload]:
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8")).get("statistics", {})
            except (OSError, ValueError):
                pass
    return {}


def configs(stats: dict, balancer: str) -> list[tuple[int, dict]]:
    out = []
    prefix = f"{balancer}_"
    for key, val in stats.items():
        if key.startswith(prefix) and key.endswith("ranks"):
            try:
                out.append((int(key[len(prefix):-len("ranks")]), val))
            except ValueError:
                continue
    return sorted(out)


def fmt(v, spec=".3g"):
    return format(v, spec) if isinstance(v, (int, float)) else "not available"


def plot_actions(all_stats: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    drawn = False
    for ax, wl in zip(axes, ("heat", "navier")):
        rows = configs(all_stats[wl], "hybrid-ai")
        if not rows:
            ax.set_title(f"{wl}: no hybrid-ai results")
            ax.axis("off")
            continue
        ranks = [r for r, _ in rows]
        x = range(len(ranks))
        mig = [v.get("action_migrations_mean", 0.0) for _, v in rows]
        apx = [v.get("action_approx_mean", 0.0) for _, v in rows]
        none = [v.get("action_none_mean", 0.0) for _, v in rows]
        ax.bar(x, mig, label="migrate")
        ax.bar(x, apx, bottom=mig, label="approximate")
        ax.bar(x, none, bottom=[a + b for a, b in zip(mig, apx)], label="no action")
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(r) for r in ranks])
        ax.set_xlabel("MPI ranks")
        ax.set_ylabel("decisions per run (mean)")
        ax.set_title(f"hybrid-ai decisions: {wl}")
        ax.legend(fontsize=8)
        drawn = True
    fig.tight_layout()
    if drawn:
        fig.savefig(OUT_DIR / "fig_hybrid_ai_actions.png")
        print(f"Wrote: {OUT_DIR / 'fig_hybrid_ai_actions.png'}")
    plt.close(fig)


def plot_approx_error(all_stats: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    drawn = False
    for ax, wl in zip(axes, ("heat", "navier")):
        limit = None
        for bal in ("proposed", "hybrid-ai"):
            rows = [(r, v) for r, v in configs(all_stats[wl], bal) if v.get("approx_error_samples_mean", 0) > 0]
            if not rows:
                continue
            ax.plot([r for r, _ in rows], [v["approx_error_mean_mean"] for _, v in rows], marker="o", label=bal)
            limit = rows[0][1].get("error_limit_mean", limit)
            drawn = True
        if limit:
            ax.axhline(limit, linestyle="--", color="grey", label="error limit")
        ax.set_xlabel("MPI ranks")
        ax.set_ylabel("relative error per step (measured)")
        ax.set_title(f"approximation error: {wl}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    if drawn:
        fig.savefig(OUT_DIR / "fig_approx_error.png")
        print(f"Wrote: {OUT_DIR / 'fig_approx_error.png'}")
    plt.close(fig)


def read_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    with open(HISTORY_FILE, newline="", encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            try:
                rows.append({k: float(v) for k, v in r.items() if k != "timestamp"})
            except (TypeError, ValueError):
                continue
        return rows


def plot_learning(history: list[dict]) -> None:
    if not history:
        return
    fig, ax1 = plt.subplots(figsize=(7, 4), dpi=150)
    idx = range(1, len(history) + 1)
    ax1.plot(idx, [h["mean_reward"] for h in history], marker="o", label="mean reward")
    ax1.set_xlabel("training trigger")
    ax1.set_ylabel("mean reward (measured outcomes)")
    ax2 = ax1.twinx()
    ax2.plot(idx, [h["total_loss"] for h in history], color="tab:red", marker=".", label="loss")
    ax2.set_ylabel("loss")
    ax1.set_title("Online learning history")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_online_learning.png")
    plt.close(fig)
    print(f"Wrote: {OUT_DIR / 'fig_online_learning.png'}")


def write_report(all_stats: dict, history: list[dict]) -> None:
    lines = ["# Adaptive Components: Measured Behaviour\n",
             "Every number below is computed from this run's result files. "
             "Approximation = computing a block one AMR level coarser; its error is the "
             "relative L2 difference to a full-resolution shadow step.\n"]
    for wl in ("heat", "navier"):
        lines.append(f"## {wl}\n")
        lines.append("| Ranks | Balancer | Migrations | Approximations | Approx. error (mean) | Error samples | "
                     "hybrid-ai migrate / approx / none |")
        lines.append("| ---: | --- | ---: | ---: | ---: | ---: | --- |")
        any_row = False
        for bal in ("proposed", "hybrid-ai"):
            for r, v in configs(all_stats[wl], bal):
                any_row = True
                acts = (f"{fmt(v.get('action_migrations_mean'), '.1f')} / {fmt(v.get('action_approx_mean'), '.1f')} / "
                        f"{fmt(v.get('action_none_mean'), '.1f')}") if bal == "hybrid-ai" else ""
                lines.append(f"| {r} | {bal} | {fmt(v.get('migrations_mean'), '.1f')} | "
                             f"{fmt(v.get('approximations_mean'), '.1f')} | {fmt(v.get('approx_error_mean_mean'), '.3e')} | "
                             f"{fmt(v.get('approx_error_samples_mean'), '.1f')} | {acts} |")
        if not any_row:
            lines.append("| not available | | | | | | |")
        lines.append("")
    lines.append("## Online learning\n")
    if history:
        lines.append(f"- Training triggers: {len(history)}")
        lines.append(f"- Mean reward, first / last trigger: {history[0]['mean_reward']:.3f} / {history[-1]['mean_reward']:.3f}")
        last = history[-1]
        lines.append(f"- Action counts in the last training batch, by strategy: "
                     " / ".join(f"{k[4:]} {v:.0f}" for k, v in last.items() if k.startswith("act_")))
    else:
        lines.append("- not available (no online_learning_history.csv)")
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote: {REPORT_FILE}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_stats = {wl: load_stats(wl) for wl in ("heat", "navier")}
    history = read_history()
    plot_actions(all_stats)
    plot_approx_error(all_stats)
    plot_learning(history)
    write_report(all_stats, history)


if __name__ == "__main__":
    main()
