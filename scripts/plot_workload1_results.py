#!/usr/bin/env python3
"""Generate workload #1 plots for Section 4 from benchmark and alpha-sweep artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent.parent
STATS_FILE = ROOT / "workload1_baremetal_comparison_stats.json" if (ROOT / "workload1_baremetal_comparison_stats.json").exists() else ROOT / "workload1_baseline_comparison_stats.json"
ALPHA_FILE = ROOT / "workload1_alpha_sweep.json"
OUT_DIR = ROOT / "results" / "figures"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_cfg(stats_map: dict, balancer: str, ranks: int) -> dict:
    return stats_map.get(f"{balancer}_{ranks}ranks", {})


def fig_speedup(stats_payload: dict, out_path: Path) -> None:
    stats_map = stats_payload["statistics"]
    meta = stats_payload["metadata"]
    ranks = meta["rank_counts"]
    balancers = [b for b in meta["balancers"] if b != "baseline"]

    plt.figure(figsize=(8.2, 4.8))
    for bal in balancers:
        xs = []
        ys = []
        for r in ranks:
            b = get_cfg(stats_map, "baseline", r).get("wall_time_mean")
            o = get_cfg(stats_map, bal, r).get("wall_time_mean")
            if isinstance(b, (int, float)) and isinstance(o, (int, float)) and o > 0:
                xs.append(r)
                ys.append(b / o)
        if xs:
            plt.plot(xs, ys, marker="o", linewidth=2, label=bal.capitalize())

    plt.axhline(1.0, color="#7f7f7f", linestyle="--", linewidth=1)
    plt.xlabel("MPI ranks")
    plt.ylabel("Speedup vs baseline")
    plt.title("Workload #1: Balancer Speedup vs Baseline")
    plt.grid(True, linestyle=":", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def fig_stability(stats_payload: dict, out_path: Path) -> None:
    stats_map = stats_payload["statistics"]
    meta = stats_payload["metadata"]
    ranks = meta["rank_counts"]
    balancers = [b for b in meta["balancers"] if b != "baseline"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharex=True)

    for bal in balancers:
        xs = []
        residual = []
        div = []
        for r in ranks:
            cfg = get_cfg(stats_map, bal, r)
            rv = cfg.get("workload_residual_mean")
            dv = cfg.get("workload_divergence_mean")
            if isinstance(rv, (int, float)) and isinstance(dv, (int, float)):
                xs.append(r)
                residual.append(rv)
                div.append(dv)

        if xs:
            axes[0].plot(xs, residual, marker="o", linewidth=2, label=bal.capitalize())
            axes[1].plot(xs, div, marker="o", linewidth=2, label=bal.capitalize())

    axes[0].set_title("Residual Proxy")
    axes[0].set_xlabel("MPI ranks")
    axes[0].set_ylabel("Average residual")
    axes[0].grid(True, linestyle=":", alpha=0.4)

    axes[1].set_title("Divergence Proxy")
    axes[1].set_xlabel("MPI ranks")
    axes[1].set_ylabel("Average abs(div)")
    axes[1].grid(True, linestyle=":", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=max(2, len(labels)),
            frameon=True,
            fontsize=9,
        )
    fig.suptitle("Workload #1: Stability Proxies Across Balancers", y=0.98)
    fig.tight_layout(rect=(0, 0.10, 1, 0.92))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_alpha(alpha_payload: dict, out_path: Path) -> None:
    rows = alpha_payload.get("results", [])
    if not rows:
        plt.figure(figsize=(6, 4))
        plt.title("No alpha-sweep data available")
        plt.tight_layout()
        plt.savefig(out_path, dpi=180)
        plt.close()
        return

    by_rank = {}
    for row in rows:
        r = row.get("ranks")
        if not isinstance(r, int):
            continue
        by_rank.setdefault(r, []).append(row)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8))

    for r in sorted(by_rank):
        series = sorted(by_rank[r], key=lambda x: float(x.get("alpha", 0.0)))
        alphas = [float(x.get("alpha", 0.0)) for x in series]
        walls = [float(x.get("wall_time", 0.0)) for x in series]
        divs = [float(x.get("workload_divergence", 0.0)) for x in series]

        axes[0].plot(alphas, walls, marker="o", linewidth=2, label=f"{r} ranks")
        axes[1].plot(alphas, divs, marker="o", linewidth=2, label=f"{r} ranks")

    axes[0].set_title("Alpha vs Runtime")
    axes[0].set_xlabel("Alpha")
    axes[0].set_ylabel("Wall time (s)")
    axes[0].grid(True, linestyle=":", alpha=0.4)

    axes[1].set_title("Alpha vs Divergence")
    axes[1].set_xlabel("Alpha")
    axes[1].set_ylabel("Average abs(div)")
    axes[1].grid(True, linestyle=":", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=max(2, len(labels)),
            frameon=True,
            fontsize=9,
        )
    fig.suptitle("Workload #1: Alpha Sweep Characterization", y=0.98)
    fig.tight_layout(rect=(0, 0.10, 1, 0.92))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stats_payload = load_json(STATS_FILE)
    alpha_payload = load_json(ALPHA_FILE) if ALPHA_FILE.exists() else {"results": []}

    p1 = OUT_DIR / "workload1_speedup_vs_rank.png"
    p2 = OUT_DIR / "workload1_stability_proxies.png"
    p3 = OUT_DIR / "workload1_alpha_sweep.png"
    pdf = OUT_DIR / "workload1_plots.pdf"

    fig_speedup(stats_payload, p1)
    fig_stability(stats_payload, p2)
    fig_alpha(alpha_payload, p3)

    with PdfPages(pdf) as handle:
        for p in [p1, p2, p3]:
            img = plt.imread(p)
            fig = plt.figure(figsize=(10, 5.5))
            plt.imshow(img)
            plt.axis("off")
            handle.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(f"Wrote: {p1}")
    print(f"Wrote: {p2}")
    print(f"Wrote: {p3}")
    print(f"Wrote: {pdf}")


if __name__ == "__main__":
    main()
