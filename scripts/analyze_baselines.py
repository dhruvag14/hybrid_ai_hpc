#!/usr/bin/env python3
"""Generate statistical analysis for SL-HLB baseline comparisons."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "baseline_baremetal_comparison.json" if (ROOT / "baseline_baremetal_comparison.json").exists() else ROOT / "baseline_comparison_raw.json"
STATS_FILE = ROOT / "baseline_baremetal_comparison_stats.json" if (ROOT / "baseline_baremetal_comparison_stats.json").exists() else ROOT / "baseline_comparison_stats.json"
CSV_FILE = ROOT / "baseline_baremetal_comparison_speedup.csv" if (ROOT / "baseline_baremetal_comparison_speedup.csv").exists() else ROOT / "baseline_comparison_speedup.csv"
TABLE_FILE = ROOT / "analysis" / "benchmark_comparison_table.md"
PLOTS_FILE = ROOT / "results" / "figures" / "comparison_plots.pdf"
REPORT_FILE = ROOT / "analysis" / "baseline_comparison_analysis.md"

METRIC = "wall_time"


@dataclass
class ConfigStats:
    balancer: str
    ranks: int
    values: list[float]


def load_results() -> dict:
    with open(RAW_FILE, "r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_numeric(values: list[dict], key: str) -> list[float]:
    result: list[float] = []
    for item in values:
        value = item.get(key)
        if isinstance(value, (int, float)):
            result.append(float(value))
    return result


def compute_config_stats(raw: dict) -> dict[str, dict[str, float]]:
    stats_map: dict[str, dict[str, float]] = {}
    for config, runs in raw["results"].items():
        numeric_fields = defaultdict(list)
        for run in runs:
            for key, value in run.items():
                if key in {"balancer", "ranks", "trial", "steps"}:
                    continue
                if isinstance(value, (int, float)):
                    numeric_fields[key].append(float(value))

        stats_map[config] = {}
        for field, series in numeric_fields.items():
            if not series:
                continue
            stats_map[config][f"{field}_mean"] = mean(series)
            stats_map[config][f"{field}_stdev"] = stdev(series) if len(series) > 1 else 0.0
            stats_map[config][f"{field}_min"] = min(series)
            stats_map[config][f"{field}_max"] = max(series)
            if len(series) > 1:
                sem = stats.sem(series)
                if sem and math.isfinite(sem):
                    ci_low, ci_high = stats.t.interval(0.95, len(series) - 1, loc=mean(series), scale=sem)
                else:
                    ci_low = ci_high = mean(series)
                stats_map[config][f"{field}_ci95_low"] = float(ci_low)
                stats_map[config][f"{field}_ci95_high"] = float(ci_high)
            else:
                stats_map[config][f"{field}_ci95_low"] = series[0]
                stats_map[config][f"{field}_ci95_high"] = series[0]
    return stats_map


def build_speedup_rows(raw: dict, stats_map: dict[str, dict[str, float]]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    balancers = raw["metadata"]["balancers"]
    rank_counts = raw["metadata"]["rank_counts"]

    for ranks in rank_counts:
        baseline_key = f"baseline_{ranks}ranks"
        baseline_stats = stats_map.get(baseline_key, {})
        baseline_time = baseline_stats.get(f"{METRIC}_mean")
        row: dict[str, float] = {"ranks": ranks, "baseline_time": baseline_time if baseline_time is not None else 0.0}
        for balancer in balancers:
            config_key = f"{balancer}_{ranks}ranks"
            config_stats = stats_map.get(config_key, {})
            mean_time = config_stats.get(f"{METRIC}_mean")
            stdev_time = config_stats.get(f"{METRIC}_stdev", 0.0)
            if mean_time is not None:
                row[f"{balancer}_time"] = mean_time
                if baseline_time and baseline_time > 0 and mean_time > 0:
                    row[f"{balancer}_speedup"] = baseline_time / mean_time
                else:
                    row[f"{balancer}_speedup"] = 1.0 if balancer == "baseline" else 0.0
                row[f"{balancer}_stdev"] = stdev_time
        rows.append(row)
    return rows


def anova_by_rank(raw: dict) -> dict[str, dict[str, float]]:
    results = {}
    for ranks in raw["metadata"]["rank_counts"]:
        groups = []
        for balancer in raw["metadata"]["balancers"]:
            key = f"{balancer}_{ranks}ranks"
            vals = extract_numeric(raw["results"].get(key, []), METRIC)
            if vals:
                groups.append(vals)
        if len(groups) > 1 and all(len(g) >= 2 for g in groups):
            try:
                f_stat, p_value = stats.f_oneway(*groups)
                results[str(ranks)] = {
                    "f_stat": float(f_stat) if math.isfinite(f_stat) else 0.0,
                    "p_value": float(p_value) if math.isfinite(p_value) else 1.0,
                }
            except Exception:
                pass
    return results


def pairwise_tests(raw: dict) -> list[dict[str, float]]:
    rows = []
    for ranks in raw["metadata"]["rank_counts"]:
        baseline_key = f"baseline_{ranks}ranks"
        baseline = extract_numeric(raw["results"].get(baseline_key, []), METRIC)
        if len(baseline) < 2:
            continue
        for balancer in [b for b in raw["metadata"]["balancers"] if b != "baseline"]:
            key = f"{balancer}_{ranks}ranks"
            series = extract_numeric(raw["results"].get(key, []), METRIC)
            if len(series) < 2:
                continue
            try:
                t_stat, p_value = stats.ttest_ind(baseline, series, equal_var=False)
                rows.append({
                    "ranks": ranks,
                    "comparison": f"baseline_vs_{balancer}",
                    "baseline_mean": mean(baseline),
                    "other_mean": mean(series),
                    "speedup": mean(baseline) / mean(series) if mean(series) > 0 else 0.0,
                    "t_stat": float(t_stat) if math.isfinite(t_stat) else 0.0,
                    "p_value": float(p_value) if math.isfinite(p_value) else 1.0,
                    "cohens_d": cohen_d(baseline, series),
                })
            except Exception:
                pass
    return rows


def cohen_d(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    mean_a = mean(a)
    mean_b = mean(b)
    var_a = stats.tvar(a)
    var_b = stats.tvar(b)
    pooled = math.sqrt(((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2))
    return 0.0 if pooled == 0 else (mean_a - mean_b) / pooled


def write_stats(stats_map: dict[str, dict[str, float]]) -> None:
    raw = load_results()
    payload = {
        "metadata": raw["metadata"],
        "statistics": stats_map,
        "analysis": {
            "metric": METRIC,
            "anova_by_rank": anova_by_rank(raw),
            "pairwise_tests": pairwise_tests(raw),
        },
    }
    with open(STATS_FILE, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_speedup_csv(rows: list[dict[str, float]], balancers: list[str]) -> None:
    fieldnames = ["ranks", "baseline_time"]
    for balancer in balancers:
        fieldnames.extend([f"{balancer}_time", f"{balancer}_speedup", f"{balancer}_stdev"])

    with open(CSV_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_report(raw: dict, analysis: dict, rows: list[dict[str, float]]) -> None:
    balancers = raw["metadata"]["balancers"]
    rank_counts = raw["metadata"]["rank_counts"]
    lines = []
    lines.append("# Baseline Comparison Statistical Analysis\n")
    lines.append("This report summarizes the baseline comparison experiments from the SL-HLB evaluation.\n")
    lines.append("## Setup\n")
    lines.append(f"- Balancers: {', '.join(balancers)}")
    lines.append(f"- Rank counts: {', '.join(str(r) for r in rank_counts)}")
    lines.append(f"- Trials per configuration: {raw['metadata']['trials_per_config']}")
    lines.append(f"- Steps per trial: {raw['metadata']['steps_per_trial']}\n")

    lines.append("## ANOVA on Wall Time\n")
    for ranks, stats_row in analysis.get("anova_by_rank", {}).items():
        lines.append(f"- {ranks} ranks: F = {stats_row['f_stat']:.4f}, p = {stats_row['p_value']:.4e}")
    lines.append("")

    lines.append("## Pairwise Welch Tests Against Baseline\n")
    lines.append("| Ranks | Comparison | Speedup | t-stat | p-value | Cohen's d |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for row in analysis.get("pairwise_tests", []):
        lines.append(
            f"| {row['ranks']} | {row['comparison']} | {row['speedup']:.3f} | {row['t_stat']:.4f} | {row['p_value']:.4e} | {row['cohens_d']:.3f} |"
        )
    lines.append("")

    lines.append("## Speedup Table\n")
    lines.append("| Ranks | Baseline Time | Proposed Speedup | Diffusion Speedup | Greedy Speedup |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        b_time = f"{row['baseline_time']:.4f}" if row.get('baseline_time') else "N/A"
        lines.append(
            f"| {row['ranks']} | {b_time} | {row.get('proposed_speedup', 0.0):.3f} | {row.get('diffusion_speedup', 0.0):.3f} | {row.get('greedy_speedup', 0.0):.3f} |"
        )
    lines.append("")

    lines.append("## Interpretation\n")
    valid_rows = [r for r in rows if r.get("proposed_speedup") is not None]
    if valid_rows:
        best = max(valid_rows, key=lambda r: r.get("proposed_speedup", 0.0))
        lines.append(
            f"- The strongest observed speedup appears at {best['ranks']} ranks, where proposed speedup is {best.get('proposed_speedup', 0.0):.3f}x."
        )
    lines.append("- Use the p-values above for significance claims in the paper; p < 0.05 indicates statistically significant differences.")

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")


def energy_stats(cfg: dict) -> tuple[float, float, str]:
    """(mean, stdev, label) of the energy to report for one configuration.

    Measured RAPL energy (all node packages) when available; the modelled
    total_energy only as a fallback for runs without RAPL. The modelled value
    is dominated by an assumed per-byte migration cost and contradicted the
    measurements on the cluster (DECISION_LOG D-026).
    """
    rapl = cfg.get("real_rapl_energy_joules_mean")
    if rapl and rapl > 0:
        return rapl, cfg.get("real_rapl_energy_joules_stdev", 0.0) or 0.0, "Measured energy, RAPL (J)"
    return cfg.get("total_energy_mean", 0.0) or 0.0, cfg.get("total_energy_stdev", 0.0) or 0.0, "Modelled energy (J)"


def write_comparison_table(raw: dict, stats_map: dict[str, dict[str, float]], rows: list[dict[str, float]], analysis: dict) -> None:
    balancers = raw["metadata"]["balancers"]
    rank_counts = raw["metadata"]["rank_counts"]
    lines = []
    lines.append("# Benchmark Comparison Table\n")
    lines.append("Phase 1 baseline comparison summary for the SL-HLB paper revision.\n")
    rank_headers = [f"{r}-rank Speedup" for r in rank_counts]
    energy_label = energy_stats(stats_map.get(f"baseline_{rank_counts[0]}ranks", {}))[2]
    lines.append(f"Energy column: {energy_label}.\n")
    lines.append("| Framework | " + " | ".join(rank_headers) + " | Avg Comm Overhead (bytes) | Energy Savings vs. Baseline |")
    lines.append("| --- | " + " | ".join(["---:"] * len(rank_headers)) + " | ---: | ---: |")

    baseline_energy = {r: energy_stats(stats_map.get(f"baseline_{r}ranks", {}))[0] for r in rank_counts}
    for balancer in balancers:
        if balancer == "baseline":
            continue
        cells = [balancer.capitalize()]
        for ranks in rank_counts:
            key = f"{balancer}_{ranks}ranks"
            base_key = f"baseline_{ranks}ranks"
            bal_time = stats_map.get(key, {}).get("wall_time_mean")
            base_time = stats_map.get(base_key, {}).get("wall_time_mean")
            if bal_time and base_time and bal_time > 0:
                cells.append(f"{(base_time / bal_time):.3f}x")
            else:
                cells.append("N/A")
        comm_bytes = [stats_map.get(f"{balancer}_{r}ranks", {}).get("total_bytes_mean", 0.0) for r in rank_counts]
        comm_overhead = mean(comm_bytes) if comm_bytes else 0.0
        energy_savings = []
        for ranks in rank_counts:
            bal_energy = energy_stats(stats_map.get(f"{balancer}_{ranks}ranks", {}))[0]
            base_energy = baseline_energy.get(ranks, 0.0)
            if base_energy and base_energy > 0:
                energy_savings.append((base_energy - bal_energy) / base_energy * 100.0)
        avg_energy_savings = mean(energy_savings) if energy_savings else 0.0
        lines.append(
            f"| {' | '.join(cells)} | {comm_overhead:.1f} | {avg_energy_savings:.2f}% |"
        )

    lines.append("")
    lines.append("## Significance Notes\n")
    for row in analysis.get("pairwise_tests", []):
        if row.get("comparison") == "baseline_vs_proposed" and row.get("p_value", 1.0) < 0.05:
            lines.append(f"- Proposed is significant at {row['ranks']} ranks (p = {row['p_value']:.4e}).")
    TABLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    TABLE_FILE.write_text("\n".join(lines), encoding="utf-8")


def write_combined_pdf(raw: dict, rows: list[dict[str, float]], stats_map: dict[str, dict[str, float]]) -> None:
    balancers = [b for b in raw["metadata"]["balancers"] if b != "baseline"]
    rank_counts = raw["metadata"]["rank_counts"]
    x = range(len(rank_counts))
    width = 0.8 / max(len(balancers), 1)   # bars of one rank group share 0.8 of the slot

    PLOTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(PLOTS_FILE) as pdf:
        # Speedup plot
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for i, balancer in enumerate(balancers):
            speedups = []
            errors = []
            for ranks in rank_counts:
                base = stats_map.get(f"baseline_{ranks}ranks", {}).get("wall_time_mean", 1.0)
                mean_time = stats_map.get(f"{balancer}_{ranks}ranks", {}).get("wall_time_mean", 1.0)
                stdev_time = stats_map.get(f"{balancer}_{ranks}ranks", {}).get("wall_time_stdev", 0.0)
                sp = (base / mean_time) if (base and mean_time and mean_time > 0) else 1.0
                speedups.append(sp)
                errors.append((stdev_time / mean_time) if (mean_time and mean_time > 0) else 0.0)
            ax.bar([v + (i - (len(balancers) - 1) / 2) * width for v in x], speedups, width, yerr=errors, label=balancer.capitalize())
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(r) for r in rank_counts])
        ax.set_xlabel("Ranks")
        ax.set_ylabel("Speedup vs Baseline")
        ax.set_title("Phase 1 Baseline Comparison: Speedup")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Energy plot
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for i, balancer in enumerate(balancers):
            energies = []
            errors = []
            for ranks in rank_counts:
                e_mean, e_sd, energy_label = energy_stats(stats_map.get(f"{balancer}_{ranks}ranks", {}))
                energies.append(e_mean)
                errors.append(e_sd)
            ax.bar([v + (i - (len(balancers) - 1) / 2) * width for v in x], energies, width, yerr=errors, label=balancer.capitalize())
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(r) for r in rank_counts])
        ax.set_xlabel("Ranks")
        ax.set_ylabel(energy_label)
        ax.set_title("Baseline Comparison: Energy")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Migrations plot
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for i, balancer in enumerate(balancers):
            migrations = []
            for ranks in rank_counts:
                migrations.append(stats_map.get(f"{balancer}_{ranks}ranks", {}).get("migrations_mean", 0.0))
            ax.bar([v + (i - (len(balancers) - 1) / 2) * width for v in x], migrations, width, label=balancer.capitalize())
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(r) for r in rank_counts])
        ax.set_xlabel("Ranks")
        ax.set_ylabel("Average Migrations")
        ax.set_title("Phase 1 Baseline Comparison: Migrations")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    raw = load_results()
    stats_map = compute_config_stats(raw)
    rows = build_speedup_rows(raw, stats_map)
    analysis = {
        "metric": METRIC,
        "anova_by_rank": anova_by_rank(raw),
        "pairwise_tests": pairwise_tests(raw),
    }
    payload = {
        "metadata": raw["metadata"],
        "statistics": stats_map,
        "analysis": analysis,
    }
    with open(STATS_FILE, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    write_speedup_csv(rows, raw["metadata"]["balancers"])
    write_comparison_table(raw, stats_map, rows, analysis)
    write_combined_pdf(raw, rows, stats_map)
    write_markdown_report(raw, analysis, rows)
    print(f"Wrote {STATS_FILE}")
    print(f"Wrote {CSV_FILE}")
    print(f"Wrote {TABLE_FILE}")
    print(f"Wrote {PLOTS_FILE}")
    print(f"Wrote {REPORT_FILE}")


if __name__ == "__main__":
    main()
