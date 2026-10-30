#!/usr/bin/env python3
"""Analyze the Navier-Stokes (lid-driven cavity, Re=100) benchmark outputs.

All text is generated from the measured results; no canned conclusions
(the former "Section 4 draft" prose was removed, DECISION_LOG D-034)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "workload1_baremetal_comparison.json" if (ROOT / "workload1_baremetal_comparison.json").exists() else ROOT / "workload1_baseline_comparison.json"
STATS_FILE = ROOT / "workload1_baremetal_comparison_stats.json" if (ROOT / "workload1_baremetal_comparison_stats.json").exists() else ROOT / "workload1_baseline_comparison_stats.json"
ALPHA_FILE = ROOT / "workload1_alpha_sweep.json"
TABLE_FILE = ROOT / "analysis" / "workload1_comparison_table.md"
REPORT_FILE = ROOT / "analysis" / "workload1_validation_analysis.md"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def extract_metric(runs: list[dict], key: str) -> list[float]:
    vals: list[float] = []
    for run in runs:
        value = run.get(key)
        if isinstance(value, (int, float)):
            vals.append(float(value))
    return vals


def cohen_d(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    va = stats.tvar(a)
    vb = stats.tvar(b)
    denom = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if denom == 0:
        return 0.0
    return (mean(a) - mean(b)) / denom


def anova_by_rank(raw: dict) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    rank_counts = raw["metadata"]["rank_counts"]
    balancers = raw["metadata"]["balancers"]

    for ranks in rank_counts:
        groups: list[list[float]] = []
        kept: list[str] = []
        for bal in balancers:
            key = f"{bal}_{ranks}ranks"
            runs = raw["results"].get(key, [])
            series = extract_metric(runs, "wall_time")
            if len(series) >= 2:
                groups.append(series)
                kept.append(bal)

        if len(groups) >= 2:
            f_stat, p_value = stats.f_oneway(*groups)
            out[str(ranks)] = {
                "f_stat": float(f_stat),
                "p_value": float(p_value),
                "groups": kept,
            }
    return out


def pairwise_vs_baseline(raw: dict) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    rank_counts = raw["metadata"]["rank_counts"]
    balancers = [b for b in raw["metadata"]["balancers"] if b != "baseline"]

    for ranks in rank_counts:
        base_key = f"baseline_{ranks}ranks"
        baseline = extract_metric(raw["results"].get(base_key, []), "wall_time")
        if len(baseline) < 2:
            continue

        for bal in balancers:
            key = f"{bal}_{ranks}ranks"
            series = extract_metric(raw["results"].get(key, []), "wall_time")
            if len(series) < 2:
                continue
            t_stat, p_value = stats.ttest_ind(baseline, series, equal_var=False)
            rows.append(
                {
                    "ranks": ranks,
                    "comparison": f"baseline_vs_{bal}",
                    "speedup": mean(baseline) / mean(series),
                    "t_stat": float(t_stat),
                    "p_value": float(p_value),
                    "cohens_d": cohen_d(baseline, series),
                }
            )
    return rows


def read_stats_means(stats_payload: dict, metric: str) -> dict[str, float]:
    stats_map = stats_payload.get("statistics", {})
    out: dict[str, float] = {}
    for cfg, values in stats_map.items():
        key = f"{metric}_mean"
        if key in values:
            out[cfg] = float(values[key])
    return out


def write_table(raw: dict, stats_payload: dict) -> None:
    ranks = raw["metadata"]["rank_counts"]
    balancers = [b for b in raw["metadata"]["balancers"] if b != "baseline"]
    stats_map = stats_payload["statistics"]

    lines: list[str] = []
    lines.append("# Workload #1 Comparison Table\n")
    lines.append("Lid-driven cavity Navier-Stokes (Re=100, artificial compressibility, AMR): wall-time speedup vs baseline.\n")
    rank_headers = [f"{r}-rank Speedup" for r in ranks]
    header = "| Framework | " + " | ".join(rank_headers) + " | Residual (avg) | Divergence (avg) |"
    sep = "| --- | " + " | ".join(["---:"] * len(rank_headers)) + " | ---: | ---: |"
    lines.append(header)
    lines.append(sep)

    for bal in balancers:
        row = [bal.capitalize()]
        residual_vals: list[float] = []
        div_vals: list[float] = []
        for r in ranks:
            bkey = f"baseline_{r}ranks"
            okey = f"{bal}_{r}ranks"
            if bkey in stats_map and okey in stats_map:
                b = stats_map[bkey].get("wall_time_mean")
                o = stats_map[okey].get("wall_time_mean")
                sp = (b / o) if (b and o and o > 0) else 0.0
                row.append(f"{sp:.3f}x")
                if "workload_residual_mean" in stats_map[okey]:
                    residual_vals.append(float(stats_map[okey]["workload_residual_mean"]))
                if "workload_divergence_mean" in stats_map[okey]:
                    div_vals.append(float(stats_map[okey]["workload_divergence_mean"]))
            else:
                row.append("n/a")

        avg_res = mean(residual_vals) if residual_vals else float("nan")
        avg_div = mean(div_vals) if div_vals else float("nan")
        row.append(f"{avg_res:.6f}" if not math.isnan(avg_res) else "n/a")
        row.append(f"{avg_div:.6f}" if not math.isnan(avg_div) else "n/a")
        line_cells = [row[0]]
        line_cells.extend(row[1:1 + len(ranks)])
        line_cells.append(row[-2])
        line_cells.append(row[-1])
        lines.append("| " + " | ".join(line_cells) + " |")

    TABLE_FILE.write_text("\n".join(lines), encoding="utf-8")


def write_report(raw: dict, stats_payload: dict, anova: dict, pairwise: list[dict]) -> None:
    ranks = raw["metadata"]["rank_counts"]
    steps = raw["metadata"].get("steps_per_trial")
    trials = raw["metadata"].get("trials_per_config")
    balancers = raw["metadata"]["balancers"]

    lines: list[str] = []
    lines.append("# Workload #1 Validation Analysis\n")
    lines.append("Measured results of the Navier-Stokes benchmark. The solver is validated separately against Ghia et al. (1982); see results/ghia_validation.csv.\n")
    lines.append("## Setup\n")
    lines.append(f"- Balancers: {', '.join(balancers)}")
    lines.append(f"- Rank counts: {', '.join(str(r) for r in ranks)}")
    lines.append(f"- Trials per configuration: {trials}")
    lines.append(f"- Steps per trial: {steps}\n")

    lines.append("## ANOVA on Wall Time\n")
    if anova:
        for rank, row in anova.items():
            lines.append(f"- {rank} ranks: F = {row['f_stat']:.4f}, p = {row['p_value']:.4e}")
    else:
        lines.append("- Insufficient multi-rank/multi-sample data for ANOVA in this pass.")
    lines.append("")

    lines.append("## Pairwise Welch Tests Against Baseline\n")
    lines.append("| Ranks | Comparison | Speedup | t-stat | p-value | Cohen's d |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for row in pairwise:
        lines.append(
            f"| {row['ranks']} | {row['comparison']} | {row['speedup']:.3f} | {row['t_stat']:.4f} | {row['p_value']:.4e} | {row['cohens_d']:.3f} |"
        )
    if not pairwise:
        lines.append("| n/a | n/a | n/a | n/a | n/a | n/a |")
    lines.append("")

    stats_map = stats_payload.get("statistics", {})
    lines.append("## Measured Energy (RAPL, all node packages)\n")
    lines.append("Energy change vs baseline at the same rank count; carbon from measured "
                 "energy × mean grid intensity (`carbon_grams_rapl`). The modelled "
                 "`total_energy`/`carbon_grams` are not used (DECISION_LOG D-026).\n")
    lines.append("| Ranks | Balancer | Energy (J) | vs baseline | Carbon (g, RAPL) |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    any_rapl = False
    for r in ranks:
        base = stats_map.get(f"baseline_{r}ranks", {}).get("real_rapl_energy_joules_mean")
        for bal in balancers:
            cfg = stats_map.get(f"{bal}_{r}ranks", {})
            e = cfg.get("real_rapl_energy_joules_mean")
            if not isinstance(e, (int, float)) or e <= 0:
                continue
            any_rapl = True
            delta = f"{(e - base) / base * 100.0:+.1f} %" if isinstance(base, (int, float)) and base > 0 else "n/a"
            co2 = cfg.get("carbon_grams_rapl_mean")
            co2_s = f"{co2:.4f}" if isinstance(co2, (int, float)) else "n/a"
            lines.append(f"| {r} | {bal} | {e:.1f} | {delta} | {co2_s} |")
    if not any_rapl:
        lines.append("| n/a | RAPL not available in these results | | | |")
    lines.append("")

    lines.append("## Physics Diagnostics (mean |div u|, mean |du| per cell update)\n")
    for r in ranks:
        key = f"proposed_{r}ranks"
        if key not in stats_map:
            continue
        res = stats_map[key].get("workload_residual_mean")
        div = stats_map[key].get("workload_divergence_mean")
        if isinstance(res, (int, float)) and isinstance(div, (int, float)):
            lines.append(f"- Proposed @ {r} ranks: residual={res:.6f}, divergence={div:.6f}")
    lines.append("")

    lines.append("## Notes\n")
    lines.append(f"- Trials per configuration: {trials}. Differences within one standard deviation are not significant.")

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    raw = load_json(RAW_FILE)
    stats_payload = load_json(STATS_FILE)

    anova = anova_by_rank(raw)
    pairwise = pairwise_vs_baseline(raw)

    write_table(raw, stats_payload)
    write_report(raw, stats_payload, anova, pairwise)

    print(f"Wrote: {TABLE_FILE}")
    print(f"Wrote: {REPORT_FILE}")


if __name__ == "__main__":
    main()
