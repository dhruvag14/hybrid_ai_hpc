#!/usr/bin/env python3
"""
run_workload1_experiments.py
============================
Run the Navier-Stokes (lid-driven cavity) benchmark across balancers.

Outputs:
- workload1_baseline_comparison.json
- workload1_baseline_comparison_stats.json
- workload1_baseline_comparison_speedup.csv
"""

import argparse
import csv
import json
import subprocess
import sys
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

BALANCERS_DEFAULT = ["proposed", "baseline", "diffusion", "greedy", "zoltan"]
RANKS_DEFAULT = [4, 8, 16]
TRIALS_DEFAULT = 10
STEPS_DEFAULT = 40
TIMEOUT_SECONDS = 600

from mpi_launch import (BINARY, SLHLB_DIR, baseline_first, clear_refs, mpirun_cmd, parse_metrics, ref_args,
                        train_selector, uses_selection,
                        run_sim, sim_env, split_label, stderr_summary)


def log(msg: str, end: str = "\n") -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", end=end)
    sys.stdout.flush()


def compile_if_needed(skip_compile: bool) -> None:
    if BINARY.exists():
        log(f"Using existing binary: {BINARY}")
        return
    if skip_compile:
        log("ERROR: binary missing and --skip-compile requested")
        sys.exit(1)

    log("Compiling simulator via make all...")
    result = subprocess.run(["make", "all"], cwd=SLHLB_DIR, capture_output=True, text=True, timeout=180)
    if result.returncode != 0:
        log("ERROR: build failed")
        log(result.stdout)
        log(result.stderr)
        sys.exit(1)
    log("Compilation successful")


def run_trial(balancer: str, ranks: int, trial: int, steps: int, workload: str, hostfile: str = "", interface: str = "auto"):
    env = sim_env()
    sim_balancer, extra = split_label(balancer)
    cmd = mpirun_cmd(ranks, [
        "--balancer", sim_balancer,
        "--workload", workload,
        "--steps", str(steps),
        "--seed", str(1000 + trial),  # independent but reproducible trials
    ] + extra + ref_args(balancer, workload, ranks, trial), hostfile, interface, env)

    try:
        log(f"  {balancer:10s} @ {ranks:2d} ranks, trial {trial+1:02d}... ", end="")
        result = run_sim(cmd, TIMEOUT_SECONDS, env)
        if result.returncode != 0:
            log(f"FAIL (exit {result.returncode})")
            if result.stderr:
                for line in stderr_summary(result.stderr).splitlines():
                    log(f"      [STDERR] {line}")
            return None

        m = parse_metrics(result.stdout)
        if not m:
            log("FAIL (no metrics)")
            return None

        m["balancer"] = balancer
        m["ranks"] = ranks
        m["trial"] = trial
        m["steps"] = steps
        m["workload"] = workload
        wt = m.get("wall_time", 0.0)
        log(f"OK (t={wt:.4f}s)")
        return m
    except subprocess.TimeoutExpired:
        log("TIMEOUT")
        return None


def compute_stats(grouped):
    out = {}
    for (bal, ranks), rows in grouped.items():
        if not rows:
            continue
        key = f"{bal}_{ranks}ranks"
        out[key] = {}

        numeric = defaultdict(list)
        for row in rows:
            for k, v in row.items():
                if k in {"balancer", "ranks", "trial", "steps", "workload"}:
                    continue
                if isinstance(v, (int, float)):
                    numeric[k].append(float(v))

        for k, vals in numeric.items():
            if not vals:
                continue
            out[key][f"{k}_mean"] = mean(vals)
            out[key][f"{k}_min"] = min(vals)
            out[key][f"{k}_max"] = max(vals)
            out[key][f"{k}_stdev"] = stdev(vals) if len(vals) > 1 else 0.0
            out[key][f"{k}_samples"] = len(vals)
    return out


def write_outputs(raw_name, grouped, stats, balancers, ranks, trials, steps, workload):
    out_raw = SLHLB_DIR / raw_name
    out_stats = SLHLB_DIR / raw_name.replace(".json", "_stats.json")
    out_csv = SLHLB_DIR / raw_name.replace(".json", "_speedup.csv")

    raw = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "balancers": balancers,
            "rank_counts": ranks,
            "trials_per_config": trials,
            "steps_per_trial": steps,
            "workload": workload,
        },
        "results": {},
    }
    for (bal, r), rows in grouped.items():
        raw["results"][f"{bal}_{r}ranks"] = rows

    out_raw.write_text(json.dumps(raw, indent=2))
    out_stats.write_text(json.dumps({"metadata": raw["metadata"], "statistics": stats}, indent=2))

    baseline_times = {}
    for r in ranks:
        key = f"baseline_{r}ranks"
        if key in stats:
            baseline_times[r] = stats[key].get("wall_time_mean")

    fieldnames = ["ranks"]
    for bal in balancers:
        fieldnames += [f"{bal}_time", f"{bal}_speedup", f"{bal}_stdev"]

    rows = []
    for r in ranks:
        row = {"ranks": r}
        btime = baseline_times.get(r)
        for bal in balancers:
            key = f"{bal}_{r}ranks"
            if key not in stats:
                continue
            t = stats[key].get("wall_time_mean")
            sd = stats[key].get("wall_time_stdev", 0.0)
            row[f"{bal}_time"] = t
            row[f"{bal}_stdev"] = sd
            row[f"{bal}_speedup"] = (btime / t) if (btime and t and t > 0.0) else None
        rows.append(row)

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    log(f"Wrote: {out_raw.name}")
    log(f"Wrote: {out_stats.name}")
    log(f"Wrote: {out_csv.name}")


def main():
    parser = argparse.ArgumentParser(description="Run workload #1 baseline comparisons")
    parser.add_argument("--ranks", nargs="+", type=int, default=RANKS_DEFAULT)
    parser.add_argument("--balancers", nargs="+", default=BALANCERS_DEFAULT)
    parser.add_argument("--trials", type=int, default=TRIALS_DEFAULT)
    parser.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    parser.add_argument("--workload", type=str, default="navier")
    parser.add_argument("--output", type=str, default="workload1_baseline_comparison.json")
    parser.add_argument("--hostfile", type=str, default="", help="Path to OpenMPI hostfile for multi-node execution")
    parser.add_argument("--interface", type=str, default="auto",
                        help="MPI TCP interface: 'auto' = cluster subnet from the hostfile, or a NIC name / CIDR")
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args()

    compile_if_needed(args.skip_compile)

    grouped = defaultdict(list)
    log("Starting workload-1 baseline comparison")
    log(f"  Workload: {args.workload}")
    log(f"  Balancers: {args.balancers}")
    log(f"  Ranks: {args.ranks}")
    log(f"  Trials: {args.trials}, Steps: {args.steps}")
    if args.hostfile:
        log(f"  Multi-node Hostfile: {args.hostfile} (Interface: {args.interface})")

    for r in args.ranks:
        log(f"Rank count: {r}")
        for bal in baseline_first(args.balancers):
            if uses_selection(*split_label(bal)):
                train_selector(args.workload, r, args.steps, args.hostfile, args.interface, split_label(bal)[1], log)
            for t in range(args.trials):
                res = run_trial(bal, r, t, args.steps, args.workload, args.hostfile, args.interface)
                if res is not None:
                    grouped[(bal, r)].append(res)
        clear_refs(args.workload, r)

    stats = compute_stats(grouped)
    write_outputs(args.output, grouped, stats, args.balancers, args.ranks, args.trials, args.steps, args.workload)


if __name__ == "__main__":
    main()
