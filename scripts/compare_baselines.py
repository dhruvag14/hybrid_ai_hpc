#!/usr/bin/env python3
"""
compare_baselines.py
====================
Orchestrate comprehensive baseline comparison experiments for SL-HLB paper.

This script runs all 4 load balancing strategies (Proposed, Baseline, Diffusion, Greedy)
across multiple rank counts (4, 8, 16) with statistical repetition (10 trials each).

Usage:
    python3 compare_baselines.py [--ranks 4 8 16] [--trials 10] [--steps 40] [--output results.json]

Output:
    - baseline_comparison_raw.json: All raw metrics per trial
    - baseline_comparison_stats.json: Mean, std dev, 95% CI per configuration
    - baseline_comparison_speedup.csv: Speedup summary table
    (figures are produced afterwards by analyze_baselines.py)

Metrics Collected:
    - Wall-clock time (speedup calculation)
    - Total energy (compute, migrate, approximation)
    - Migration count and rate
    - Approximation count
    - Physical accuracy (L2 error)
    - CPU utilization
    - Carbon emissions
    - State transitions
"""

import json
import csv
import subprocess
import sys
import os
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev, quantiles
from datetime import datetime
import argparse

# Configuration
BALANCERS = ["hybrid-ai", "proposed", "zoltan", "baseline", "diffusion", "greedy"]
RANK_COUNTS = [4, 8, 16]
DEFAULT_TRIALS = 10
DEFAULT_STEPS = 40
DEFAULT_WORKLOAD = "heat"

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Run baseline comparison experiments")
parser.add_argument("--ranks", nargs='+', type=int, default=RANK_COUNTS,
                    help=f"Rank counts to test (default: {RANK_COUNTS})")
parser.add_argument("--balancers", nargs='+', default=BALANCERS,
                    help=f"Balancers to test (default: {BALANCERS})")
parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS,
                    help=f"Number of trials per configuration (default: {DEFAULT_TRIALS})")
parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                    help=f"Simulation steps per run (default: {DEFAULT_STEPS})")
parser.add_argument("--workload", type=str, default=DEFAULT_WORKLOAD,
                    help="Workload type (heat or navier, default: heat)")
parser.add_argument("--output", type=str, default="baseline_comparison_raw.json",
                    help="Output JSON file for raw results")
parser.add_argument("--hostfile", type=str, default="", help="Path to OpenMPI hostfile for multi-node execution")
parser.add_argument("--interface", type=str, default="auto",
                    help="MPI TCP interface: 'auto' = cluster subnet from the hostfile, or a NIC name / CIDR")
parser.add_argument("--skip-compile", action="store_true", help="Skip compilation step")

args = parser.parse_args()
RANK_COUNTS = args.ranks
BALANCERS = args.balancers
TRIALS = args.trials
STEPS = args.steps
WORKLOAD = args.workload
HOSTFILE = args.hostfile
INTERFACE = args.interface
OUTPUT_RAW = args.output
OUTPUT_STATS = OUTPUT_RAW.replace(".json", "_stats.json")
OUTPUT_CSV = OUTPUT_RAW.replace(".json", "_speedup.csv")

# Derived paths
from mpi_launch import (BINARY, SLHLB_DIR, baseline_first, clear_refs, mpirun_cmd, ref_args, run_sim, sim_env,
                        train_selector, uses_selection,
                        split_label, stderr_summary)

def log(msg, end="\n"):
    """Print timestamped log message."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", end=end)
    sys.stdout.flush()

def compile_simulator():
    """Compile the SL-HLB simulator via Makefile."""
    log("Compiling simulator via make all...")
    try:
        result = subprocess.run(["make", "all"], cwd=SLHLB_DIR, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            log(f"ERROR: Compilation failed")
            log(f"STDOUT:\n{result.stdout}")
            log(f"STDERR:\n{result.stderr}")
            sys.exit(1)
        log("Compilation successful ✓")
    except Exception as e:
        log(f"ERROR: {e}")
        sys.exit(1)

def run_experiment(balancer, ranks, trial, steps):
    """
    Run a single experiment.
    
    Returns: dict with parsed metrics or None on failure
    """
    env = sim_env()
    sim_balancer, extra = split_label(balancer)
    cmd = mpirun_cmd(ranks, [
        "--balancer", sim_balancer,
        "--workload", WORKLOAD,
        "--steps", str(steps),
        "--seed", str(1000 + trial),  # independent but reproducible trials
    ] + extra + ref_args(balancer, WORKLOAD, ranks, trial), HOSTFILE, INTERFACE, env)

    try:
        log(f"  {balancer:10s} @ {ranks:2d} ranks, trial {trial+1}/{TRIALS}... ", end="")
        sys.stdout.flush()
        result = run_sim(cmd, 600, env)
        
        if result.returncode != 0:
            log(f"FAIL (exit code {result.returncode})")
            if result.stderr:
                for line in stderr_summary(result.stderr).splitlines():
                    log(f"      [STDERR] {line}")
            return None
        
        # Parse metrics from output
        metrics = parse_metrics(result.stdout)
        if not metrics:
            log("FAIL (no metrics parsed)")
            return None
        
        metrics['balancer'] = balancer
        metrics['ranks'] = ranks
        metrics['trial'] = trial
        metrics['steps'] = steps
        
        log(f"OK (t={metrics['wall_time']:.4f}s)")
        return metrics
        
    except subprocess.TimeoutExpired:
        log(f"TIMEOUT")
        return None
    except Exception as e:
        log(f"ERROR: {e}")
        return None

def parse_metrics(output):
    """Parse METRIC_* lines from stdout."""
    metrics = {}
    for line in output.split('\n'):
        if line.startswith("METRIC_"):
            parts = line.split(': ', 1)
            if len(parts) == 2:
                key = parts[0].replace("METRIC_", "").lower()
                try:
                    # Try parsing as float ("69.80%" -> 69.80: AVG_CPU_UTIL carries a %)
                    value = float(parts[1].strip().rstrip('%'))
                except ValueError:
                    # Keep as string
                    value = parts[1]
                metrics[key] = value
    
    return metrics if metrics else None

def compute_speedup(baseline_time, parallel_time):
    """Compute speedup relative to baseline."""
    if baseline_time > 0:
        return baseline_time / parallel_time
    return 0.0

def run_all_experiments():
    """Run all configured experiments."""
    log(f"Starting baseline comparison experiments")
    log(f"  Balancers: {', '.join(BALANCERS)}")
    log(f"  Ranks: {RANK_COUNTS}")
    log(f"  Trials per config: {TRIALS}")
    log(f"  Steps per trial: {STEPS}")
    log("")
    
    # Data structure: {(balancer, ranks): [trial1_metrics, trial2_metrics, ...]}
    all_results = defaultdict(list)
    
    # Run experiments
    for ranks in RANK_COUNTS:
        log(f"Rank count: {ranks}")
        
        # Run baseline first to get reference wall time
        baseline_times = []
        
        for balancer in baseline_first(BALANCERS):
            if uses_selection(*split_label(balancer)):
                train_selector(WORKLOAD, ranks, STEPS, HOSTFILE, INTERFACE, split_label(balancer)[1], log)
            for trial in range(TRIALS):
                metrics = run_experiment(balancer, ranks, trial, STEPS)
                if metrics:
                    all_results[(balancer, ranks)].append(metrics)
                    if balancer == "baseline":
                        baseline_times.append(metrics['wall_time'])
        clear_refs(WORKLOAD, ranks)
        
        log("")
    
    log(f"Completed all experiments")
    return all_results

def compute_statistics(all_results):
    """Compute aggregate statistics."""
    stats = {}
    
    for (balancer, ranks), metrics_list in all_results.items():
        if not metrics_list:
            continue
        
        # Collect all values for each metric
        metric_values = defaultdict(list)
        for m in metrics_list:
            for key, value in m.items():
                if key not in ['balancer', 'ranks', 'trial', 'steps']:
                    if isinstance(value, (int, float)):
                        metric_values[key].append(value)
        
        # Compute statistics
        config_key = f"{balancer}_{ranks}ranks"
        stats[config_key] = {}
        
        for metric, values in metric_values.items():
            if len(values) > 1:
                stats[config_key][f"{metric}_mean"] = mean(values)
                stats[config_key][f"{metric}_stdev"] = stdev(values)
                stats[config_key][f"{metric}_min"] = min(values)
                stats[config_key][f"{metric}_max"] = max(values)
                
                # 95% confidence interval
                if len(values) >= 2:
                    q = quantiles(values, n=20)  # 20 quantiles for rough 95% CI
                    stats[config_key][f"{metric}_ci95_low"] = q[1]   # ~5th percentile
                    stats[config_key][f"{metric}_ci95_high"] = q[18]  # ~95th percentile
            else:
                stats[config_key][f"{metric}_mean"] = values[0] if values else None
    
    return stats

def generate_speedup_table(all_results, stats):
    """Generate speedup comparison table."""
    rows = []
    
    # Get baseline times for reference
    baseline_times = {}
    for (balancer, ranks), metrics_list in all_results.items():
        if balancer == "baseline" and metrics_list:
            baseline_times[ranks] = mean([m['wall_time'] for m in metrics_list])
    
    # Build table
    for ranks in RANK_COUNTS:
        if ranks not in baseline_times:
            continue
        
        baseline_time = baseline_times[ranks]
        row = {'ranks': ranks, 'baseline_time': baseline_time}
        
        for balancer in BALANCERS:
            key = f"{balancer}_{ranks}ranks"
            if key in stats:
                mean_time = stats[key].get('wall_time_mean', None)
                stdev_time = stats[key].get('wall_time_stdev', 0.0)
                
                if mean_time and mean_time > 0:
                    speedup = compute_speedup(baseline_time, mean_time)
                    row[f"{balancer}_time"] = mean_time
                    row[f"{balancer}_speedup"] = speedup
                    row[f"{balancer}_stdev"] = stdev_time
        
        rows.append(row)
    
    return rows

def write_output_files(all_results, stats, speedup_rows):
    """Write output files."""
    # Raw results (JSON)
    log(f"Writing raw results to {OUTPUT_RAW}...")
    raw_data = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'balancers': BALANCERS,
            'rank_counts': RANK_COUNTS,
            'trials_per_config': TRIALS,
            'steps_per_trial': STEPS,
            'workload': WORKLOAD
        },
        'results': {}
    }
    
    for (balancer, ranks), metrics_list in all_results.items():
        key = f"{balancer}_{ranks}ranks"
        raw_data['results'][key] = metrics_list
    
    with open(OUTPUT_RAW, 'w') as f:
        json.dump(raw_data, f, indent=2)
    log(f"  Written: {OUTPUT_RAW}")
    
    # Statistics (JSON)
    log(f"Writing statistics to {OUTPUT_STATS}...")
    with open(OUTPUT_STATS, 'w') as f:
        json.dump({'metadata': raw_data['metadata'], 'statistics': stats}, f, indent=2)
    log(f"  Written: {OUTPUT_STATS}")
    
    # Speedup table (CSV)
    log(f"Writing speedup table to {OUTPUT_CSV}...")
    if speedup_rows:
        fieldnames = ['ranks', 'baseline_time']
        for balancer in BALANCERS:
            if balancer != 'baseline':
                fieldnames.extend([f"{balancer}_time", f"{balancer}_speedup", f"{balancer}_stdev"])
        
        with open(OUTPUT_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(speedup_rows)
        log(f"  Written: {OUTPUT_CSV}")
    
    # Summary table (text)
    comp_balancers = [b for b in BALANCERS if b != "baseline"]
    log(f"\nSpeedup Summary ({WORKLOAD}):")
    log("=" * (22 + len(comp_balancers) * 16))
    hdr1 = f"{'Ranks':>8} {'Baseline':>12}"
    hdr2 = f"{'':>8} {'(time)':>12}"
    for b in comp_balancers:
        hdr1 += f" {b:>15}"
        hdr2 += f" {'(speedup)':>15}"
    log(hdr1)
    log(hdr2)
    log("-" * (22 + len(comp_balancers) * 16))
    
    for row in speedup_rows:
        ranks = row['ranks']
        baseline_t = row.get('baseline_time', 0)
        print_row = f"{ranks:>8} {baseline_t:>12.6f}"
        for b in comp_balancers:
            speedup = row.get(f"{b}_speedup", None)
            stdev = row.get(f"{b}_stdev", 0.0)
            if speedup:
                print_row += f" {speedup:>10.3f}x ±{stdev:.4f}"
            else:
                print_row += " " * 16
        log(print_row)
    
    log("=" * (22 + len(comp_balancers) * 16))

def main():
    """Main entry point."""
    log(f"SL-HLB Baseline Comparison Framework")
    log(f"Started at {datetime.now().isoformat()}")
    log("")
    
    # Verify binary exists or compile
    if not BINARY.exists() and not args.skip_compile:
        compile_simulator()
    elif not BINARY.exists():
        log(f"ERROR: Binary not found at {BINARY} and --skip-compile was specified")
        sys.exit(1)
    else:
        log(f"Using existing binary: {BINARY}")
    
    log("")
    
    # Run experiments
    all_results = run_all_experiments()
    
    log("")
    
    # Compute statistics
    stats = compute_statistics(all_results)
    speedup_rows = generate_speedup_table(all_results, stats)
    
    # Write outputs
    log("")
    write_output_files(all_results, stats, speedup_rows)
    
    log("")
    log(f"Baseline comparison complete!")
    log(f"Results saved to: {OUTPUT_RAW}, {OUTPUT_STATS}, {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
