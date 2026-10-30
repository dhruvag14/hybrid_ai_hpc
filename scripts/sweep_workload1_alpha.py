#!/usr/bin/env python3
"""
sweep_workload1_alpha.py
========================
Run workload #1 alpha sweep using fixed alpha values and locked alpha bounds.

Outputs:
- workload1_alpha_sweep.json
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from mpi_launch import BINARY, SLHLB_DIR, mpirun_cmd, parse_metrics, run_sim, sim_env, stderr_summary

ALPHAS_DEFAULT = [1.0, 1.1, 1.2, 1.5, 2.0]
RANKS_DEFAULT = [4, 8, 16]
# Was 180 s: too short for navier at 30+ ranks over the cluster link, silently dropping points.
TIMEOUT_SECONDS = 600


def log(msg: str, end: str = "\n") -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", end=end)
    sys.stdout.flush()


def run_once(alpha: float, ranks: int, steps: int, balancer: str, workload: str, hostfile: str = "", interface: str = "auto"):
    env = sim_env()
    cmd = mpirun_cmd(ranks, [
        "--balancer", balancer,
        "--workload", workload,
        "--steps", str(steps),
        "--alpha", f"{alpha}",
        "--lock-alpha",
        "--seed", "1000",
    ], hostfile, interface, env)
    try:
        log(f"  alpha={alpha:.2f}, ranks={ranks:2d}... ", end="")
        p = run_sim(cmd, TIMEOUT_SECONDS, env)
        if p.returncode != 0:
            log(f"FAIL (exit {p.returncode})")
            if p.stderr:
                for line in stderr_summary(p.stderr).splitlines():
                    log(f"      [STDERR] {line}")
            return None
        m = parse_metrics(p.stdout)
        if not m:
            log("FAIL (no metrics)")
            return None
        m["alpha"] = alpha
        m["ranks"] = ranks
        m["steps"] = steps
        m["balancer"] = balancer
        m["workload"] = workload
        log(f"OK (t={m.get('wall_time', 0.0):.4f}s)")
        return m
    except subprocess.TimeoutExpired:
        log("TIMEOUT")
        return None


def main():
    parser = argparse.ArgumentParser(description="Sweep workload-1 alpha values")
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS_DEFAULT)
    parser.add_argument("--ranks", nargs="+", type=int, default=RANKS_DEFAULT)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--balancer", type=str, default="proposed")
    parser.add_argument("--workload", type=str, default="navier")
    parser.add_argument("--output", type=str, default="workload1_alpha_sweep.json")
    parser.add_argument("--hostfile", type=str, default="", help="Path to OpenMPI hostfile for multi-node execution")
    parser.add_argument("--interface", type=str, default="auto",
                        help="MPI TCP interface: 'auto' = cluster subnet from the hostfile, or a NIC name / CIDR")
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args()

    if not BINARY.exists() and args.skip_compile:
        log("ERROR: binary missing and --skip-compile set")
        sys.exit(1)

    if not BINARY.exists() and not args.skip_compile:
        log("Compiling simulator via make all...")
        result = subprocess.run(["make", "all"], cwd=SLHLB_DIR, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            log("ERROR: build failed")
            log(result.stdout)
            log(result.stderr)
            sys.exit(1)

    rows = []
    log("Starting alpha sweep")
    log(f"  workload={args.workload}, balancer={args.balancer}, steps={args.steps}")
    for r in args.ranks:
        for a in args.alphas:
            row = run_once(a, r, args.steps, args.balancer, args.workload, args.hostfile, args.interface)
            if row is not None:
                rows.append(row)

    out = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "alphas": args.alphas,
            "ranks": args.ranks,
            "steps": args.steps,
            "balancer": args.balancer,
            "workload": args.workload,
        },
        "results": rows,
    }

    out_path = SLHLB_DIR / args.output
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Wrote: {out_path.name}")


if __name__ == "__main__":
    main()
