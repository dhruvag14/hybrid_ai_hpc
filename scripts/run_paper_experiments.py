#!/usr/bin/env python3
"""
run_paper_experiments.py
========================
Paper experiments that the balancer ladder does not cover (D-042, D-045):

  --mode strong    Strong scaling: a FIXED domain (default 12 x 12 blocks of
                   256^2 cells, one AMR level) at every rank count,
                   baseline / proposed / hybrid-ai.  Output: strong_scaling.json
  --mode ablation  The proposed engine with one component switched off at a
                   time (incl. the pre-D-048 carbon governor and the D-049 noise
                   gate), and three error budgets (D-046) for the accuracy/speed
                   trade-off.
                   Output: ablation.json

Every configuration runs baseline first: its final fields are the
full-resolution reference for the end-to-end accuracy of the other runs
(METRIC_FINAL_L2_ERR, D-044). Only measured values are written.
"""

import argparse
import json
import sys
from datetime import datetime

from mpi_launch import SLHLB_DIR, clear_refs, run_one, train_selector, uses_selection

# label -> (balancer, extra simulator arguments)
ABLATION_VARIANTS = {
    "baseline":       ("baseline", []),
    "proposed":       ("proposed", []),
    "migonly":        ("proposed", ["--ablation", "migonly"]),
    "apxonly":        ("proposed", ["--ablation", "apxonly"]),
    "noguard":        ("proposed", ["--ablation", "noguard"]),
    "nocarbon":       ("proposed", ["--ablation", "nocarbon"]),
    "oldcarbon":      ("proposed", ["--ablation", "oldcarbon"]),
    "nogate":         ("proposed", ["--noise-gate", "0"]),
    "rl-select":      ("hybrid-ai", ["--learner", "select"]),
    "rl-model":       ("hybrid-ai", ["--learner", "model"]),
    "rl-ac":          ("hybrid-ai", ["--learner", "ac"]),
    "legacycomm":     ("proposed", ["--overlap", "0", "--aggregate", "0", "--fused-collectives", "0"]),
    "baseline-legacycomm": ("baseline", ["--overlap", "0", "--aggregate", "0", "--fused-collectives", "0"]),
    "budget-0.002":   ("proposed", ["--error-budget", "0.002"]),
    "budget-0.05":    ("proposed", ["--error-budget", "0.05"]),
    "budget-off":     ("proposed", ["--error-budget", "0"]),
}
STRONG_BALANCERS = ["baseline", "proposed", "hybrid-ai"]


def log(msg: str, end: str = "\n") -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", end=end)
    sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["strong", "ablation"], required=True)
    ap.add_argument("--ranks", nargs="+", type=int, required=True)
    ap.add_argument("--workloads", nargs="+", default=["navier", "heat"])
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--blocks-per-side", type=int, default=12, help="strong scaling: fixed domain size")
    ap.add_argument("--block-cells", type=int, default=256, help="strong scaling: cells per block side")
    ap.add_argument("--max-level", type=int, default=1, help="strong scaling: AMR levels above the base")
    ap.add_argument("--variants", nargs="+", default=list(ABLATION_VARIANTS), help="ablation: labels to run")
    ap.add_argument("--hostfile", default="")
    ap.add_argument("--interface", default="auto")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    if args.mode == "strong":
        dom = ["--blocks-per-side", str(args.blocks_per_side), "--block-cells", str(args.block_cells),
               "--max-level", str(args.max_level)]
        configs = [(b, b, dom) for b in STRONG_BALANCERS]
        tag, output = "strong_", args.output or "strong_scaling.json"
    else:
        labels = ["baseline"] + [v for v in args.variants if v != "baseline"]
        configs = [(l, *ABLATION_VARIANTS[l]) for l in labels]
        tag, output = "abl_", args.output or "ablation.json"

    results = {}
    log(f"{args.mode}: ranks {args.ranks}, workloads {args.workloads}, trials {args.trials}, steps {args.steps}")
    for wl in args.workloads:
        for r in args.ranks:
            for label, bal, common in configs:         # baseline is first: it writes the reference
                if uses_selection(bal, common):
                    train_selector(wl, r, args.steps, args.hostfile, args.interface, common, log)
                for t in range(args.trials):
                    log(f"  {wl:6s} {label:12s} @ {r:2d} ranks, trial {t + 1}... ", end="")
                    m, status = run_one(bal, wl, r, t, args.steps, args.hostfile, args.interface, common, tag,
                                        label=label)
                    print(status)
                    if m is None:
                        continue
                    m.update({"label": label, "balancer": bal, "ranks": r, "trial": t,
                              "steps": args.steps, "workload": wl, "extra_args": " ".join(common)})
                    results.setdefault(f"{wl}|{label}|{r}", []).append(m)
            clear_refs(wl, r, tag)

    meta = {"timestamp": datetime.now().isoformat(), "mode": args.mode, "rank_counts": args.ranks,
            "workloads": args.workloads, "trials_per_config": args.trials, "steps_per_trial": args.steps,
            "configs": [c[0] for c in configs]}
    if args.mode == "strong":
        meta.update(blocks_per_side=args.blocks_per_side, block_cells=args.block_cells, max_level=args.max_level)
    (SLHLB_DIR / output).write_text(json.dumps({"metadata": meta, "results": results}, indent=2))
    log(f"Wrote: {output}")


if __name__ == "__main__":
    main()
