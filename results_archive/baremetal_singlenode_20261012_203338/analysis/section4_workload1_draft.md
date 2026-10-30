# Section 4 Draft: Workload #1 (Navier-Stokes Scaffold)


In the first real-workload pass using the lid-driven cavity Navier-Stokes scaffold, SL-HLB (proposed) shows competitive wall-time performance against classical baselines.

Observed proposed speedups versus baseline are: 4 ranks: 1.000x, 8 ranks: 0.999x, 16 ranks: 1.018x.

Welch significance checks against baseline were computed for: 4 ranks (p=3.85e-01), 8 ranks (p=7.33e-01), 16 ranks (p=1.74e-01).

Stability proxies remain bounded in this scaffold stage (residual mean 0.120701, divergence mean 0.034991 across available ranks), indicating numerically stable execution under MPI-parallel runs.

Preliminary alpha sweep indicates best observed runtime at alpha=1.2 with wall_time=60.615944s for the tested configuration.

These results should be treated as interim evidence while the full workload implementation and 4/8/16 rank, 10-trial campaign are being completed.
