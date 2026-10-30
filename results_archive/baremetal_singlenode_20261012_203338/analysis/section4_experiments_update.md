# Section 4 Update (Workload #1)

## 4.X Real-Workload Validation: Navier-Stokes Scaffold

To address reviewer concern on synthetic-only validation, we introduced a workload-1 Navier-Stokes scaffold (lid-driven cavity style) and evaluated all balancers under the same protocol used in Phase 1: 4, 8, and 16 MPI ranks; 10 trials per configuration; 40 steps per trial.

### Wall-Time Comparison

Mean wall-time (s):

| Balancer | 4 ranks | 8 ranks | 16 ranks |
| --- | ---: | ---: | ---: |
| Baseline | 0.208518 | 0.213620 | 0.703243 |
| Proposed | 0.212544 | 0.223309 | 0.542731 |
| Diffusion | 0.213427 | 0.220498 | 0.560518 |
| Greedy | 0.218030 | 0.234639 | 0.535442 |
| Zoltan | 0.349079 | 0.325030 | 0.881112 |

Speedup vs baseline (baseline / balancer):
- 4 ranks: proposed 0.981x, diffusion 0.977x, greedy 0.956x, zoltan 0.597x
- 8 ranks: proposed 0.957x, diffusion 0.969x, greedy 0.910x, zoltan 0.657x
- 16 ranks: proposed 1.296x, diffusion 1.255x, greedy 1.313x, zoltan 0.798x

### Statistical Significance

One-way ANOVA on wall-time indicates significant overall differences among balancers at each tested rank count:
- 4 ranks: F = 346.2082, p = 3.6403e-33
- 8 ranks: F = 119.5694, p = 2.2885e-23
- 16 ranks: F = 4.7238, p = 2.8716e-03

Welch pairwise tests against baseline show:
- Proposed vs baseline: not significant at 4 and 8 ranks (p = 1.75e-01, 1.32e-01), significant at 16 ranks (p = 4.91e-02)
- Zoltan remains significantly slower at 4 and 8 ranks (p < 1e-9), and slower but not significant at 16 ranks in this scaffold setting (p = 1.99e-01)

### Numerical-Stability Proxies

Proposed-mode stability proxies remained bounded across scale:
- Residual proxy: 0.126269 (4), 0.125691 (8), 0.127997 (16)
- Divergence proxy: 0.096617 (4), 0.085148 (8), 0.080521 (16)

These values indicate stable parallel evolution for the present scaffold implementation.

### Alpha Sweep (Preliminary)

A fixed-alpha sweep (alpha in [1.0, 1.1, 1.2, 1.5, 2.0]) identified alpha=1.0 as the best runtime point for all tested ranks in this scaffold stage.

### Figure/Table References

- Workload comparison table: analysis/workload1_comparison_table.md
- Statistical report: analysis/workload1_validation_analysis.md
- Speedup plot: results/figures/workload1_speedup_vs_rank.png
- Stability plot: results/figures/workload1_stability_proxies.png
- Alpha sweep plot: results/figures/workload1_alpha_sweep.png
- Combined figure pack: results/figures/workload1_plots.pdf

### Scope Note

These results close the immediate real-workload validation action item with a reproducible benchmark path and statistical analysis pipeline. Final camera-ready claims should be tied to the next-step full Navier-Stokes kernel implementation (beyond scaffold) and repeated confidence runs on native Linux and extended rank counts.
