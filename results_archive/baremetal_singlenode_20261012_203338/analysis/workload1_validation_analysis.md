# Workload #1 Validation Analysis

This report summarizes the first real-workload benchmark pass for the Navier-Stokes scaffold.

## Setup

- Balancers: hybrid-ai, proposed, zoltan, baseline, diffusion, greedy
- Rank counts: 4, 8, 16
- Trials per configuration: 5
- Steps per trial: 60

## ANOVA on Wall Time

- 4 ranks: F = 8229.1711, p = 5.5812e-38
- 8 ranks: F = 7213.4072, p = 2.7092e-37
- 16 ranks: F = 394.2476, p = 3.2720e-22

## Pairwise Welch Tests Against Baseline

| Ranks | Comparison | Speedup | t-stat | p-value | Cohen's d |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | baseline_vs_hybrid-ai | 0.997 | -0.9414 | 3.9966e-01 | -0.595 |
| 4 | baseline_vs_proposed | 1.000 | -0.9262 | 3.8459e-01 | -0.586 |
| 4 | baseline_vs_zoltan | 0.575 | -100.4275 | 5.8391e-08 | -63.516 |
| 4 | baseline_vs_diffusion | 1.000 | -1.1647 | 2.7831e-01 | -0.737 |
| 4 | baseline_vs_greedy | 1.000 | -1.8552 | 1.0612e-01 | -1.173 |
| 8 | baseline_vs_hybrid-ai | 1.013 | 1.9137 | 1.1349e-01 | 1.210 |
| 8 | baseline_vs_proposed | 0.999 | -0.3552 | 7.3274e-01 | -0.225 |
| 8 | baseline_vs_zoltan | 0.562 | -170.1824 | 1.1116e-12 | -107.633 |
| 8 | baseline_vs_diffusion | 0.995 | -2.0520 | 1.0334e-01 | -1.298 |
| 8 | baseline_vs_greedy | 1.000 | -0.0142 | 9.8913e-01 | -0.009 |
| 16 | baseline_vs_hybrid-ai | 1.015 | 1.4014 | 2.3307e-01 | 0.886 |
| 16 | baseline_vs_proposed | 1.018 | 1.6472 | 1.7422e-01 | 1.042 |
| 16 | baseline_vs_zoltan | 0.585 | -21.5607 | 2.7168e-05 | -13.636 |
| 16 | baseline_vs_diffusion | 1.002 | 1.1740 | 2.9196e-01 | 0.742 |
| 16 | baseline_vs_greedy | 1.001 | 0.5595 | 5.9828e-01 | 0.354 |

## Stability Proxies

- Proposed @ 4 ranks: residual=0.119682, divergence=0.034630
- Proposed @ 8 ranks: residual=0.120063, divergence=0.034612
- Proposed @ 16 ranks: residual=0.122358, divergence=0.035732

## Notes

- This analysis corresponds to the current scaffold workload and should be rerun after full Navier-Stokes kernel completion.
- Use this report for incremental Section 4 drafting, not final claims, until full 4/8/16 x 10-trial runs complete.