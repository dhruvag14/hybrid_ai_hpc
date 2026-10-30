# Baseline Comparison Statistical Analysis

This report summarizes the baseline comparison experiments from the SL-HLB evaluation.

## Setup

- Balancers: hybrid-ai, proposed, zoltan, baseline, diffusion, greedy
- Rank counts: 4, 8, 16
- Trials per configuration: 5
- Steps per trial: 60

## ANOVA on Wall Time

- 4 ranks: F = 205.1704, p = 7.1548e-19
- 8 ranks: F = 216.8590, p = 3.7412e-19
- 16 ranks: F = 59.5477, p = 9.6722e-13

## Pairwise Welch Tests Against Baseline

| Ranks | Comparison | Speedup | t-stat | p-value | Cohen's d |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | baseline_vs_hybrid-ai | 1.034 | 1.6203 | 1.4599e-01 | 1.025 |
| 4 | baseline_vs_proposed | 1.036 | 1.6255 | 1.4310e-01 | 1.028 |
| 4 | baseline_vs_zoltan | 0.637 | -18.1353 | 9.2324e-07 | -11.470 |
| 4 | baseline_vs_diffusion | 1.017 | 1.0793 | 3.4047e-01 | 0.683 |
| 4 | baseline_vs_greedy | 0.999 | -0.0544 | 9.5801e-01 | -0.034 |
| 8 | baseline_vs_hybrid-ai | 0.992 | -0.4485 | 6.6576e-01 | -0.284 |
| 8 | baseline_vs_proposed | 1.101 | 3.2294 | 1.7655e-02 | 2.042 |
| 8 | baseline_vs_zoltan | 0.668 | -32.0048 | 1.7799e-08 | -20.242 |
| 8 | baseline_vs_diffusion | 1.005 | 0.2653 | 7.9755e-01 | 0.168 |
| 8 | baseline_vs_greedy | 1.009 | 0.6374 | 5.5261e-01 | 0.403 |
| 16 | baseline_vs_hybrid-ai | 0.965 | -1.2465 | 2.7565e-01 | -0.788 |
| 16 | baseline_vs_proposed | 1.017 | 0.4793 | 6.4546e-01 | 0.303 |
| 16 | baseline_vs_zoltan | 0.659 | -9.0701 | 7.0256e-05 | -5.736 |
| 16 | baseline_vs_diffusion | 0.958 | -1.5007 | 1.9871e-01 | -0.949 |
| 16 | baseline_vs_greedy | 0.986 | -0.4113 | 6.9242e-01 | -0.260 |

## Speedup Table

| Ranks | Baseline Time | Proposed Speedup | Diffusion Speedup | Greedy Speedup |
| --- | ---: | ---: | ---: | ---: |
| 4 | 37.9272 | 1.036 | 1.017 | 0.999 |
| 8 | 34.8998 | 1.101 | 1.005 | 1.009 |
| 16 | 34.6878 | 1.017 | 0.958 | 0.986 |

## Interpretation

- The strongest observed speedup appears at 8 ranks, where proposed speedup is 1.101x.
- Use the p-values above for significance claims in the paper; p < 0.05 indicates statistically significant differences.