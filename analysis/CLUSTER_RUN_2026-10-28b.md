# D-053 runs — 2026-10-28, two network regimes, same code

| | archive | network (measured) |
|---|---|---|
| fast | `cluster_results_20261028_130738.tar.gz` | 66 µs, 86.7 MB/s |
| slow | `cluster_results_20261028_152308.tar.gz` (`network_regime.sh slow`) | 216 µs, 11.1 MB/s |

Both: `./run_cluster_suite.sh 5 100`, source `deb65a247a56a6ce`, 1005/1005 runs
OK, validation identical (Ghia 0.00167 / 0.00420; heat 5.7 × 10⁻⁴).

## Dominance test

In every configuration (2 regimes × 2 workloads × 5 rank counts), each SL-HLB
engine is compared with the **best single strategy** (no balancing, greedy,
greedy-h3, diffusion, diffusion-h3, Zoltan, Zoltan-h3): WIN = 95 % CIs do not
overlap and faster, MATCH = overlapping CIs, LOSE = non-overlapping, slower.

| Engine | fast: win / match / lose | slow: win / match / lose |
|---|---|---|
| SL-HLB (analytic, D-053) | 2 / 6 / 2 | **6 / 4 / 0** |
| SL-HLB-RL | 0 / 2 / 8 | 0 / 6 / 4 |

* SL-HLB is never significantly slower than the best single strategy in
  18 of 20 configurations, and significantly faster in 8. In the slow regime it
  is the only approach faster than no balancing (1.05–1.11×); all migration
  baselines are slower there.
* Losses: fast network, Navier at 6 ranks (diffusion 2.14× vs 1.36×) and 24
  ranks (greedy 2.05× vs 1.10×).
* Final error of SL-HLB: 2.4 × 10⁻⁵ – 1.4 × 10⁻³.

## Diagnosis and fixes (D-054, not yet run on the cluster)

1. **SL-HLB losses:** a WSL trace at 6 ranks showed the same rank hot for
   tens of cycles with a predicted greedy gain of 10–20 % of the mean load,
   every time blocked by the noise gate. The gate compared the gain with the
   noise of ONE timing sample, while decisions use smoothed costs and a
   persistent imbalance is real. Now: threshold = K sqrt(var × 1/3 / n), with
   n consecutive cycles of the same hot rank (sequential test). WSL, 3 seeds:
   SL-HLB / best single strategy = 0.98 (Navier 6), 0.95 (Navier 12), 1.01
   (heat 6), 0.90 (heat 12; no balancing best there).
2. **SL-HLB-RL collapsed to "no action"** (entropy 1.61 → 0.09–0.20; last
   batches 98–99 of 99 "none"). Causes: one-step reward (a migration costs time
   at once and pays later), experience file overwritten every run, uniform
   start over 5 actions. Fixes: reward over the next 5 decisions of the same
   run; experience accumulates over the campaign (episode id per run); guided
   exploration — with probability 0.5 × 0.97^updates (floor 0.05) the analytic
   engine's choice is executed and logged.
