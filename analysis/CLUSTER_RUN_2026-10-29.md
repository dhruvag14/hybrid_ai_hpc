# D-056 runs — 2026-10-28/29, two network regimes, same code

| | archive | network (measured) |
|---|---|---|
| fast | `cluster_results_20261028_233246.tar.gz` | 64 µs, 86.9 MB/s |
| slow | `cluster_results_20261029_015910.tar.gz` (`network_regime.sh slow`) | 217 µs, 11.1 MB/s |

Both `./run_cluster_suite.sh 5 100`, source `c426a3fba656ec1a`, 1065/1065 OK
(ablation now includes `rl-model` and `rl-ac`), validation identical.

## 1. Dominance test (vs best single strategy per configuration)

| Engine | fast: win / match / lose | slow: win / match / lose |
|---|---|---|
| SL-HLB (analytic) | 3 / 4 / 3 | 6 / 4 / 0 |
| SL-HLB-RL (calibrated model, D-056) | 3 / 5 / 2 | 2 / 6 / 2 |

SL-HLB's fast-network Navier gap is real: significant losses at 3, 6 and 24
ranks (diffusion 1.31× / 1.93×, greedy 2.04× vs 1.07× / 1.36× / 1.49×). In
the previous run (CLUSTER_RUN_2026-10-28c) the same gaps were inside wide
confidence intervals.

## 2. Fixed strategies over all 20 configurations

| Strategy | geometric mean | worst | cells < 0.9× |
|---|---:|---:|---:|
| **SL-HLB** | **1.113×** | 0.89× | 1 |
| SL-HLB-RL (calibrated) | 1.041× | 0.71× | 5 |
| no balancing | 1.000× | 1.00× | 0 |
| diffusion | 0.729× | 0.15× | 12 |
| greedy | 0.241× | 0.03× | 16 |

The calibrated learner is far better than the actor-critic it replaced (0.766×
in the previous run; in this run's ablation `rl-ac` 0.17–1.05×, `rl-model`
0.69–1.70×) and reaches 2.12× at fast Navier 6 ranks, above the best migration
baseline's mean (1.93×).

## 3. What the calibration learned

| Target | fast: median measured / predicted | slow |
|---|---:|---:|
| greedy gain | 0.77 | 0.94 |
| diffusion gain | 0.22 | n = 5 |
| single-move gain | 0.63 | 0.62 |
| approximation gain | 0.96 | 0.83 |
| move cost | **3.00 (at the clip)** | **3.00 (at the clip)** |

Move cost is pinned at the regression's clip: measured move time is above 3×
the probe prediction. Part is real (handshake, allocation, resizing are not
in the probe); part is a measurement bias — the timer starts before the
two-phase handshake and includes waiting for the partner rank.

## 4. Why SL-HLB still loses where it loses (ablation, 5 trials)

In every losing cell a *pure* strategy beats the per-cycle mixture:

| Cell | SL-HLB | best pure variant |
|---|---:|---:|
| fast Navier 6 | 1.39× | no error budget 1.96× (≈ diffusion 1.93×, which has 0 error) |
| fast Navier 12 | 1.53× | migration only 1.65× |
| fast Navier 48 | 0.99× | migration only 1.21× |
| fast heat 48 | 0.93× | approximation only 1.50× |
| slow heat 48 | 0.98× | approximation only 1.18× |

The per-cycle decision is myopic: a migration fixes an imbalance for good,
while an approximation helps only until its error budget is spent, yet both
are valued over the same 10-step horizon; diffusion's many small moves each
predict too little gain to pass the gate, although together they win.
