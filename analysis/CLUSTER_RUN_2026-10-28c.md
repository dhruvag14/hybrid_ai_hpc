# D-054 runs — 2026-10-28 evening, two network regimes, same code

| | archive | network (measured) |
|---|---|---|
| fast | `cluster_results_20261028_193722.tar.gz` | 66 µs, 76.7 MB/s |
| slow | `cluster_results_20261028_215827.tar.gz` (`network_regime.sh slow`) | 217 µs, 11.1 MB/s |

Both `./run_cluster_suite.sh 5 100`, source `e59b68480ae12098`, 1005/1005 OK,
validation identical.

## 1. Against the best single strategy per configuration (oracle)

The comparison strategy is picked after the fact, separately for every configuration
(no balancing, greedy, diffusion, Zoltan, each with hysteresis 1 or 3).

| Engine | fast: win / match / lose | slow: win / match / lose |
|---|---|---|
| **SL-HLB (analytic)** | 2 / 8 / **0** | 6 / 4 / **0** |
| SL-HLB-RL | 0 / 4 / 6 | 2 / 4 / 4 |

**SL-HLB is never significantly slower than the best single strategy (20 of 20)
and significantly faster in 8.** Mean ratio SL-HLB / best: geometric mean
0.976, ≥ 0.96 in 13 of 20 cells; the gaps in the means are on the fast
network for Navier–Stokes (0.65 at 24 ranks, 0.85–0.89 at 3, 6, 48 ranks; the
best strategy there varies 9–35 % between trials) and heat at 48 ranks (0.80).

## 2. Against fixed strategies (what a user can actually choose in advance)

Over all 20 configurations (both regimes, both workloads, 3–48 ranks):

| Strategy | geometric-mean speed-up | worst case | cells below 0.9× |
|---|---:|---:|---:|
| **SL-HLB (analytic)** | **1.094×** | **0.85×** | 2 |
| no balancing | 1.000× | 1.00× | 0 |
| diffusion | 0.684× | 0.16× | 12 |
| greedy | 0.259× | 0.03× | 16 |
| Zoltan (H=3) | 0.292× | 0.10× | 20 |
| SL-HLB-RL | 0.766× | 0.15× | 10 |

SL-HLB is the only strategy faster than no balancing over the whole range; every
migration baseline that wins in one regime collapses in the other (greedy:
2.00× on the fast network at 24 ranks, 0.03× in the worst case).

Final error of SL-HLB: 3 × 10⁻⁶ – 1.4 × 10⁻³ in every configuration.

## 3. SL-HLB-RL

Reward per quarter of the campaign: fast −12.2 → −8.7 → −5.7 → −2.6; slow
−39.5 → −13.4 → −5.8 → −1.6. It learns, but the policy collapses (fast-run
entropy 1.61 → 0.00), and the experience buffer is dominated by "no action"
(4308 of 5137 rows), because the analytic choice it imitates during guided
exploration is "no action" in 70–85 % of cycles. Policy-gradient learning from
a few thousand noisy, imbalanced samples is not stable enough here.
