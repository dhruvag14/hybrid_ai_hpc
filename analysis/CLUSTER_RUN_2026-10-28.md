# Sixth v6/v7 Cluster Run — 2026-10-28 10:53–11:41 (college network, final code)

Source: `cluster_results_20261028_114130.tar.gz`, `./run_cluster_suite.sh 5 100`,
all 7 phases, source fingerprint `809357db1a40fa95` on all nodes. Code: D-048
carbon-aware budget, D-049 noise gate, D-050 communication layer (all new
since the 2026-10-23 runs).

**The network changed (D-051):** the D-Link switch was removed; the nodes now
talk over the institute network. Measured: inter-node **65 µs, 87 MB/s**
(was 300 µs, 10.8 MB/s), intra-node 0.8 µs, 14.5 GB/s. Results are **not
comparable** with earlier runs. The whole suite took 48 min (was ~4 h);
Ghia validation 8.2 s (was 45.8 s).

## Health
1005/1005 runs OK (450 ladder, 150 strong scaling, 390 ablation, 15 α sweep).
Validation identical (Ghia u/v RMS 0.00167 / 0.00420; heat L2 5.7 × 10⁻⁴).

## Ladder (5 trials, 95 % CI; * = CIs do not overlap)

| Ranks | Navier SL-HLB | Navier RL | best migration | Heat SL-HLB | Heat RL | best migration |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1.08* | 0.48* | 1.30* diffusion | 1.02 | 0.63* | 1.01 diffusion-h3 |
| 6 | 1.30* | 1.39* | 1.54* diffusion | 1.03 | 0.75* | 0.74* diffusion |
| 12 | 1.36* | 1.41* | 1.43* diffusion | 0.86 | 0.68* | 0.46* diffusion |
| 24 | 1.12* | 1.27* | 1.80* greedy | 1.55* | 1.47* | 0.79 diffusion |
| 48 | 0.77 | 0.83 | 1.21* greedy | 1.47* | 1.56* | 1.05 diffusion |

Final error of SL-HLB and SL-HLB-RL: 1.5 × 10⁻⁴ – 5.2 × 10⁻³ everywhere.

## Findings
1. **Network regime decides the action.** With cheap moves, migration
   baselines are competitive for Navier (greedy 1.80× at 24 ranks); on the old
   10.8 MB/s link they were all below 1×. Heat still favours approximation.
2. **Error budget gives a clean trade-off** (Navier 6 ranks): off 2.17× at
   10.9 %, B = 0.05 1.61× at 2.9 %, B = 0.01 1.32× at 0.16 %, B = 0.002 1.24× at
   1.5 × 10⁻⁴.
3. **Communication layer (D-050), same-run A/B:** unbalanced runs +5 % / +5 % /
   0 % (Navier 6/12/48) and +18 % / +23 % / +10 % (heat 6/12/48).
4. **Strong scaling now reaches 24 ranks** (fixed 12 × 12 × 256²): baseline
   1.85× (Navier), 1.66× (heat) over 3 ranks; SL-HLB 2.03× / 2.05×.
5. **SL-HLB-RL converges:** mean reward per quarter −4.8 → −2.1 → −0.6 → −0.5,
   entropy 1.10 → 0.76; it is the fastest balancer for heat at 48 ranks.
6. **Carbon budget works as designed** (clean-quartile share of coarse
   block-steps 6–19 % vs 31–39 % without), **CO₂ effect mixed** (−5 % to −13 %
   Navier 6/48, ~0 elsewhere, +39 % heat 48).
7. **Noise gate is too strict on a fast network:** `nogate` is faster in 5 of
   6 ablation cells; migration-only beats full SL-HLB for Navier at 12 ranks
   (1.57× vs 1.38×). It helps heat at 48 ranks (1.50× vs 1.01×).

Paper material generated from this run: `paper/` (see DECISION_LOG D-052).
