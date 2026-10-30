# Fourth v6 Cluster Run — 2026-10-23 14:21–16:52 (paper experiments)

Source: `cluster_results_20261023_165156.tar.gz`. `./run_cluster_suite.sh 3 100`,
all 7 phases, source fingerprint `716ef48e7cf66cbc` on all nodes. New since
the 13:48 run: D-041 (event fix), D-043 hysteresis (default 3), D-044
end-to-end accuracy, D-045 ablation, phase 5 strong scaling, phase 6 ablation.
Full tables: `analysis/PAPER_EXPERIMENTS.md` (generated on the cluster) and
the raw summary at the end of this file.

## Health

* 447/447 runs OK (216 ladder, 108 strong scaling, 108 ablation, 15 α sweep);
  no failures or timeouts. (A first start at 14:21:15 was restarted 24 s later.)
* Validation identical: Ghia u/v RMS 0.00167 / 0.00420; heat L2 5.7 × 10⁻⁴.
* Topology: inter-node 302 µs / 10.8 MB/s, intra-node 0.9 µs / 13.9 GB/s.
* **D-041 confirmed:** no error spikes anywhere (per-step mean ≤ 9 × 10⁻⁴,
  0 reverts in the ladder).
* **D-044 confirmed on the cluster:** zoltan, diffusion and greedy have final
  error exactly 0 in all 36 configurations.

## 1. Ladder (weak scaling): speed-up, energy, final error

| Ranks | Navier proposed | hybrid-ai | Heat proposed | hybrid-ai |
|---:|---:|---:|---:|---:|
| 3 | **1.26** (−21 % E, L2 5.2e-2) | 0.21 | 0.99 | 0.61 |
| 6 | **1.53** (−33 % E, L2 1.0e-1) | 0.67 | 0.93 | 0.68 |
| 12 | **1.10** (L2 4.7e-4) | 1.01 | 1.54 (−36 % E) | **2.85** (−63 % E, L2 4.8e-4) |
| 24 | 0.85 | 0.85 | 0.76 | **1.34** (−39 % E, L2 7.1e-3) |
| 48 | 1.12 (−17 % E) | **1.17** (−21 % E) | **1.07** (−22 % E) | 0.82 |
| 72 | 1.03 | **1.04** | 0.95 | 0.97 |

Zoltan 0.10–0.74×, diffusion 0.18–0.99×, greedy 0.06–0.44×.

## 2. Findings

1. **Final error comes from time spent coarse, not from the per-step error.**
   Navier proposed: per-step error 2–8 × 10⁻⁴, but the final L2 is 4.6–5.6 × 10⁻²
   at 3 ranks and 1.0–1.1 × 10⁻¹ at 6 ranks (same in all 3 trials). It follows
   the number of block-steps computed coarse: ~1,130 at 6 ranks → 10 %; 40–154 at
   12 ranks → 4–6 × 10⁻⁴. The per-step limit (D-036) never triggers, and error
   limits 0.005–0.05 give the same results (ablation), so **the per-step limit
   does not control final accuracy**. Heat stays at ~3 × 10⁻⁴ (up to 1 × 10⁻² for
   hybrid-ai at 48–72 ranks).
2. **Ablation: approximation, not migration, delivers the gains.**
   * Heat 12 / 48 ranks: approximation-only 1.53× / 1.85×, full proposed
     1.36× / 1.00×, migration-only 1.00× / 1.07×.
   * Navier 12 / 48 ranks: migration-only 0.79× / 0.80× (moves hurt);
     approximation-only 0.95× / 0.96× with high final error (8.7 × 10⁻² at 12 ranks).
   * No hard limit / no carbon governor / error limits: differences are
     within the noise (cv 9–53 %).
3. **Hysteresis (D-043) did not work as intended.**
   * It reduced moves for Zoltan (96 → 32 per run) and proposed (50–80 → 29–32).
   * It **increased** them for greedy (e.g. Navier 12 ranks 14 → 145) and
     diffusion (12 → 170) and made both slower. The common imbalance test is
     nearly always true (threshold 10 % / log₂(ranks + 1), 1.8 % at 48 ranks; the
     imbalance is persistent, not noise), so the gate only delays, and the
     planners then fire a batch of up to 10 moves that overshoots. Reproduced
     in WSL (greedy 77 → 160 moves); a fixed 10 % threshold did not help; a
     cooldown-after-move variant helped greedy but not diffusion.
   * For proposed it cost speed in the ablation: `nohyst` 1.20× vs 1.02×
     (Navier 12 ranks).
4. **Strong scaling: no speed-up past 6 ranks on this network.** Fixed 9 × 9
   domain, baseline Navier: 10.9 s (3 ranks) → 9.4 s (6) → 29.3 s (72);
   heat: 3.2 s → 28.5 s. Efficiency at 72 ranks: 0.02 / 0.00. The domain (81
   blocks of 128²) is too small for the 100 Mbit/s link and per-step
   collectives. Proposed at 3 ranks is 1.76× faster than baseline (Navier) but
   with final error 1.7 × 10⁻¹.
5. **Online RL still not converging:** mean reward per quarter of 186 triggers
   −15.4, −14.0, −7.2, −16.8; entropy 0.98 → 0.69 → 0.79. The environment
   changes between phases (workload, rank count, domain), and the policy is
   trained across all of them.
6. **Timing noise is too large for small effects:** cv up to 53 % (ablation,
   heat 48 ranks) and 69 % (ladder). 24 ranks per node use Hyper-Threading
   siblings and E-cores, and ranks are not pinned.

## Recommendations (not applied)

1. **Accuracy budget (D-046):** bound the accumulated error, e.g. a budget of
   coarse block-steps or of summed measured error per block, and restore a
   block when it is spent; then sweep the budget for the accuracy/speed curve.
   This is also a stronger paper claim than a per-step limit.
2. **Hysteresis (D-043):** set the default back to 1 and report every
   baseline in its best configuration (best of H = 1 and H = 3 per balancer),
   or cap moves per action at 1 when gated.
3. **Timing quality (D-047):** `--bind-to core`, 16 ranks per node at most
   (one per physical core) for timing runs, 5 trials.
4. **Strong scaling:** larger fixed domain (e.g. `--blocks-per-side 12
   --block-cells 256`; needs `MAX_LOCAL_BLOCKS` ≥ 48 at 3 ranks) so compute
   is not swamped by communication.

## Raw ladder summary (mean of 3 trials)

Columns as in CLUSTER_RUN_2026-10-23c.md, plus finL2 (final relative L2 vs
the baseline run) and defer (actions held back by hysteresis).

```
NAVIER
 rk bal       wall   cv%   spd      E J    dE%   mig  apx  errmean    finL2 defer
  3 baseline  2.424   0.7  1.00    301.1   +0.0   0.0  0.0  0.0e+00      n/a   0.0
  3 proposed  1.920   1.5  1.26    237.5  -21.1   0.0 43.7  6.1e-04  5.2e-02   0.0
  3 hybrid-ai 11.690 12.1  0.21   1570.2 +421.4  18.3 26.7  1.6e-04  4.5e-03   0.0
  3 zoltan    8.458  13.4  0.29   1019.7 +238.6  13.0  0.0  0.0e+00  0.0e+00  30.0
  3 diffusion 8.218  69.3  0.29   1007.1 +234.4   9.7  0.0  0.0e+00  0.0e+00  22.0
  3 greedy    18.639 57.8  0.13   2295.2 +662.2  28.7  0.0  0.0e+00  0.0e+00  44.0
  6 baseline  4.143   0.1  1.00    676.6   +0.0   0.0  0.0  0.0e+00      n/a   0.0
  6 proposed  2.716   5.8  1.53    454.7  -32.8   8.7 16.0  7.2e-04  1.0e-01  10.3
  6 hybrid-ai 6.147  23.4  0.67   1105.4  +63.4   8.0 35.3  7.8e-04  3.8e-02   0.0
  6 zoltan    15.373  9.9  0.27   2567.9 +279.5  31.3  0.0  0.0e+00  0.0e+00  66.0
  6 diffusion 23.423  8.6  0.18   3929.6 +480.8  88.7  0.0  0.0e+00  0.0e+00  62.3
  6 greedy    65.695  6.3  0.06  11051.1 +1533.3 138.3 0.0  0.0e+00  0.0e+00  67.0
 12 baseline  7.082  14.4  1.00   1698.5   +0.0   0.0  0.0  0.0e+00      n/a   0.0
 12 proposed  6.410  10.1  1.10   1556.6   -8.4  28.7 21.3  1.6e-04  4.7e-04  49.0
 12 hybrid-ai 7.016  26.8  1.01   1657.5   -2.4   3.7 35.0  7.6e-04  1.9e-02   0.0
 12 zoltan    21.827 12.9  0.32   4614.0 +171.6  32.0  0.0  0.0e+00  0.0e+00  67.0
 12 diffusion 38.984 19.0  0.18   7953.1 +368.2 170.3  0.0  0.0e+00  0.0e+00  67.0
 12 greedy    66.552  8.2  0.11  13075.7 +669.8 145.3  0.0  0.0e+00  0.0e+00  67.0
 24 baseline  12.912 10.9  1.00   3216.9   +0.0   0.0  0.0  0.0e+00      n/a   0.0
 24 proposed  15.239  9.2  0.85   2983.2   -7.3  32.0  6.7  6.7e-04  4.4e-04  60.0
 24 hybrid-ai 15.143 46.3  0.85   2954.1   -8.2   6.0 25.0  8.9e-04  1.1e-01   0.0
 24 zoltan    37.588 23.1  0.34   7655.4 +138.0  32.0  0.0  0.0e+00  0.0e+00  67.0
 24 diffusion 53.361 18.7  0.24  10373.4 +222.5 251.0  0.0  0.0e+00  0.0e+00  67.0
 24 greedy    91.662 13.4  0.14  18380.4 +471.4 145.0  0.0  0.0e+00  0.0e+00  47.3
 48 baseline  18.070 22.4  1.00   3965.5   +0.0   0.0  0.0  0.0e+00      n/a   0.0
 48 proposed  16.122 21.8  1.12   3288.9  -17.1  31.7  9.3  5.5e-04  4.8e-04  57.3
 48 hybrid-ai 15.432 21.4  1.17   3122.8  -21.3   7.7 27.7  5.5e-04  6.5e-03   0.0
 48 zoltan    31.818 12.3  0.57   6224.1  +57.0  32.0  0.0  0.0e+00  0.0e+00  67.0
 48 diffusion 51.179  8.4  0.35  10059.0 +153.7 425.0  0.0  0.0e+00  0.0e+00  67.0
 48 greedy    87.435  5.4  0.21  17400.3 +338.8 142.0  0.0  0.0e+00  0.0e+00  53.7
 72 baseline  46.158  2.2  1.00   8972.8   +0.0   0.0  0.0  0.0e+00      n/a   0.0
 72 proposed  44.991  1.8  1.03   9054.2   +0.9  31.7  3.3  4.0e-04  2.6e-04  62.7
 72 hybrid-ai 44.306  4.7  1.04   8982.4   +0.1   9.3 31.0  6.2e-04  1.4e-02   0.0
 72 zoltan    64.616  1.9  0.71  12919.7  +44.0  32.0  0.0  0.0e+00  0.0e+00  67.0
 72 diffusion 69.628  2.8  0.66  13543.8  +50.9 508.0  0.0  0.0e+00  0.0e+00  67.0
 72 greedy    104.271 9.9  0.44  20532.7 +128.8 106.0  0.0  0.0e+00  0.0e+00  47.3

HEAT
 rk bal       wall   cv%   spd      E J    dE%   mig  apx  errmean    finL2 defer
  3 baseline  0.927   0.1  1.00    124.4   +0.0   0.0  0.0  0.0e+00      n/a   0.0
  3 proposed  0.936   1.2  0.99    127.4   +2.4   0.0 36.0  1.1e-05  4.2e-04   0.0
  3 hybrid-ai 1.530  32.9  0.61    237.2  +90.7   3.0 33.3  1.1e-05  3.6e-04   0.0
  3 zoltan    5.446   5.5  0.17    710.2 +470.9  19.7  0.0  0.0e+00  0.0e+00  43.3
  3 diffusion 0.941   0.2  0.99    118.6   -4.7   0.0  0.0  0.0e+00  0.0e+00   3.3
  3 greedy    5.972  17.1  0.16    765.8 +515.6  24.0  0.0  0.0e+00  0.0e+00  28.7
  6 baseline  1.094   2.4  1.00    189.1   +0.0   0.0  0.0  0.0e+00      n/a   0.0
  6 proposed  1.175   9.9  0.93    202.7   +7.2  20.7 53.0  8.1e-06  3.4e-04  25.3
  6 hybrid-ai 1.617  15.7  0.68    309.2  +63.5   3.0 59.7  7.6e-06  3.5e-04   0.0
  6 zoltan    10.560  2.3  0.10   1815.5 +860.2  32.0  0.0  0.0e+00  0.0e+00  67.0
  6 diffusion 4.873  29.4  0.22    835.2 +341.7  28.3  0.0  0.0e+00  0.0e+00  32.0
  6 greedy    18.509 15.3  0.06   3132.3 +1556.6  81.3 0.0  0.0e+00  0.0e+00  59.3
 12 baseline  6.224   4.7  1.00   1567.3   +0.0   0.0  0.0  0.0e+00      n/a   0.0
 12 proposed  4.032  31.2  1.54   1006.3  -35.8  30.0 19.3  7.5e-06  2.8e-04  49.7
 12 hybrid-ai 2.182  20.2  2.85    576.5  -63.2   2.7 63.3  9.4e-06  4.8e-04   0.0
 12 zoltan    14.291  6.4  0.44   3114.6  +98.7  32.0  0.0  0.0e+00  0.0e+00  67.0
 12 diffusion 11.880 29.4  0.52   2524.8  +61.1  70.0  0.0  0.0e+00  0.0e+00  52.3
 12 greedy    36.775 15.5  0.17   7208.3 +359.9 176.0  0.0  0.0e+00  0.0e+00  67.0
 24 baseline  15.145  7.4  1.00   3680.9   +0.0   0.0  0.0  0.0e+00      n/a   0.0
 24 proposed  19.811  5.6  0.76   3936.9   +7.0  31.0  9.7  5.1e-06  3.1e-04  58.3
 24 hybrid-ai 11.293  6.5  1.34   2233.5  -39.3   2.0 42.0  1.7e-05  7.1e-03   0.0
 24 zoltan    25.086  2.2  0.60   4908.9  +33.4  32.0  0.0  0.0e+00  0.0e+00  67.0
 24 diffusion 24.052 13.7  0.63   4710.7  +28.0 333.3  0.0  0.0e+00  0.0e+00  66.3
 24 greedy    68.415 10.8  0.22  13358.0 +262.9 301.7  0.0  0.0e+00  0.0e+00  67.0
 48 baseline  6.454  32.5  1.00   1653.5   +0.0   0.0  0.0  0.0e+00      n/a   0.0
 48 proposed  6.054  50.2  1.07   1293.6  -21.8  29.3 14.0  3.6e-06  9.2e-05  55.7
 48 hybrid-ai 7.828  11.8  0.82   1556.9   -5.8   1.3 55.0  6.9e-06  3.8e-04   0.0
 48 zoltan    22.469  5.4  0.29   4523.7 +173.6  32.0  0.0  0.0e+00  0.0e+00  67.0
 48 diffusion 27.194  7.5  0.24   5380.0 +225.4 512.0  0.0  0.0e+00  0.0e+00  67.0
 48 greedy    69.779 14.6  0.09  13615.2 +723.4 227.7  0.0  0.0e+00  0.0e+00  66.7
 72 baseline  37.254  1.0  1.00   7325.8   +0.0   0.0  0.0  0.0e+00      n/a   0.0
 72 proposed  39.176  8.2  0.95   7738.8   +5.6  30.7  7.7  2.7e-06  2.9e-04  60.7
 72 hybrid-ai 38.597  6.7  0.97   7831.0   +6.9   3.3 45.7  1.7e-05  6.2e-03   0.0
 72 zoltan    50.152  3.9  0.74   9818.4  +34.0  32.0  0.0  0.0e+00  0.0e+00  67.0
 72 diffusion 48.549 16.2  0.77   9434.9  +28.8 512.0  0.0  0.0e+00  0.0e+00  67.0
 72 greedy    106.391  5.3  0.35  20732.0 +183.0 311.0 0.0  0.0e+00  0.0e+00  67.0
```
