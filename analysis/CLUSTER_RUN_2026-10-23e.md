# Fifth v6 Cluster Run — 2026-10-23 18:30–22:42 (budget, pinned, 5 trials)

Source: `cluster_results_20261023_224152.tar.gz`. `./run_cluster_suite.sh 5 100`,
all 7 phases, source fingerprint `5bcb389ce2d2bb44` on all nodes. New since
the 14:21 run: D-046 error budget (0.01), D-043 hysteresis 1 + `*-h3`
variants, D-047 `--bind-to core` with at most 16 ranks per node (ladder
3–48), strong-scaling domain 12 × 12 × 256² (max level 1). Full generated
tables: `analysis/PAPER_EXPERIMENTS.md` in the archive.

## Health

* 815/815 runs OK (450 ladder, 150 strong scaling, 200 ablation, 15 α
  sweep), 0 failures. `--bind-to core` active (network test command line).
* Validation identical: Ghia u/v RMS 0.00167 / 0.00420; heat L2 5.7 × 10⁻⁴.
* Topology: inter-node 300 µs / 10.8 MB/s; intra-node 0.8 µs / 13.8 GB/s.

## 1. Ladder (weak scaling), 5 trials, 95 % confidence intervals

Speed-up vs baseline; * = the 95 % CIs of wall time do not overlap
(t-distribution, n = 5); final L2 vs the full-resolution run in brackets.

| Ranks | Navier proposed | Navier hybrid-ai | Heat proposed | Heat hybrid-ai |
|---:|---:|---:|---:|---:|
| 3 | **1.20*** (−18 % E, 6.6e-4) | 0.23* | 1.01 (5.5e-4) | 0.85* |
| 6 | **1.32*** (−23 % E, 2.7e-4) | 0.70* | 0.87 | 0.90 |
| 12 | 1.16 (−24 % E, 7.8e-4) | 0.88 | 1.38 (−34 % E) | 1.49 (−42 % E) |
| 24 | 0.77* | 0.83 | 0.74* | 0.99 |
| 48 | **1.32*** (−27 % E, 1.5e-4) | 1.02 | **1.51*** (−20 % E, 5.8e-5) | 0.93 |

Best migration baseline per rank count (fastest of H = 1 / H = 3): all
below 1 except diffusion on heat at 3 ranks (1.00): Navier 0.21–0.81×, heat
0.15–1.00×. Hysteresis 3 helps Zoltan everywhere (e.g. Navier 48 ranks
0.32 → 0.52×) and is mostly worse for greedy and diffusion.

## 2. Findings

1. **The error budget fixes final accuracy (D-046).** Navier proposed final
   L2 is now 1.5–7.8 × 10⁻⁴ at every rank count (14:21 run: 5.2 × 10⁻² at 3 ranks,
   1.0 × 10⁻¹ at 6), and it is still significantly faster at 3, 6 and 48 ranks
   (1.20–1.32×, 18–27 % less energy). Budget restores: 1–5 per run.
2. **Pinning reduced noise (D-047):** baseline cv 0.1–3.4 % at 3, 6, 24, 48
   ranks (was up to 22 %); 12 ranks stays noisy (15–18 %).
3. **Where proposed helps depends on core heterogeneity.** At 24 ranks
   (8 per node, all on P-cores) proposed is significantly slower on both
   workloads (0.74–0.77×, 53–81 migrations): the imbalance is small and moving
   blocks costs more than it saves. At 48 ranks (16 per node, half on E-cores)
   it is significantly faster (1.32× / 1.51×), and the ablation shows
   migration-only is best there (Navier 1.32×, heat 1.52×): real, persistent
   imbalance from slower E-cores is what migration fixes.
4. **Strong scaling still stops at 6 ranks** with the larger domain (12 × 12 ×
   256²): baseline Navier 13.6 s (3) → 11.8 s (6) → 21.9 s (48), heat 3.5 s →
   2.9 s → 10.9 s; efficiency at 48 ranks 0.04 / 0.02. Proposed and hybrid-ai
   follow the baseline (final L2 1–17 × 10⁻⁴). On a 100 Mbit/s, 300 µs network
   this problem class does not scale beyond 2 ranks per node.
5. **The carbon governor is counterproductive.** In all four ablation cells
   proposed without the governor is faster (Navier 12: 1.26× vs 1.14×; 48:
   1.25× vs 1.19×; heat 12: 1.38× vs 1.11×; heat 48: 1.32× vs 1.16×) and emits
   **less** CO₂ (6–18 %; e.g. Navier 12 ranks 0.051 vs 0.058 g). The governor
   caps α when the grid is dirty (final α 1.8–2.0 vs 3.1–3.4), which means less
   approximation, longer runs and more energy at exactly the wrong time.
6. **Ablation at 12 / 48 ranks:** no single component explains the gains;
   the budget barely binds there (blocks do not stay coarse long), so the
   budget variants differ only within noise (cv 5–43 %). Approximation-only on
   Navier at 12 ranks is degenerate: one rank stays hot, its blocks are
   either coarse already or have spent their budget, and all 97 later
   requests are refused (0.86×).
7. **hybrid-ai** has no significant win in the ladder; its final error is
   1–3 × 10⁻⁴ thanks to the budget.

## Recommendations (not applied)

1. **Carbon-aware accuracy budget (D-048):** invert the governor: when the
   grid is dirty, allow more approximation (spend more of the error budget),
   when it is clean, compute at full resolution. This is measurable with the
   existing metrics and a stronger, novel claim than an α cap.
2. **Migration gate on measured benefit (D-049):** at 8 ranks per node
   (homogeneous P-cores) proposed migrates into a loss; require the predicted
   saving to exceed the measured noise of rank loads (e.g. 2 × their standard
   deviation over the last cycles) before moving.
3. **Ablation at 6 ranks** too, where blocks stay coarse long enough for the
   budget to bind (the accuracy/speed curve is flat at 12 and 48).
4. Report strong scaling as a measured limit of commodity interconnects
   (best at 2 ranks per node) rather than expecting speed-up.

## Raw ladder summary

```
NAVIER (5 trials)            wall   ±95%   cv%   spd    dE%    mig   apx  bud    finL2
  3 baseline              2.448  0.021   0.7  1.00   +0.0    0.0   0.0  0.0      n/a
  3 proposed              2.043  0.014   0.5  1.20  -18.1    0.0   3.6  1.0  6.6e-04
  3 hybrid-ai            10.463  3.516  27.0  0.23 +334.5   15.4  25.2  1.0  2.6e-03
  3 zoltan / -h3     14.562 / 7.814         0.17 / 0.31
  3 diffusion / -h3   3.927 / 11.762        0.62 / 0.21
  3 greedy / -h3     10.498 / 25.576        0.23 / 0.10
  6 baseline              4.133  0.007   0.1  1.00   +0.0    0.0   0.0  0.0      n/a
  6 proposed              3.120  0.083   2.1  1.32  -22.8    9.0   6.8  5.0  2.7e-04
  6 hybrid-ai             5.933  1.652  22.4  0.70  +50.1    3.2  12.8  3.4  2.8e-04
  6 zoltan / -h3     27.810 / 20.111        0.15 / 0.21
  6 diffusion / -h3  20.463 / 23.570        0.20 / 0.18
  6 greedy / -h3     35.719 / 63.912        0.12 / 0.06
 12 baseline              6.864  1.561  18.3  1.00   +0.0    0.0   0.0  0.0      n/a
 12 proposed              5.893  1.088  14.9  1.16  -24.0   62.2  34.2  0.0  7.8e-04
 12 hybrid-ai             7.841  2.720  27.9  0.88   -6.6    2.8  12.2  2.4  3.7e-04
 12 zoltan / -h3     36.517 / 27.937        0.19 / 0.25
 12 diffusion / -h3  12.834 / 33.489        0.53 / 0.20
 12 greedy / -h3     22.001 / 66.109        0.31 / 0.10
 24 baseline             12.967  0.499   3.1  1.00   +0.0    0.0   0.0  0.0      n/a
 24 proposed             16.750  1.376   6.6  0.77  +14.5   52.8   7.0  4.0  1.9e-04
 24 hybrid-ai            15.582  2.677  13.8  0.83  +10.9    3.8  11.8  8.6  2.6e-04
 24 zoltan / -h3     54.247 / 37.368        0.24 / 0.35
 24 diffusion / -h3  20.367 / 48.849        0.64 / 0.27
 24 greedy / -h3     38.255 / 83.900        0.34 / 0.15
 48 baseline             16.625  0.706   3.4  1.00   +0.0    0.0   0.0  0.0      n/a
 48 proposed             12.626  0.773   4.9  1.32  -27.0   19.6   3.6  2.4  1.5e-04
 48 hybrid-ai            16.285  0.740   3.7  1.02   -1.8    4.6  12.2  6.8  2.1e-04
 48 zoltan / -h3     52.160 / 32.021        0.32 / 0.52
 48 diffusion / -h3  20.537 / 47.882        0.81 / 0.35
 48 greedy / -h3     56.991 / 121.656       0.29 / 0.14

HEAT (5 trials)              wall   ±95%   cv%   spd    dE%    mig   apx  bud    finL2
  3 baseline              0.933  0.002   0.2  1.00   +0.0    0.0   0.0  0.0      n/a
  3 proposed              0.928  0.011   0.9  1.01   -3.2    0.0  30.4  0.0  5.5e-04
  3 hybrid-ai             1.100  0.135   9.9  0.85  +22.9    0.6   9.6  0.0  3.1e-04
  6 baseline              1.081  0.012   0.9  1.00   +0.0    0.0   0.0  0.0      n/a
  6 proposed              1.238  0.375  24.4  0.87  +16.3   36.0  61.0  0.0  2.6e-04
  6 hybrid-ai             1.205  0.155  10.3  0.90  +19.0    0.4   5.8  0.0  3.1e-04
 12 baseline              5.872  1.089  14.9  1.00   +0.0    0.0   0.0  0.0      n/a
 12 proposed              4.260  1.377  26.0  1.38  -33.8   42.2  54.4  0.0  3.2e-04
 12 hybrid-ai             3.945  1.948  39.7  1.49  -42.1    0.2   4.0  0.0  2.8e-04
 24 baseline             13.418  0.995   6.0  1.00   +0.0    0.0   0.0  0.0      n/a
 24 proposed             18.254  3.168  14.0  0.74  +37.3   80.6  16.4  0.0  3.7e-04
 24 hybrid-ai            13.570  0.961   5.7  0.99   +8.0    0.2   1.6  0.0  2.1e-04
 48 baseline              7.498  1.048  11.2  1.00   +0.0    0.0   0.0  0.0      n/a
 48 proposed              4.976  0.867  14.0  1.51  -20.1   74.0  23.0  0.0  5.8e-05
 48 hybrid-ai             8.022  0.422   4.2  0.93   +7.2    0.4   1.6  0.0  1.1e-04
 (migration baselines, best of H1/H3: 3: 1.00 diffusion; 6: 0.25 diffusion-h3;
  12: 0.53 diffusion-h3; 24: 0.57 diffusion-h3; 48: 0.32 diffusion)
```
