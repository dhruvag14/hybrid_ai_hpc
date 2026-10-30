# Third v6 Cluster Run — 2026-10-23 12:12–13:48 (100 steps; D-038–D-040)

Source: `cluster_results_20261023_134813.tar.gz`. `./run_cluster_suite.sh 3 100`,
3 × i9-12900, source fingerprint `121835cd12fb78a5` on all nodes. New since
the 11:50 run: D-038 (error measurement), D-039 (hybrid-ai same-node target),
D-040 (intra-node bandwidth in proposed's move cost). 100 steps per run
(was 30), so absolute times are not comparable with earlier runs.

## Health

* 216/216 benchmark rows + 15 α-sweep runs complete, no failures.
* Phase 0 identical: Ghia u/v RMS 0.00167 / 0.00420 (45.8 s), heat L2 5.7 × 10⁻⁴.
* Topology probe: inter-node 300 µs / 10.7 MB/s; **intra-node 0.8 µs /
  10.7 GB/s median** (up to 15.7 GB/s). 3-rank runs have no same-node pair and
  keep the network value, as designed.

## Speed-up vs baseline (same rank count) and energy

| Ranks | Navier proposed | hybrid-ai | diffusion | Heat proposed | hybrid-ai | diffusion |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | **1.24** (−19 % E) | 0.21 | 0.67 | 0.99 | 0.42 | 0.99 |
| 6 | **1.29** (−23 % E) | 0.61 | 0.22 | 0.98 | 0.53 | 0.16 |
| 12 | **1.49** (−24 % E) | 1.15 | 0.85 | **1.65** (−30 % E) | 1.36 | 0.39 |
| 24 | 0.77 | **1.07** | 0.70 | 0.70 | **1.02** | 0.49 |
| 48 | 1.36 | **1.41** (−27 % E) | 0.83 | 1.00 | **1.59** (−40 % E) | 0.32 |
| 72 | 1.02 | **1.05** (−5 % E) | 0.84 | 1.06 | **1.10** (−10 % E) | 0.93 |

Zoltan 0.05–0.50× and greedy 0.04–0.62× everywhere. One of the two
SL-HLB variants is fastest in 10 of 12 configurations (not heat 3/6, where
nothing beats the baseline).

## Findings

1. **D-040 works:** proposed now migrates within nodes (17–89 moves per run at
   6–72 ranks; 0 at 3 ranks, where no move stays inside a node). The α sweep is
   no longer flat in migrations (58–87 per run at 12/24 ranks), but its
   wall-time spread is still noise.
2. **But proposed now over-migrates at 24 ranks** (79–82 moves, 0.70–0.77×):
   with moves almost free, it reacts to small measured imbalances. Same
   pattern as greedy/diffusion (D-037: hysteresis needed).
3. **D-039 works:** hybrid-ai's migrations are almost all same-node
   (e.g. Navier 48 ranks: 8.0 of 8.0); it is now the best balancer at 24–72
   ranks on both workloads (1.02–1.59×) and uses 5–40 % less energy there.
4. **Error measurement (D-038): the typical error dropped a lot** (Navier
   mean 4–10 × 10⁻⁴ at 6–72 ranks, was 1–4 × 10⁻²), but single huge samples
   remained (max 0.4–2.9, one per affected run, always reverted). **Cause found
   and fixed after the run (D-041):** the perturbation event was injected into
   a just-coarsened block while its saved fine copy was not, so the first-step
   comparison saw the event as error. WSL, 100 steps, 3/6/12 ranks × 2
   workloads × proposed/hybrid-ai: 0 samples above 0.05, max 4 × 10⁻³ (the
   unfixed build gave 3.73 on the same case).
5. **Online RL is not converging:** mean reward per trigger moves between −45
   and −0.2 over 83 triggers with no trend; entropy 1.10 → 0.67 → 0.95. The
   error-spike bug (finding 4) fed some large penalties into it.
6. **Weak scaling is poor** (see below): times grow with rank count because
   the problem grows with rank count.

## Scaling: why time grows with ranks

The suite runs **weak scaling**: blocks per side M = ⌈√(3 × ranks)⌉, so the
domain grows with the rank count (9 blocks at 3 ranks, 225 at 72). Ideal weak
scaling is constant time; measured (baseline):

| Navier | 3 | 6 | 12 | 24 | 48 | 72 |
|---|---:|---:|---:|---:|---:|---:|
| wall (s) | 2.43 | 4.14 | 7.50 | 12.60 | 19.72 | 45.32 |
| cell updates (×10⁸) | 2.2 | 3.6 | 4.5 | 7.4 | 10.9 | 14.8 |
| throughput (×10⁷ cells/s) | 9.1 | 8.7 | 6.0 | 5.9 | 5.5 | 3.3 |
| compute rate per rank (×10⁷ cells/s) | 13.0 | 10.1 | 9.4 | 7.3 | 3.1 | 3.1 |
| halo traffic (MB) | 27 | 58 | 122 | 213 | 415 | 615 |

Causes, all measured:
* **Halo traffic grows with the domain** (27 → 615 MB) and the cross-node
  part shares one 100 Mbit/s link per node.
* **Per-core speed falls by 4×** from 3 to 72 ranks: beyond 8 ranks per node
  the ranks land on E-cores and Hyper-Threading siblings, and share memory
  bandwidth (72 ranks = 24 per node = every hardware thread).
* **"Communication" includes waiting:** `comm_time` is time inside the halo
  exchange, which includes waiting for the slowest neighbour, so imbalance and
  slow cores show up as communication (84–99 %).
* Several collectives per step (table sync, load gather, decision broadcast,
  error reduce) at 300 µs latency.

Total throughput (cells/s) at 72 ranks is lower than at 3 ranks, so adding
ranks makes the cluster slower overall for this problem size. A strong-scaling
experiment (fixed domain, e.g. `--blocks-per-side 9`, 3 → 72 ranks) has not
been run yet.

## Raw summary (mean of 3 trials)

Columns: wall (s), cv, speed-up, RAPL energy (J), dE, compute and
communication per rank (s), communication %, throughput, migrations, MB
moved, same-node RL migrations, approximations applied, refused, reverts,
error mean/max, divergence (Navier) or conservation error (heat).

```
NAVIER
 rk bal       n     wall   cv%   spd      E J    dE%  comp/rk  comm/rk comm%   cells/s   mig     MB  loc  apx  ref  rev  errmean   errmax      phys
  3 baseline  3    2.425   0.6  1.00    291.0   +0.0   0.5668    1.414  71.4 9.147e+07   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.93e-02
  3 proposed  3    1.950   2.8  1.24    237.0  -18.6   0.2535    1.141  81.8 6.917e+07   0.0    0.0  0.0 45.0 35.3  1.0  3.3e-02  2.3e+00  4.85e-02
  3 hybrid-ai 3   11.648   8.4  0.21   1546.7 +431.5   0.3737    7.633  95.3 1.678e+07  18.0   96.3  0.0 30.3  0.7  0.3  5.0e-02  1.7e+00  2.87e-02
  3 zoltan    3   16.105   5.1  0.15   1894.5 +551.0   0.5347    7.660  93.5 1.377e+07  45.3   91.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.93e-02
  3 diffusion 3    3.594  35.7  0.67    430.4  +47.9   0.5441    2.345  81.2 6.171e+07   1.3    8.5  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.93e-02
  3 greedy    3    8.364   3.9  0.29   1007.6 +246.3   0.5161    5.734  91.7 2.651e+07  10.7   61.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.93e-02
  6 baseline  3    4.140   0.4  1.00    675.5   +0.0   0.5926    2.544  81.1 8.673e+07   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.18e-02
  6 proposed  3    3.217   5.3  1.29    523.8  -22.5   0.2129    2.186  91.1 5.535e+07  17.0   53.6  0.0 14.7 65.3  0.0  8.0e-04  6.8e-03  3.87e-02
  6 hybrid-ai 3    6.763  31.1  0.61   1172.0  +73.5   0.3352    3.572  91.4 3.789e+07   7.3   36.6  4.0 30.7 13.7  0.3  2.8e-02  2.9e+00  3.05e-02
  6 zoltan    3   22.465  14.0  0.18   3666.8 +442.8   0.4584    7.619  94.3 1.598e+07  60.3  176.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.18e-02
  6 diffusion 3   18.872  22.4  0.22   3106.5 +359.9   0.4428   12.426  96.6 1.903e+07  70.0  176.4  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.18e-02
  6 greedy    3   36.172  22.5  0.11   5980.4 +785.3   0.4471   18.092  97.6 9.926e+06 162.0  369.4  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.18e-02
 12 baseline  3    7.503  17.0  1.00   1657.0   +0.0   0.3989    4.236  91.4 5.974e+07   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.87e-02
 12 proposed  3    5.046  11.4  1.49   1265.8  -23.6   0.3281    2.855  89.7 8.282e+07  50.0  137.7  0.0 46.0  1.0  0.3  3.5e-02  1.5e+00  1.87e-02
 12 hybrid-ai 3    6.535   6.7  1.15   1700.1   +2.6   0.2416    3.796  94.0 4.799e+07   4.0   18.6  3.7 39.7  7.3  0.0  6.2e-04  4.2e-03  2.17e-02
 12 zoltan    3   40.599   6.8  0.18   8073.7 +387.3   0.3404   14.220  97.7 1.104e+07  96.0  319.6  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.87e-02
 12 diffusion 3    8.853  41.9  0.85   1879.8  +13.4   0.3662    4.986  93.2 5.063e+07  12.3   34.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.87e-02
 12 greedy    3   20.217  29.9  0.37   4102.9 +147.6   0.3850   11.020  96.6 2.217e+07  13.7   38.4  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.87e-02
 24 baseline  3   12.602   5.2  1.00   2528.1   +0.0   0.4237    6.734  94.1 5.854e+07   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.56e-02
 24 proposed  3   16.344   4.9  0.77   3213.7  +27.1   0.3764    9.244  96.1 4.010e+07  79.0  258.4  0.0 16.7  1.3  0.0  5.1e-04  2.8e-03  1.99e-02
 24 hybrid-ai 3   11.802   8.7  1.07   2574.2   +1.8   0.2227    6.313  96.6 3.626e+07   3.0    8.0  3.0 10.7 30.0  0.0  9.8e-04  4.9e-03  2.46e-02
 24 zoltan    3   56.919  10.2  0.22  11088.3 +338.6   0.3406   18.036  98.1 1.296e+07  97.0  510.2  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.56e-02
 24 diffusion 3   17.886  33.0  0.70   3514.0  +39.0   0.3904   13.907  97.3 4.125e+07  34.3   46.8  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.56e-02
 24 greedy    3   45.003  32.9  0.28   8793.6 +247.8   0.3960   23.828  98.4 1.639e+07   8.7   31.2  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.56e-02
 48 baseline  3   19.716  11.6  1.00   3854.8   +0.0   0.7364   13.058  94.7 5.504e+07   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.33e-02
 48 proposed  3   14.525  13.1  1.36   2961.3  -23.2   0.5978    8.911  93.7 6.780e+07  74.7  143.1  0.0  8.7 13.7  0.0  5.9e-04  3.0e-03  1.15e-02
 48 hybrid-ai 3   13.994  16.9  1.41   2802.3  -27.3   0.6498    8.771  93.1 6.273e+07   8.0   21.1  8.0 25.3 12.7  0.0  4.8e-04  4.2e-03  1.69e-02
 48 zoltan    3   54.685   3.9  0.36  10703.4 +177.7   0.4778   22.443  97.9 1.985e+07  97.0  288.6  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.33e-02
 48 diffusion 3   23.762   8.4  0.83   4667.3  +21.1   0.5799   13.656  95.9 4.567e+07 203.0  254.5  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.33e-02
 48 greedy    3   56.700  10.2  0.35  11091.4 +187.7   0.5403   36.951  98.6 1.914e+07  56.7   46.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.33e-02
 72 baseline  3   45.315   1.7  1.00   8792.6   +0.0   0.6719    8.492  92.7 3.275e+07   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.24e-02
 72 proposed  3   44.228   4.0  1.02   8565.9   -2.6   0.6015    9.832  94.2 3.266e+07  84.0  308.3  0.0  4.3  8.7  0.0  3.8e-04  7.8e-04  1.18e-02
 72 hybrid-ai 3   42.956   2.6  1.05   8360.2   -4.9   0.5130    8.623  94.4 2.648e+07  10.7   30.5 10.7 25.7 14.3  0.0  5.8e-04  4.2e-03  1.20e-02
 72 zoltan    3   95.814   3.7  0.47  18535.0 +110.8   0.5084   21.265  97.7 1.549e+07  97.0  431.1  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.24e-02
 72 diffusion 3   53.808   3.4  0.84  10467.8  +19.1   0.5657   13.205  95.9 2.758e+07 150.3  171.8  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.24e-02
 72 greedy    3   87.494   7.5  0.52  16978.4  +93.1   0.5727   40.814  98.6 1.696e+07  45.7  109.5  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.24e-02

HEAT
 rk bal       n     wall   cv%   spd      E J    dE%  comp/rk  comm/rk comm%   cells/s   mig     MB  loc  apx  ref  rev  errmean   errmax      phys
  3 baseline  3    0.929   0.3  1.00    117.6   +0.0   0.1087    0.433  79.9 4.430e+08   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  6.55e-11
  3 proposed  3    0.942   0.8  0.99    128.0   +8.8   0.1011    0.407  80.1 3.839e+08   0.0    0.0  0.0 40.3  0.0  1.0  7.2e-03  4.3e-01  2.32e-05
  3 hybrid-ai 3    2.198  22.9  0.42    330.3 +180.8   0.1053    1.261  92.3 1.689e+08   4.7    9.9  0.0 17.0  0.0  0.3  1.9e-02  6.5e-01  3.72e-05
  3 zoltan    3   10.172  25.6  0.09   1330.8 +1031.3   0.1228    3.419  96.5 4.047e+07  29.0   58.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  6.55e-11
  3 diffusion 3    0.939   0.4  0.99    120.0   +2.1   0.1091    0.435  79.9 4.384e+08   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  6.55e-11
  3 greedy    3    7.643  29.4  0.12    980.2 +733.3   0.1150    4.663  97.6 5.387e+07  36.0   74.1  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  6.55e-11
  6 baseline  3    1.093   1.0  1.00    189.3   +0.0   0.0956    0.500  84.0 6.200e+08   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  3.40e-05
  6 proposed  3    1.109   2.1  0.98    187.5   -1.0   0.0890    0.489  84.6 5.543e+08  36.0   47.7  0.0 61.0  0.0  0.0  7.2e-06  5.9e-05  6.74e-05
  6 hybrid-ai 3    2.044  21.8  0.53    390.0 +106.0   0.0916    0.894  90.7 2.902e+08   3.7    7.7  2.3 39.0  0.0  0.0  1.1e-05  1.3e-04  4.31e-05
  6 zoltan    3   21.505   7.0  0.05   3672.4 +1839.7   0.1186    4.765  97.6 3.150e+07  97.0  176.8  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  3.40e-05
  6 diffusion 3    6.983   8.9  0.16   1206.5 +537.3   0.1034    3.079  96.8 9.700e+07  52.3   93.1  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  3.40e-05
  6 greedy    3   24.963   3.6  0.04   4301.4 +2172.0   0.1177   11.773  99.0 2.713e+07 159.3  286.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  3.40e-05
 12 baseline  3    6.715  15.1  1.00   1373.7   +0.0   0.0683    1.406  95.4 1.205e+08   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  4.87e-05
 12 proposed  3    4.078  35.3  1.65    965.2  -29.7   0.0632    1.282  95.3 1.851e+08  62.3   66.5  0.0 34.7  0.0  0.3  8.1e-03  5.5e-01  6.41e-05
 12 hybrid-ai 3    4.930  29.0  1.36   1259.8   -8.3   0.0611    1.208  95.2 1.448e+08   3.0    5.7  2.0 40.3  0.0  0.0  8.1e-06  1.3e-04  9.16e-05
 12 zoltan    3   30.458  10.5  0.22   6178.0 +349.7   0.0839    8.556  99.0 2.656e+07  97.0  204.5  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  4.87e-05
 12 diffusion 3   17.301  12.9  0.39   3446.6 +150.9   0.0785    5.570  98.6 4.675e+07  83.0  120.2  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  4.87e-05
 12 greedy    3   27.307  11.1  0.25   5461.0 +297.5   0.0826    9.649  99.2 2.962e+07 162.0  221.9  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  4.87e-05
 24 baseline  3   13.547   3.4  1.00   2709.1   +0.0   0.0706    2.156  96.8 9.332e+07   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  3.03e-05
 24 proposed  3   19.310   2.7  0.70   3773.4  +39.3   0.0836    4.837  98.3 6.233e+07  81.7   98.9  0.0 15.3  0.0  0.0  3.6e-06  1.6e-05  4.12e-05
 24 hybrid-ai 3   13.242  18.8  1.02   2590.6   -4.4   0.0390    1.761  97.8 5.286e+07   2.7    3.5  2.7 49.0 14.0  0.0  1.2e-05  1.7e-04  3.89e-05
 24 zoltan    3   38.740   4.7  0.35   7546.2 +178.5   0.0804    6.645  98.8 3.263e+07  97.0  205.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  3.03e-05
 24 diffusion 3   27.762   6.5  0.49   5418.0 +100.0   0.0863    8.826  99.0 4.554e+07 293.3  259.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  3.03e-05
 24 greedy    3   58.217   5.5  0.23  11378.7 +320.0   0.0915   21.286  99.6 2.171e+07 671.3  506.6  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  3.03e-05
 48 baseline  3    7.429  32.4  1.00   1530.5   +0.0   0.0803    2.146  96.4 2.201e+08   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  5.22e-05
 48 proposed  3    7.456  28.1  1.00   1477.0   -3.5   0.1107    2.885  96.3 2.171e+08  72.7   92.4  0.0 24.3  0.0  0.0  5.3e-07  1.9e-06  4.97e-05
 48 hybrid-ai 3    4.658   6.0  1.59    912.1  -40.4   0.0356    1.177  97.1 1.907e+08   1.7    2.5  1.7 72.3  7.0  0.0  6.6e-06  1.7e-04  2.05e-05
 48 zoltan    3   36.761   9.3  0.20   7132.0 +366.0   0.0698    6.286  98.9 4.448e+07  97.0  205.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  5.22e-05
 48 diffusion 3   23.020  28.6  0.32   4492.8 +193.6   0.0922    7.914  98.8 7.102e+07 285.0  162.5  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  5.22e-05
 48 greedy    3   43.150  20.4  0.17   8439.1 +451.4   0.0700   18.282  99.6 3.789e+07 105.7   82.9  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  5.22e-05
 72 baseline  3   39.528   0.5  1.00   7699.3   +0.0   0.0666    1.179  94.7 4.326e+07   0.0    0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  8.96e-05
 72 proposed  3   37.427   2.8  1.06   7279.7   -5.4   0.0692    1.709  96.1 4.408e+07  88.7   90.7  0.0  8.3  0.0  0.0  5.5e-06  8.3e-05  8.65e-05
 72 hybrid-ai 3   35.885   3.5  1.10   6948.0   -9.8   0.0374    1.008  96.4 2.877e+07   3.7    3.4  3.7 41.0 25.3  0.0  1.6e-05  2.0e-04  1.23e-04
 72 zoltan    3   79.707   3.3  0.50  15549.2 +102.0   0.0672    5.352  98.8 2.145e+07  97.0  203.2  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  8.96e-05
 72 diffusion 3   42.288   8.9  0.93   8262.0   +7.3   0.0828    2.368  96.6 4.044e+07 290.3  117.1  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  8.96e-05
 72 greedy    3   64.254   7.2  0.62  12509.3  +62.5   0.0589   17.733  99.7 2.661e+07 108.3   57.8  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  8.96e-05
```
