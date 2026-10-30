# First v6 Cluster Run — 2026-10-23 (everything measured)

Source: `cluster_results_20261023_103536.tar.gz`. `./run_cluster_suite.sh 3 30`,
3 × i9-12900, 72 slots, MPI over `cl0` (192.168.250.0/24), 100 Mbit/s switch.
09:35 → 10:35 IST. Simulator v6 (DECISION_LOG D-029–D-034).
**Excluded:** Navier `greedy`, 72 ranks, trial 2 (515.6 s): the router was
switched off during that trial (author's note).

## Health

* 231/231 runs completed, 0 failures or timeouts.
* **Phase 0 validation on the cluster** (16 ranks, halo exchange over
  Ethernet) reproduces the WSL results exactly: Ghia u RMS 0.00167 / v RMS
  0.00420, heat relative L2 5.7 × 10⁻⁴ (`results/ghia_validation.csv`).
* Network: latency median 300 µs (138–502), bandwidth 10.7 MB/s (9.9–11.0).
* RAPL read on all 3 nodes every run. The i9-12900 exposes only the
  **package** domain (no DRAM, no psys), so energy and carbon cover the CPU
  packages (`CARBON_BASIS = package+dram`, DRAM = 0).

## Speed-up and measured energy vs baseline (same rank count)

| Ranks | Heat: proposed | hybrid-ai | zoltan | diffusion | greedy | Navier: proposed | hybrid-ai | zoltan | diffusion | greedy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1.04 | 0.67 | 0.08 | 0.99 | 0.06 | **1.52** (−34 % E) | 0.16 | 0.24 | 0.88 | 0.36 |
| 6 | **1.83** (−44 % E) | 1.22 | 0.22 | 0.22 | 0.19 | **1.90** (−48 % E) | 0.71 | 0.45 | 0.23 | 0.23 |
| 12 | 1.32 | **1.64** (−21 % E) | 0.31 | 0.42 | 0.39 | **1.50** (−31 % E) | 0.61 | 0.25 | 0.61 | 0.74 |
| 24 | **1.16** (−11 % E) | 0.92 | 0.41 | 0.34 | 0.31 | 1.00 | 0.89 | 0.36 | 0.62 | 0.74 |
| 48 | **1.09** (−10 % E) | 1.06 | 0.40 | 0.43 | 0.59 | 1.00 | 0.92 | 0.41 | 0.65 | 0.60 |
| 72 | **1.07** (−7 % E) | 1.06 | 0.54 | 0.80 | 0.67 | **1.06** (−5 % E) | 1.00 | 0.54 | 0.91 | 0.67† |

† 2 trials (one excluded). Energy (RAPL) tracks wall time closely at
~190–260 W for the three packages.

## What the results say

1. **The cluster is communication-bound.** Communication is 73–99.8 % of
   the per-rank time, above 97 % from 12 ranks up. In the 100-step stress run
   (24 ranks): compute 1.4 s vs communication 213.6 s (summed over ranks).
   Most of it is halo exchange (up to 203 MB per run) over the 100 Mbit/s link.
2. **Process placement is the main cause.** `--map-by node` puts rank r on
   node r mod 3, but the Hilbert partition gives consecutive ranks
   neighbouring chunks. Computed from the actual partition: 85–92 % of
   rank-to-rank block faces cross nodes at 12–72 ranks; contiguous placement
   (`--map-by ppr:⌈ranks/3⌉:node`) would make it 32 % / 37 % / 14 % / 14 % at
   12 / 24 / 48 / 72 ranks (DECISION_LOG D-035).
3. **SL-HLB (proposed) is the best balancer in 11 of 12 configurations**
   (hybrid-ai wins heat at 12 ranks): Navier 1.50–1.90× and 31–48 % less energy
   at 3–12 ranks; heat 1.83× at 6 ranks, 1.07–1.32× at 12–72. It never migrated:
   with measured costs, moving a 1–6 MB block over 10.7 MB/s never pays back
   within 10 steps, so it always approximated (27 approximations per run).
   Because the runs are communication-bound, much of the gain comes from the
   coarsened blocks' smaller halos (e.g. Navier 6 ranks: 11.2 vs 14.7 MB), not
   from saved computation.
4. **Approximation has a measured accuracy cost, and the limit is not enforced.**
   Navier error 1.4–2.7 × 10⁻² per step, above the 0.02 limit at 12 ranks
   (2.7 × 10⁻²). The α guard only lowers α, and proposed approximates whenever
   migration does not pay, so the limit is advisory. At 3 ranks proposed's
   divergence is 0.140 vs 0.013 for baseline (10× worse). Heat error stays
   ~5 × 10⁻⁵ (D-036).
5. **Every migration-based balancer loses on this network.** Zoltan (0.08–0.54×),
   diffusion and greedy (as low as 0.06×) move 1–6 MB blocks dozens to hundreds
   of times (greedy heat 24 ranks: 221 migrations), and each move also breaks
   locality (halo grows, e.g. 25.8 vs 16.2 MB). With communication dominant,
   measured compute imbalance is small and noisy, so greedy/diffusion chase noise.
6. **hybrid-ai learned to stop migrating.** From the neutral start the mean
   reward rose from −25.8 (trigger 1) to about −1 (triggers 20–30), and
   migrations in its training batches fell from 3 to 0. Its decisions shifted
   to approximate/none as the campaign went on (Navier 3 ranks 6.7 migrate →
   72 ranks 3.7). It still trails proposed, partly because roughly a third of its
   choices are "no action".
7. **The α sweep is flat again, for a real reason now.** Proposed made 0
   migrations at every α, so α (which only weights migrate vs approximate)
   changed nothing; wall-time differences are noise (cv up to 30 %).
8. **Small configurations are noisy.** 3–6-rank runs last 0.25–3 s; cv reaches
   25–98 % for some balancers. 30 steps is too short for them.

## Raw summary (mean of 3 trials; dE = energy vs baseline)

```
NAVIER
 rk balancer    n   wall s   cv% speedup  energy J    dE%    gCO2   mig     MB  apx      err  halo MB comm% shad%      div
  3 baseline    3    0.590   0.4    1.00      75.3   +0.0  0.0031   0.0    0.0  0.0  0.0e+00      6.3  72.8   0.0  1.27e-02
  3 proposed    3    0.388   0.7    1.52      49.4  -34.4  0.0020   0.0    0.0 27.0  1.4e-02      4.4  85.7  39.5  1.40e-01
  3 hybrid-ai   3    3.751  25.6    0.16     481.3 +539.3  0.0194   6.3   31.9  5.0  1.1e-02      9.8  96.3   1.8  1.47e-02
  3 zoltan      3    2.485   8.9    0.24     306.3 +306.9  0.0122   8.7    6.3  0.0  0.0e+00      7.7  86.4   0.0  1.27e-02
  3 diffusion   3    0.667   4.7    0.88      84.3  +12.0  0.0035   0.0    0.0  0.0  0.0e+00      9.1  76.9   0.0  1.27e-02
  3 greedy      3    1.620  98.2    0.36     200.1 +165.8  0.0077   1.3    8.5  0.0  0.0e+00      8.7  89.7   0.0  1.27e-02
  6 baseline    3    3.034  23.4    1.00     512.9   +0.0  0.0218   0.0    0.0  0.0  0.0e+00     14.7  94.9   0.0  1.32e-02
  6 proposed    3    1.596   1.7    1.90     267.9  -47.8  0.0107   0.0    0.0 27.0  2.0e-02     11.2  96.6  41.4  1.10e-02
  6 hybrid-ai   3    4.257  33.3    0.71     711.5  +38.7  0.0290   9.3   39.0  7.7  3.2e-02     17.3  96.8   7.6  1.76e-02
  6 zoltan      3    6.737  18.1    0.45    1122.6 +118.9  0.0441  20.3   45.8  0.0  0.0e+00     19.6  95.5   0.0  1.32e-02
  6 diffusion   3   13.264  11.3    0.23    2197.1 +328.4  0.0864  56.7  116.4  0.0  0.0e+00     26.6  98.7   0.0  1.32e-02
  6 greedy      3   13.415   8.5    0.23    2248.7 +338.4  0.0897  84.0  169.0  0.0  0.0e+00     29.2  98.7   0.0  1.32e-02
 12 baseline    3    4.379  18.3    1.00     917.3   +0.0  0.0369   0.0    0.0  0.0  0.0e+00     32.0  97.1   0.0  1.16e-02
 12 proposed    3    2.927  13.0    1.50     633.1  -31.0  0.0258   0.0    0.0 27.0  2.7e-02     25.4  98.3  28.1  1.24e-02
 12 hybrid-ai   3    7.214  13.3    0.61    1789.4  +95.1  0.0739   6.3   32.2 10.3  2.0e-02     32.1  98.4   3.7  1.31e-02
 12 zoltan      3   17.487  23.3    0.25    3552.3 +287.2  0.1426  27.0  109.1  0.0  0.0e+00     35.3  98.5   0.0  1.16e-02
 12 diffusion   3    7.172  43.8    0.61    1661.3  +81.1  0.0671   8.7   23.3  0.0  0.0e+00     36.9  98.3   0.0  1.16e-02
 12 greedy      3    5.904  14.3    0.74    1218.4  +32.8  0.0500   1.7    4.6  0.0  0.0e+00     40.0  97.7   0.0  1.16e-02
 24 baseline    3    9.439   8.5    1.00    1852.6   +0.0  0.0749   0.0    0.0  0.0  0.0e+00     57.3  98.7   0.0  1.04e-02
 24 proposed    3    9.426  11.8    1.00    1966.4   +6.1  0.0802   0.0    0.0 27.0  2.0e-02     50.6  99.4  25.4  8.01e-03
 24 hybrid-ai   3   10.550  10.7    0.89    2048.8  +10.6  0.0812   5.3   22.0 11.3  2.0e-02     55.7  99.3  11.1  9.97e-03
 24 zoltan      3   25.923   5.9    0.36    5367.4 +189.7  0.2193  27.0  171.2  0.0  0.0e+00     67.4  99.2   0.0  1.04e-02
 24 diffusion   3   15.279   3.0    0.62    2979.1  +60.8  0.1196  40.7   56.9  0.0  0.0e+00     70.8  99.1   0.0  1.04e-02
 24 greedy      3   12.812  13.1    0.74    2536.1  +36.9  0.1046   5.3   16.0  0.0  0.0e+00     76.7  98.9   0.0  1.04e-02
 48 baseline    3   12.254   1.3    1.00    2383.8   +0.0  0.0968   0.0    0.0  0.0  0.0e+00    112.5  98.6   0.0  9.35e-03
 48 proposed    3   12.228   3.0    1.00    2378.5   -0.2  0.0973   0.0    0.0 27.0  2.1e-02    102.2  99.2  16.4  8.43e-03
 48 hybrid-ai   3   13.257   6.1    0.92    2559.0   +7.3  0.1037   4.3   19.2 12.3  1.3e-02    109.2  99.1   8.1  1.26e-01
 48 zoltan      3   30.051   5.5    0.41    5730.0 +140.4  0.2343  27.0  171.2  0.0  0.0e+00    121.2  99.0   0.0  9.35e-03
 48 diffusion   3   18.919   9.2    0.65    3656.1  +53.4  0.1483  43.0   72.8  0.0  0.0e+00    125.0  99.0   0.0  9.35e-03
 48 greedy      3   20.563  19.2    0.60    3977.4  +66.9  0.1636  11.0   32.2  0.0  0.0e+00    137.3  99.4   0.0  9.35e-03
 72 baseline    3   23.861  10.0    1.00    4584.6   +0.0  0.1869   0.0    0.0  0.0  0.0e+00    167.8  98.9   0.0  8.46e-03
 72 proposed    3   22.450   2.9    1.06    4349.7   -5.1  0.1783   0.0    0.0 27.0  2.2e-02    157.0  99.3  13.5  4.71e-03
 72 hybrid-ai   3   23.909   6.0    1.00    4594.0   +0.2  0.1875   3.7   19.7 13.0  1.5e-02    164.7  99.2   5.6  7.52e-03
 72 zoltan      3   43.917   1.0    0.54    8399.3  +83.2  0.3401  27.0  171.2  0.0  0.0e+00    178.4  99.1   0.0  8.46e-03
 72 diffusion   3   26.239   0.8    0.91    5052.8  +10.2  0.2045  28.7   65.8  0.0  0.0e+00    185.9  99.0   0.0  8.46e-03
 72 greedy      2   35.573  18.6    0.67    6844.7  +49.3  0.2777  26.0  108.5  0.0  0.0e+00    203.5  99.4   0.0  8.46e-03

HEAT (last column: heat conservation error)
 rk balancer    n   wall s   cv% speedup  energy J    dE%    gCO2   mig     MB  apx      err  halo MB comm% shad%      cons
  3 baseline    3    0.246   0.7    1.00      33.2   +0.0  0.0014   0.0    0.0  0.0  0.0e+00      2.3  81.1   0.0  5.08e-11
  3 proposed    3    0.237   1.6    1.04      32.2   -3.2  0.0013   0.0    0.0 10.0  9.3e-05      2.1  81.3   5.5  3.60e-05
  3 hybrid-ai   3    0.366  30.4    0.67      51.0  +53.5  0.0022   0.7    1.4  5.7  1.0e-04      2.3  88.0   4.2  4.09e-05
  3 zoltan      3    3.284  32.2    0.08     421.5 +1169.5 0.0172  11.7   23.3  0.0  0.0e+00      2.3  97.5   0.0  5.08e-11
  3 diffusion   3    0.249   0.1    0.99      31.7   -4.5  0.0013   0.0    0.0  0.0  0.0e+00      2.3  81.4   0.0  5.08e-11
  3 greedy      3    3.841  26.8    0.06     506.9 +1426.7 0.0202  19.3   39.5  0.0  0.0e+00      3.4  98.8   0.0  5.08e-11
  6 baseline    3    1.485  36.2    1.00     257.9   +0.0  0.0105   0.0    0.0  0.0  0.0e+00      4.2  95.2   0.0  1.43e-05
  6 proposed    3    0.811  31.3    1.83     145.8  -43.5  0.0060   0.0    0.0 27.0  5.3e-05      3.6  94.6  14.7  2.32e-05
  6 hybrid-ai   3    1.217  25.6    1.22     225.4  -12.6  0.0092   1.7    2.9 15.0  3.9e-05      4.1  96.0  15.0  1.78e-05
  6 zoltan      3    6.687   6.5    0.22    1135.8 +340.4  0.0459  27.0   48.1  0.0  0.0e+00      5.3  98.1   0.0  1.43e-05
  6 diffusion   3    6.657  18.1    0.22    1154.3 +347.5  0.0454  37.3   69.0  0.0  0.0e+00      7.3  99.1   0.0  1.43e-05
  6 greedy      3    7.779  10.3    0.19    1324.9 +413.7  0.0534  59.7   89.3  0.0  0.0e+00      8.5  99.3   0.0  1.43e-05
 12 baseline    3    3.091   4.0    1.00     633.8   +0.0  0.0256   0.0    0.0  0.0  0.0e+00      9.1  98.0   0.0  2.01e-05
 12 proposed    3    2.335  20.7    1.32     607.8   -4.1  0.0247   0.0    0.0 27.0  4.0e-05      8.5  97.5   7.7  2.30e-05
 12 hybrid-ai   3    1.883  24.3    1.64     502.4  -20.7  0.0204   0.7    1.4 16.0  2.4e-05      8.7  97.3   5.8  1.81e-05
 12 zoltan      3   10.109  12.1    0.31    2241.1 +253.6  0.0908  27.0   57.1  0.0  0.0e+00     10.6  98.9   0.0  2.01e-05
 12 diffusion   3    7.278  24.7    0.42    1527.6 +141.0  0.0614  44.7   48.5  0.0  0.0e+00     11.5  99.2   0.0  2.01e-05
 12 greedy      3    7.861  13.4    0.39    1629.8 +157.2  0.0670  84.7   63.7  0.0  0.0e+00     12.9  99.4   0.0  2.01e-05
 24 baseline    3    5.772   3.8    1.00    1111.7   +0.0  0.0455   0.0    0.0  0.0  0.0e+00     16.2  99.0   0.0  1.21e-05
 24 proposed    3    4.967   8.1    1.16     989.8  -11.0  0.0401   0.0    0.0 27.0  6.9e-05     12.4  99.5  53.4  2.17e-05
 24 hybrid-ai   3    6.264   7.6    0.92    1508.4  +35.7  0.0608   0.7    1.4 17.0  5.3e-05     13.8  99.5  25.4  3.28e-06
 24 zoltan      3   14.176   9.0    0.41    2734.7 +146.0  0.1120  27.0   57.1  0.0  0.0e+00     19.2  99.3   0.0  1.21e-05
 24 diffusion   3   16.841   8.6    0.34    3267.1 +193.9  0.1308 132.3   94.5  0.0  0.0e+00     22.4  99.7   0.0  1.21e-05
 24 greedy      3   18.911  17.6    0.31    3657.3 +229.0  0.1492 220.7  142.1  0.0  0.0e+00     25.8  99.7   0.0  1.21e-05
 48 baseline    3    7.282   6.0    1.00    1439.6   +0.0  0.0586   0.0    0.0  0.0  0.0e+00     28.3  99.2   0.0  1.72e-05
 48 proposed    3    6.707   2.6    1.09    1300.0   -9.7  0.0528   0.0    0.0 27.0  5.2e-05     23.9  99.5  35.8  1.41e-05
 48 hybrid-ai   3    6.856   3.4    1.06    1358.5   -5.6  0.0551   0.7    1.4 16.7  1.9e-05     25.6  99.4  18.0  7.80e-06
 48 zoltan      3   18.089   5.7    0.40    3447.0 +139.4  0.1404  27.0   57.1  0.0  0.0e+00     31.4  99.5   0.0  1.72e-05
 48 diffusion   3   16.870  17.2    0.43    3299.7 +129.2  0.1327 120.0   68.1  0.0  0.0e+00     33.6  99.7   0.0  1.72e-05
 48 greedy      3   12.357  16.2    0.59    2461.1  +71.0  0.1006  28.3   17.0  0.0  0.0e+00     36.3  99.7   0.0  1.72e-05
 72 baseline    3   15.322   7.3    1.00    2973.2   +0.0  0.1210   0.0    0.0  0.0  0.0e+00     39.0  99.5   0.0  2.44e-05
 72 proposed    3   14.361   1.4    1.07    2776.1   -6.6  0.1128   0.0    0.0 27.0  4.3e-05     34.9  99.6  26.3  2.13e-05
 72 hybrid-ai   3   14.504   4.5    1.06    2814.6   -5.3  0.1145   1.0    1.5 16.3  2.6e-05     36.5  99.6  13.9  7.91e-06
 72 zoltan      3   28.493   1.6    0.54    5394.7  +81.4  0.2190  27.0   56.4  0.0  0.0e+00     42.1  99.5   0.0  2.44e-05
 72 diffusion   3   19.246   9.1    0.80    3660.2  +23.1  0.1486  99.7   42.4  0.0  0.0e+00     45.7  99.7   0.0  2.44e-05
 72 greedy      3   22.940   9.6    0.67    4450.7  +49.7  0.1804  74.0   48.7  0.0  0.0e+00     49.4  99.8   0.0  2.44e-05
```
comm% = communication / (compute + communication); shad% = shadow-step time /
compute time; err = measured approximation error (relative, per step).
