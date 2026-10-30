# Second v6 Cluster Run — 2026-10-23 11:15–11:50 (contiguous placement + hard error limit)

Source: `cluster_results_20261023_115049.tar.gz`. `./run_cluster_suite.sh 3 30`,
same 3 × i9-12900 nodes, same network (latency median 300 µs, bandwidth
10.7 MB/s). Changes since the 10:35 run (analysis/CLUSTER_RUN_2026-10-23.md):
D-035 contiguous rank placement (`--map-by ppr:⌈N/3⌉:node`), D-036 hard
per-block error limit. All nodes on source fingerprint `3feb67cc80d16c77`.

## Health

* 231/231 runs completed (216 benchmark rows + 15 α-sweep runs), no failures,
  no outliers excluded. Network test confirmed `--map-by ppr:1:node`, one
  hostname per node.
* Phase 0 validation identical again: Ghia u/v RMS 0.00167 / 0.00420, heat
  L2 5.7 × 10⁻⁴. The Ghia check took **45.6 s (was 74 s)**.
* The whole suite took about 35 min (was about 60 min).

## 1. Placement: the baseline itself became 1.4–5× faster

Baseline wall time (s), same code path, only placement changed:

| Ranks | Navier old → new | Heat old → new |
|---:|---:|---:|
| 3 | 0.590 → 0.583 (1 rank per node either way) | 0.246 → 0.246 |
| 6 | 3.034 → 1.019 (**3.0×**) | 1.485 → 0.281 (**5.3×**) |
| 12 | 4.379 → 1.510 (2.9×) | 3.091 → 1.244 (2.5×) |
| 24 | 9.439 → 4.146 (2.3×) | 5.772 → 4.079 (1.4×) |
| 48 | 12.254 → 6.561 (1.9×) | 7.282 → 2.585 (2.8×) |
| 72 | 23.861 → 13.270 (1.8×) | 15.322 → 10.626 (1.4×) |

100-step stress run (24 ranks, hybrid-ai): communication summed over ranks
213.6 s → 83.1 s; wall 23.0 s → 21.0 s. Communication is still 84–99 % of
per-rank time (was 73–99.8 %), so the cluster is still communication-bound,
but much less so. This confirms the D-035 diagnosis with measurements.

## 2. Speed-up and energy vs the (faster) baseline

| Ranks | Navier proposed | hybrid-ai | diffusion | Heat proposed | hybrid-ai | diffusion |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | **1.26** (−20 % E) | 0.16 | 0.86 | 1.00 | 0.50 | 0.98 |
| 6 | **1.61** (−38 % E) | 0.23 | 0.14 | 1.00 | 0.69 | 0.08 |
| 12 | 0.77 (+49 % E, cv 37 %) | 0.29 | 0.31 | **2.30** (−53 % E) | 1.81 | 0.30 |
| 24 | **1.33** (−24 % E) | 0.56 | 0.52 | **1.28** (−11 % E) | 1.00 | 0.47 |
| 48 | **1.37** (−22 % E) | 0.67 | 1.32 | **1.07** (−3 % E) | 0.65 | 0.43 |
| 72 | **1.06** (−6 % E) | 0.77 | 1.00 | 0.88 (+11 % E) | 0.99 | 0.92 |

Zoltan 0.05–0.47×, greedy 0.06–0.90× everywhere.

* **Proposed is fastest in 8 of 12 configurations** (Navier 3/6/24/48/72,
  heat 12/24/48). Heat at 3 and 6 ranks: a tie, because the baseline now runs in
  0.25–0.28 s and leaves nothing to gain. It loses Navier 12 (high variance:
  cv 37 %) and heat 72.
* Proposed still never migrates (0 at every configuration and every α): even
  with cheaper neighbours, the hot→target move it would make crosses the
  100 Mbit/s link.
* **Diffusion improved most** (Navier 48 ranks: 0.65 → 1.32×). Its ring-neighbour
  moves are now mostly inside a node, over shared memory.
* **hybrid-ai fell further behind** (Navier 0.16–0.77×): it still migrates the hot
  rank's block to the globally coldest rank (3.7–9.7 times per run), which is
  usually on another node, and the baseline it is compared with got faster.

## 3. Hard error limit (D-036)

* **Enforcement works:** in every configuration, reverts = samples above the
  limit (e.g. Navier 72 ranks: 5.3 / 5.3). Navier refused 13–20 approximation
  requests per run (block banned or no eligible block); applied approximations
  fell from 27 to 7–14 per run. Heat never reached the limit (errors 10⁻⁵–10⁻³).
* **Navier at 24–72 ranks:** mean error 1.1–1.2 × 10⁻² (was 2.0–2.2 × 10⁻²), max
  0.029–0.039 (was 0.065–0.091), and proposed is still 1.06–1.37× faster.
* **Navier at 3–12 ranks:** max error 0.13–0.50 and mean up to 4.5 × 10⁻² (6 ranks).
  These are first-step samples of new approximations, which the 10:35 run never
  took (it sampled only every 4th step). **So the 10:35 run's error statistics
  were biased low.** Each of these blocks was reverted after that one step.
  Divergence at 3 ranks: 0.047 (was 0.140; baseline 0.013).
* Open question (D-038): the shadow step starts from the coarse field
  prolonged by injection, so part of the first-step error may be a measurement
  transient rather than the approximation's real error.

## 4. Online RL

The mean reward per trigger rose from −28.6 to about −0.3 to −6 (triggers 16–22),
then dropped to −29 to −37 (triggers 24–29) and recovered to −18 by the end of
the stress run. The error term of the reward (−2.5 × err/limit) now sees the
large first-step errors (err/limit up to 25), so the reward is dominated by
error spikes. Migrations in its training batches fell from 3–10 to 0–2.
Entropy 1.099 → 0.91: the policy is moving away from uniform but has not
converged in one campaign.

## 5. α sweep and noise

* α sweep: 0 migrations at every α, so α again changes nothing (wall-time
  spread is noise, e.g. 12 ranks 1.39–2.23 s).
* Variance is still high for short runs: cv up to 99 % (Navier diffusion 12),
  37 % for proposed Navier 12. With the faster baseline, 3–12-rank runs now last
  0.25–2 s; 30 steps is too short to rank balancers reliably there.

## Recommendations (not applied)

1. Longer runs: `run_cluster_suite.sh 3 100` (or a larger `--block-cells`), so
   small configurations last more than a few seconds (D-037).
2. Investigate the first-step error (D-038): compare the injection-prolonged
   shadow with a shadow kept from the fine data before coarsening.
3. Make hybrid-ai's migrate target placement-aware (prefer the coldest rank on
   the same node), like the engine's latency-priced cost.

## Raw comparison (mean of 3 trials; old = 10:35 run)

Columns: wall old/new (s), cv, speed-up vs new baseline, RAPL energy, dE vs
baseline, comm % old/new, migrations, approximations applied, refused,
reverts, samples over limit, error mean/max, divergence (Navier) or
conservation error (heat).

```
NAVIER
 rk bal       wall old wall new new/old   cv%  spdup    E new    dE% comm%o comm%n   mig  apx  ref  rev >lim  errmean   errmax      phys
  3 baseline     0.590    0.583    0.99   0.4   1.00     69.7   +0.0   72.8   73.1   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.27e-02
  3 proposed     0.388    0.464    1.20   4.3   1.26     56.1  -19.5   85.7   81.5   0.0 10.7 16.3  2.0  2.0  1.2e-02  1.3e-01  4.74e-02
  3 hybrid-ai    3.751    3.562    0.95  35.4   0.16    430.5 +517.4   96.3   96.3   6.0  5.0  0.7  1.7  1.7  5.8e-02  2.6e-01  1.25e-02
  3 zoltan       2.485    3.392    1.36  24.8   0.17    403.7 +479.0   86.4   92.1  18.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.27e-02
  3 diffusion    0.667    0.682    1.02   4.4   0.86     81.0  +16.2   76.9   77.6   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.27e-02
  3 greedy       1.620    0.647    0.40   0.3   0.90     77.6  +11.3   89.7   76.9   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.27e-02
  6 baseline     3.034    1.019    0.34   0.2   1.00    165.1   +0.0   94.9   83.7   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.32e-02
  6 proposed     1.596    0.631    0.40   0.4   1.61    102.6  -37.9   96.6   89.4   0.0  8.0 19.0  4.0  4.0  4.5e-02  5.0e-01  1.52e-02
  6 hybrid-ai    4.257    4.442    1.04  50.0   0.23    719.9 +336.0   96.8   95.9   9.3  7.7  0.0  0.7  0.7  3.2e-02  1.6e-01  1.64e-02
  6 zoltan       6.737   11.399    1.69  27.5   0.09   1838.1 +1013.1   95.5   97.3  27.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.32e-02
  6 diffusion   13.264    7.341    0.55  39.3   0.14   1199.5 +626.4   98.7   97.9  55.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.32e-02
  6 greedy      13.415   14.923    1.11   1.0   0.07   2407.5 +1358.0   98.7   98.8  86.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.32e-02
 12 baseline     4.379    1.510    0.34  15.8   1.00    341.8   +0.0   97.1   91.4   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.16e-02
 12 proposed     2.927    1.959    0.67  36.6   0.77    507.6  +48.5   98.3   96.0   0.0 14.0 13.0  1.0  1.0  2.0e-02  2.0e-01  8.59e-03
 12 hybrid-ai    7.214    5.226    0.72  29.0   0.29   1357.2 +297.0   98.4   97.6   6.7  9.7  0.3  1.7  1.7  2.4e-02  2.5e-01  4.16e-02
 12 zoltan      17.487   12.929    0.74  20.1   0.12   3005.3 +779.2   98.5   98.3  27.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.16e-02
 12 diffusion    7.172    4.893    0.68  99.4   0.31    972.8 +184.6   98.3   97.2  15.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.16e-02
 12 greedy       5.904    7.565    1.28  13.8   0.20   1584.5 +363.5   97.7   98.2  10.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.16e-02
 24 baseline     9.439    4.146    0.44  12.2   1.00    840.1   +0.0   98.7   96.0   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.04e-02
 24 proposed     9.426    3.109    0.33  33.2   1.33    642.7  -23.5   99.4   97.7   0.0  7.3 19.7  1.0  1.0  1.1e-02  3.9e-02  9.93e-03
 24 hybrid-ai   10.550    7.443    0.71  15.9   0.56   1698.6 +102.2   99.3   98.5   5.3 10.0  1.3  1.3  1.3  1.5e-02  2.3e-01  9.92e-03
 24 zoltan      25.923   16.393    0.63   5.2   0.25   3166.4 +276.9   99.2   98.4  27.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.04e-02
 24 diffusion   15.279    7.942    0.52   8.7   0.52   1594.2  +89.8   99.1   98.6  42.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.04e-02
 24 greedy      12.812   14.630    1.14  33.8   0.28   2867.6 +241.3   98.9   98.9  11.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.04e-02
 48 baseline    12.254    6.561    0.54   3.5   1.00   1321.0   +0.0   98.6   97.3   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  9.35e-03
 48 proposed    12.228    4.791    0.39  11.6   1.37   1033.9  -21.7   99.2   97.4   0.0 11.3 15.7  4.7  4.7  1.1e-02  3.3e-02  8.23e-03
 48 hybrid-ai   13.257    9.847    0.74   4.2   0.67   1900.9  +43.9   99.1   98.6   4.0 12.7  0.0  4.0  4.0  1.1e-02  2.1e-02  1.09e-02
 48 zoltan      30.051   15.312    0.51  14.8   0.43   3241.1 +145.4   99.0   98.6  27.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  9.35e-03
 48 diffusion   18.919    4.968    0.26   6.3   1.32   1006.7  -23.8   99.0   95.8  64.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  9.35e-03
 48 greedy      20.563   16.713    0.81  15.2   0.39   3244.1 +145.6   99.4   99.1  13.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  9.35e-03
 72 baseline    23.861   13.270    0.56   2.1   1.00   2561.8   +0.0   98.9   95.7   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  8.46e-03
 72 proposed    22.450   12.480    0.56   6.0   1.06   2411.5   -5.9   99.3   96.4   0.0 12.7 14.3  5.3  5.3  1.2e-02  2.9e-02  7.16e-03
 72 hybrid-ai   23.909   17.225    0.72   2.9   0.77   3324.5  +29.8   99.2   98.0   3.7 11.7  1.3  5.3  5.3  1.6e-02  1.6e-01  8.86e-03
 72 zoltan      43.917   28.223    0.64   6.2   0.47   5352.5 +108.9   99.1   98.2  27.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  8.46e-03
 72 diffusion   26.239   13.226    0.50   8.3   1.00   2566.9   +0.2   99.0   95.6  14.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  8.46e-03
 72 greedy      35.573   23.608    0.66  24.8   0.56   4558.3  +77.9   99.4   99.0  18.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  8.46e-03

HEAT
 rk bal       wall old wall new new/old   cv%  spdup    E new    dE% comm%o comm%n   mig  apx  ref  rev >lim  errmean   errmax      phys
  3 baseline     0.246    0.246    1.00   0.1   1.00     31.4   +0.0   81.1   81.3   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  5.08e-11
  3 proposed     0.237    0.247    1.04   3.3   1.00     33.0   +5.0   81.3   81.0   0.0 10.7  0.0  0.0  0.0  1.3e-04  7.2e-04  3.36e-05
  3 hybrid-ai    0.366    0.497    1.36  20.5   0.50     72.0 +129.2   88.0   90.8   1.3  7.7  0.0  0.0  0.0  8.7e-05  1.4e-04  3.96e-05
  3 zoltan       3.284    2.250    0.69  23.9   0.11    287.1 +813.8   97.5   96.0   6.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  5.08e-11
  3 diffusion    0.249    0.250    1.00   0.3   0.98     31.6   +0.6   81.4   81.2   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  5.08e-11
  3 greedy       3.841    4.121    1.07  51.6   0.06    504.8 +1506.8   98.8   98.9  20.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  5.08e-11
  6 baseline     1.485    0.281    0.19   0.3   1.00     46.9   +0.0   95.2   85.8   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.43e-05
  6 proposed     0.811    0.281    0.35   0.8   1.00     47.2   +0.7   94.6   87.7   0.0 27.0  0.0  0.0  0.0  8.4e-05  1.0e-03  3.15e-05
  6 hybrid-ai    1.217    0.408    0.33  28.7   0.69     74.3  +58.5   96.0   88.9   1.3 15.3  0.0  0.0  0.0  3.6e-05  2.2e-04  1.07e-05
  6 zoltan       6.687    5.815    0.87   7.0   0.05    952.3 +1930.3   98.1   98.0  26.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.43e-05
  6 diffusion    6.657    3.740    0.56  36.7   0.08    628.1 +1239.1   99.1   98.5  37.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.43e-05
  6 greedy       7.779    4.617    0.59  49.7   0.06    755.7 +1511.1   99.3   98.7  51.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.43e-05
 12 baseline     3.091    1.244    0.40  26.0   1.00    299.6   +0.0   98.0   95.2   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.01e-05
 12 proposed     2.335    0.541    0.23  44.1   2.30    142.4  -52.5   97.5   90.9   0.0 27.0  0.0  0.0  0.0  1.9e-04  2.9e-03  1.99e-05
 12 hybrid-ai    1.883    0.686    0.36  30.1   1.81    185.3  -38.2   97.3   92.9   0.7 16.0  0.0  0.0  0.0  8.8e-05  1.4e-03  2.45e-05
 12 zoltan      10.109    7.288    0.72  14.2   0.17   1769.7 +490.7   98.9   98.9  27.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.01e-05
 12 diffusion    7.278    4.138    0.57  51.7   0.30    921.1 +207.5   99.2   99.1  39.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.01e-05
 12 greedy       7.861    7.404    0.94  19.6   0.17   1421.3 +374.4   99.4   99.3  70.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.01e-05
 24 baseline     5.772    4.079    0.71  13.0   1.00    839.8   +0.0   99.0   97.8   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.21e-05
 24 proposed     4.967    3.180    0.64  20.2   1.28    747.8  -10.9   99.5   98.2   0.0 16.7 10.3  0.0  0.0  1.1e-04  2.9e-03  3.21e-05
 24 hybrid-ai    6.264    4.084    0.65  18.8   1.00    794.5   -5.4   99.5   98.1   0.7 16.3  0.3  0.0  0.0  7.7e-05  2.9e-03  1.37e-05
 24 zoltan      14.176   10.883    0.77  12.6   0.37   2333.4 +177.9   99.3   99.2  27.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.21e-05
 24 diffusion   16.841    8.731    0.52   7.9   0.47   1718.4 +104.6   99.7   99.4 102.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.21e-05
 24 greedy      18.911   17.991    0.95  10.3   0.23   3463.1 +312.4   99.7   99.7 227.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.21e-05
 48 baseline     7.282    2.585    0.36   9.8   1.00    509.4   +0.0   99.2   97.8   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.72e-05
 48 proposed     6.707    2.419    0.36  12.7   1.07    492.2   -3.4   99.5   98.1   0.0 19.0  8.0  0.0  0.0  6.5e-05  2.9e-03  6.63e-06
 48 hybrid-ai    6.856    3.999    0.58  19.3   0.65    834.9  +63.9   99.4   99.2   1.0 16.0  0.0  0.0  0.0  2.8e-05  1.0e-03  1.15e-05
 48 zoltan      18.089   11.153    0.62   9.0   0.23   2156.2 +323.3   99.5   99.1  27.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.72e-05
 48 diffusion   16.870    5.951    0.35  33.3   0.43   1168.7 +129.4   99.7   98.9  76.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.72e-05
 48 greedy      12.357   15.712    1.27  22.3   0.16   3107.3 +510.1   99.7   99.7  51.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  1.72e-05
 72 baseline    15.322   10.626    0.69   8.8   1.00   2093.8   +0.0   99.5   95.1   0.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.44e-05
 72 proposed    14.361   12.114    0.84   6.2   0.88   2327.4  +11.2   99.6   96.0   0.0 19.3  7.7  0.0  0.0  4.9e-05  1.0e-03  2.23e-05
 72 hybrid-ai   14.504   10.767    0.74   2.3   0.99   2082.9   -0.5   99.6   98.0   2.7 14.3  0.0  0.0  0.0  2.9e-05  1.1e-03  1.46e-05
 72 zoltan      28.493   24.302    0.85   5.9   0.44   4648.1 +122.0   99.5   99.1  27.0  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.44e-05
 72 diffusion   19.246   11.607    0.60  10.8   0.92   2217.9   +5.9   99.7   96.7 125.3  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.44e-05
 72 greedy      22.940   23.291    1.02   9.9   0.46   4516.9 +115.7   99.8   99.8  79.7  0.0  0.0  0.0  0.0  0.0e+00  0.0e+00  2.44e-05
```
