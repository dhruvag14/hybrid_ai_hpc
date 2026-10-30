# First Full Cluster Run — 2026-10-22

> **Historical: synthetic v5 model.** This run used the pre-v6 simulator
> (dummy heat kernel, Navier–Stokes scaffold, predicted load, modelled
> error, sine-wave carbon). Only its timing, network and RAPL readings were
> measured. The simulator was rebuilt with real, validated solvers on
> 2026-10-22 (DECISION_LOG D-029–D-034), so none of these numbers carry over;
> rerun the suite for v6 results.

Source: `cluster_results_20261022_154427.tar.gz` (master node).
Command: `./run_cluster_suite.sh 3 30` — 3 trials (seeds 1000–1002), 30 steps,
speed model `uniform`, 3 × i9-12900 nodes, 72 slots, MPI over the private
`cl0` cards (192.168.250.0/24) through a 100 Mbit/s D-Link switch.
Run time 14:43 → 15:44 IST. Analysis script output is reproduced below.

## Health of the run

* **231 / 231 runs succeeded**: phase 1 (108), phase 2 (108), phase 4 (15).
  No `FAIL`, no `TIMEOUT`, no hang.
* Network measured in every run: latency mean ~280 µs (range 138–537 µs),
  bandwidth 9.1–10.6 MB/s. That is the 100 Mbit/s link; the latency spread is
  run-to-run jitter on the switch.
* RAPL energy read on all 3 nodes in every run (`RAPL_NODES_SAMPLED = 3`).
* Phase 3 (hybrid-ai, 24 ranks, 100 steps): 4 online-training triggers →
  4 trainer runs (no overlap) → 4 hot-reloads; RL load feature now varies
  (0.40–0.90; it was stuck at 0.90 before the fix).
* `avg_cpu_util` is missing (stored as text because of the `%` sign); fixed
  in the parsers for the next run.

## Speed-up vs baseline (same rank count; >1 = faster)

| Ranks | Heat: proposed | hybrid-ai | greedy | diffusion | zoltan | Navier: proposed | hybrid-ai | greedy | diffusion | zoltan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | **1.26** | **1.33** | 1.07 | 1.02 | 0.81 | 1.00 | 1.00 | **1.15** | 1.07 | 0.98 |
| 6 | **1.29** | 1.12 | 1.14 | 1.17 | 0.74 | 0.98 | 0.96 | **1.22** | **1.22** | 1.03 |
| 12 | **1.21** | 1.10 | 0.98 | 0.96 | 0.38 | 1.01 | 1.00 | **1.22** | 1.09 | 0.81 |
| 24 | 1.03 | 1.00 | 0.85 | 0.98 | 0.38 | 1.01 | 0.97 | **1.18** | 1.09 | 0.80 |
| 48 | **1.21** | 1.09 | 0.91 | 0.99 | 0.41 | 1.14* | 1.01 | **1.19** | 1.13 | 0.87 |
| 72 | 0.99 | 1.00 | 0.86 | 0.99 | 0.34 | 1.09* | 1.10 | 1.08 | 1.09 | 0.66 |

\* high variance (±2.7–3.3 s on ~20 s); not a reliable gain.

## Measured energy (RAPL, all 3 packages) vs baseline

| Ranks | Heat: proposed | hybrid-ai | greedy | zoltan | Navier: greedy | diffusion | zoltan |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | **−19 %** | **−20 %** | −10 % | +21 % | −11 % | −6 % | +5 % |
| 6 | **−22 %** | −9 % | −13 % | +30 % | **−16 %** | −18 % | +1 % |
| 12 | **−21 %** | −2 % | −5 % | +150 % | **−18 %** | −7 % | +29 % |
| 24 | −1 % | +11 % | +17 % | +176 % | −15 % | −6 % | +26 % |
| 48 | **−17 %** | −8 % | +11 % | +141 % | −15 % | −12 % | +15 % |
| 72 | +1 % | 0 % | +17 % | +196 % | −8 % | −8 % | +52 % |

Package power is ~195 W for the 3 nodes at ≥ 24 ranks, so energy tracks
wall time closely.

## What the results say

1. **Heat: SL-HLB "proposed" is the best balancer** at 3, 6, 12 and 48 ranks:
   1.21–1.29× faster and 17–22 % less real energy, without moving any data.
   It wins by approximating (skipping the correction kernel) on the hot rank.
2. **Navier: migration-based balancers win; proposed does nothing.** Greedy
   gives 1.15–1.22× and 11–18 % less energy up to 48 ranks. Proposed ≈ baseline
   because approximation saves no work in the Navier solver (DECISION_LOG D-024),
   confirmed on hardware.
3. **Zoltan is the worst everywhere on this network** (down to 0.34×, up to
   +196 % energy). It moves only ~2–5 MB per run, which is < 0.5 s at 10 MB/s.
   The loss is the per-step collective `Zoltan_LB_Partition` over a 300 µs
   link, which grows with rank count. Global repartitioning is expensive on
   slow Ethernet.
4. **Greedy degrades at 24 ranks and above on heat** (0.85–0.91×): it moves 12–15 MB
   per run, which costs 1.2–1.5 s at 10 MB/s. This is the "migration is
   expensive on a slow network" effect the paper argues.
5. **hybrid-ai is effectively "always PINN"**: about 29 of 30 decisions are PINN,
   ≤ 1 migration, 0 math-approx. On heat the heuristic PINN gate accepts 64–81 %,
   so it helps at small rank counts; on Navier it accepts 0 %, so every PINN
   attempt falls back to full physics and hybrid-ai ≈ baseline. The online
   trainer keeps reinforcing PINN because the reward ignores rejections (D-023).
6. **The α sweep measures nothing**: identical approximation counts, energy
   and divergence for α ∈ {1.0 … 2.0} at 3, 12 and 24 ranks. α never changes a
   decision (D-020 makes migration impossible either way) and approximation
   does no work in Navier (D-024). Wall-time differences are noise.
7. **Modelled energy/carbon contradicts the measured energy.** On heat at
   3 ranks, greedy uses *less* real energy than baseline (685 J vs 762 J) but its
   modelled carbon is ~290× higher (244 µg vs 0.85 µg), because the modelled
   migration cost (8e-7 J/byte) dominates. Report RAPL energy, not
   `TOTAL_ENERGY` / `CARBON_GRAMS` (DECISION_LOG D-026).
8. **Cross-rank-count numbers are not a scaling curve.** 12 ranks is 2–3×
   faster than 6 ranks only because sub-steps drop from 3 to 1 (D-021). Compare
   balancers within one rank count only.

## Raw summary (mean of 3 trials)

```
NAVIER-STOKES
ranks balancer   wall s   ±sd  speedup  mig  migWU  MB moved  approx  RAPL J  RAPL W  divergence
    3 baseline   33.573 0.024    1.00   0.0   0.0     0.00      0.0  3709.4   110.5   0.04187
    3 proposed   33.666 0.034    1.00   0.0   0.0     0.00    186.0  3728.8   110.8   0.04187
    3 hybrid-ai  33.505 0.132    1.00   0.7   0.0     0.20      0.0  3681.4   109.9   0.04124
    3 zoltan     34.152 0.023    0.98  11.0   3.0     2.14      0.0  3890.1   113.9   0.03736
    3 diffusion  31.285 0.031    1.07   8.0   3.0     2.08      0.0  3495.3   111.7   0.03872
    3 greedy     29.258 0.103    1.15  12.0   3.0     3.26      0.0  3310.2   113.1   0.03499
    6 baseline   33.096 0.006    1.00   0.0   0.0     0.00      0.0  4716.8   142.5   0.04146
    6 proposed   33.657 0.124    0.98   0.0   0.0     0.00    132.0  4886.6   145.2   0.04146
    6 hybrid-ai  34.533 1.065    0.96   0.3   0.0     0.10      7.0  5047.1   146.1   0.04138
    6 zoltan     32.239 0.025    1.03  22.0   3.0     3.50      0.0  4787.1   148.5   0.03620
    6 diffusion  27.195 0.119    1.22  11.0   7.0     1.70      0.0  3856.3   141.8   0.03629
    6 greedy     27.230 0.007    1.22  14.0   4.0     3.02      0.0  3966.2   145.7   0.03433
   12 baseline   11.587 0.033    1.00   0.0   0.0     0.00      0.0  2269.6   195.9   0.04878
   12 proposed   11.424 0.116    1.01   0.0   0.0     0.00     44.0  2411.5   211.1   0.04878
   12 hybrid-ai  11.621 0.463    1.00   0.3   0.0     0.10      0.0  2520.4   216.8   0.04876
   12 zoltan     14.331 0.044    0.81  22.0   3.0     5.11      0.0  2935.6   204.8   0.04462
   12 diffusion  10.652 0.025    1.09  20.0   8.0     3.02      0.0  2114.1   198.5   0.04184
   12 greedy      9.463 0.032    1.22  31.0  12.0     6.60      0.0  1866.1   197.2   0.04193
   24 baseline   13.802 0.021    1.00   0.0   0.0     0.00      0.0  2695.3   195.3   0.04902
   24 proposed   13.653 0.235    1.01   0.0   0.0     0.00     39.0  2747.3   201.3   0.04902
   24 hybrid-ai  14.164 0.483    0.97   0.3   0.0     0.10      0.0  2815.4   198.6   0.04901
   24 zoltan     17.308 0.032    0.80  19.0   3.0     4.22      0.0  3383.8   195.5   0.04725
   24 diffusion  12.645 0.157    1.09  26.0  10.0     2.64      0.0  2523.6   199.6   0.04236
   24 greedy     11.684 0.653    1.18  54.0  14.0    12.00      0.0  2291.2   196.1   0.03784
   48 baseline   22.802 0.223    1.00   0.0   0.0     0.00      0.0  4462.3   195.7   0.04914
   48 proposed   19.956 2.747    1.14   0.0   0.0     0.00     39.0  3905.2   195.7   0.04914
   48 hybrid-ai  22.639 1.320    1.01   0.3   0.0     0.10      0.0  4459.0   196.9   0.04914
   48 zoltan     26.125 1.317    0.87  20.0   3.0     4.52      0.0  5114.1   195.8   0.04811
   48 diffusion  20.186 0.126    1.13  22.0  13.0     3.23      0.0  3937.1   195.0   0.04567
   48 greedy     19.082 0.433    1.19  61.0  14.0    14.56      0.0  3777.5   198.0   0.04355
   72 baseline   23.305 1.043    1.00   0.0   0.0     0.00      0.0  4584.0   196.6   0.04918
   72 proposed   21.443 3.284    1.09   0.0   0.0     0.00     47.0  4181.7   195.0   0.04918
   72 hybrid-ai  21.137 1.155    1.10   0.3   0.0     0.10      0.0  4180.3   197.6   0.04918
   72 zoltan     35.525 2.624    0.66  21.0   3.0     4.81      0.0  6956.8   195.8   0.04840
   72 diffusion  21.464 1.429    1.09  16.0  13.0     1.68      0.0  4218.1   196.4   0.04687
   72 greedy     21.525 0.381    1.08  61.0  14.0    14.12      0.0  4197.3   195.0   0.04536

HEAT
ranks balancer   wall s   ±sd  speedup  mig  migWU  MB moved  approx  RAPL J  RAPL W
    3 baseline    5.251 0.009    1.00   0.0   0.0     0.00      0.0   761.5   145.0
    3 proposed    4.182 0.012    1.26   0.0   0.0     0.00    186.0   616.9   147.5
    3 hybrid-ai   3.949 0.087    1.33   0.7   0.0     0.20    179.0   612.6   155.1
    3 zoltan      6.483 0.011    0.81  11.0   3.0     2.14      0.0   918.7   141.7
    3 diffusion   5.137 0.019    1.02   8.0   3.0     2.08      0.0   727.2   141.6
    3 greedy      4.912 0.008    1.07  12.0   3.0     3.26      0.0   685.2   139.5
    6 baseline    5.378 0.004    1.00   0.0   0.0     0.00      0.0  1036.2   192.7
    6 proposed    4.162 0.009    1.29   0.0   0.0     0.00    132.0   807.2   193.9
    6 hybrid-ai   4.823 0.033    1.12   0.3   0.0     0.10    110.0   944.2   195.8
    6 zoltan      7.220 0.002    0.74  22.0   3.0     3.50      0.0  1344.1   186.2
    6 diffusion   4.580 0.006    1.17  11.0   7.0     1.70      0.0   883.8   193.0
    6 greedy      4.709 0.033    1.14  14.0   4.0     3.02      0.0   898.0   190.7
   12 baseline    2.004 0.057    1.00   0.0   0.0     0.00      0.0   519.9   259.6
   12 proposed    1.652 0.005    1.21   0.0   0.0     0.00     44.0   408.7   247.4
   12 hybrid-ai   1.827 0.013    1.10   0.3   0.0     0.10     36.7   510.5   279.4
   12 zoltan      5.336 0.066    0.38  22.0   3.0     5.11      0.0  1302.3   244.2
   12 diffusion   2.077 0.028    0.96  20.0   8.0     3.02      0.0   511.8   246.5
   12 greedy      2.054 0.008    0.98  31.0  12.0     6.60      0.0   493.6   240.3
   24 baseline    2.669 0.016    1.00   0.0   0.0     0.00      0.0   521.7   195.5
   24 proposed    2.582 0.696    1.03   0.0   0.0     0.00     39.0   514.0   199.9
   24 hybrid-ai   2.670 0.087    1.00   0.3   0.0     0.10     36.7   577.7   216.9
   24 zoltan      7.054 0.035    0.38  19.0   3.0     4.22      0.0  1438.5   203.9
   24 diffusion   2.710 0.129    0.98  26.0  10.0     2.64      0.0   531.9   196.3
   24 greedy      3.127 0.192    0.85  54.0  14.0    12.00      0.0   610.0   195.1
   48 baseline    5.347 0.960    1.00   0.0   0.0     0.00      0.0  1042.5   195.0
   48 proposed    4.417 0.231    1.21   0.0   0.0     0.00     39.0   862.5   195.3
   48 hybrid-ai   4.915 0.576    1.09   0.3   0.0     0.10     36.7   957.6   194.8
   48 zoltan     12.897 2.662    0.41  20.0   3.0     4.52      0.0  2515.4   195.0
   48 diffusion   5.402 0.067    0.99  22.0  13.0     3.23      0.0  1080.2   200.0
   48 greedy      5.866 0.142    0.91  61.0  14.0    14.56      0.0  1159.2   197.6
   72 baseline    6.955 0.117    1.00   0.0   0.0     0.00      0.0  1355.6   194.9
   72 proposed    7.012 0.311    0.99   0.0   0.0     0.00     47.0  1366.6   194.9
   72 hybrid-ai   6.990 0.114    1.00   0.3   0.0     0.10     36.7  1361.4   194.8
   72 zoltan     20.554 0.217    0.34  21.0   3.0     4.81      0.0  4007.0   194.9
   72 diffusion   6.996 0.316    0.99  16.0  13.0     1.68      0.0  1401.1   200.5
   72 greedy      8.060 0.067    0.86  61.0  14.0    14.12      0.0  1579.6   196.0
```
