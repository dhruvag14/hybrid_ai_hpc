# DECISION_LOG — SL-HLB Bare-Metal Migration

Format: **ID · date · status** — decision, reason, consequences.
Status: ✅ applied · 🟡 applied, changes results vs. earlier runs · ❓ open (needs the author's call).

Results produced before 2026-10-22 (WSL2 and the 2026-10-12/13 bare-metal runs)
are **not directly comparable** with runs after this date for the items marked 🟡.

**v6 (2026-10-22, D-029–D-034) replaced the simulator core.** Every result
before v6, including the 2026-10-22 cluster run, comes from the synthetic v5
model and is not comparable. v5 is archived as
`mca_project_legacy_backup_2026-10-22/slhlb_v5_simulated_package_2026-10-22.tar.gz`.
Entries further below that describe v5 mechanisms (speed models, the
dummy correction kernel, the pressure-iteration approximation, modelled
energy, `--cost-model/--hotspots/--substeps adaptive/--speed-model` flags,
PINN/GNN) are kept as history; those mechanisms no longer exist.

---

## v6 — everything measured (author's request: "implement everything missing from calling it actually real")

### D-029 · 2026-10-22 · 🟡 Real domain-decomposed PDE solvers
One global domain (unit square) split into an M×M block grid (≈ 3 blocks per
rank), Hilbert-curve partition, one ghost layer per block, halo exchange
every solver stage (non-blocking MPI between ranks, resampled between
resolutions). Workloads: heat equation (FTCS, zero-flux walls) and the
lid-driven cavity at Re = 100. **Author's choice: artificial compressibility**
(Chorin) for Navier–Stokes, because it needs only neighbour exchanges (a
projection method needs a global pressure solve, i.e. hundreds of global
collectives per step over the 100 Mbit/s network). Validation modes
`--validate ghia|heat` (docs/VALIDATION.md): Ghia et al. (1982) centre lines
within 0.0017 / 0.0042 RMS (u / v); heat within 5.7 × 10⁻⁴ relative of the exact
solution; identical results on 1, 2, 4 and 8 ranks. Known limitation:
steady-state mean |∇·u| ≈ 0.012 from the pressure smoothing needed on a
collocated grid. Replaced: the "workload1" scaffold (`v` and `p` reset every
step, an independent cavity per block, no coupling) and the heat workload's
dummy `heavy_correction()` kernel.
Real geometry follows: Zoltan RCB partitions real block centres with measured
weights, and the Hilbert keys are the blocks' real positions.

### D-030 · 2026-10-22 · 🟡 Approximation = one AMR level coarser, error measured
**Author's choice.** An approximated block is computed at half resolution
(¼ of the cells) and prolonged back when its rank is no longer hot. Every 4
steps each approximated block also runs a full-resolution shadow step from
the same state; the relative L2 difference is the measured error
(`METRIC_APPROX_ERROR_MEAN/MAX/SAMPLES`). It replaces the formula
`l2_error_est = 0.015 × approx_energy_share` in the α guard (`--error-limit`,
default 0.02) and in the RL state. Shadow time is reported separately
(`METRIC_SHADOW_TIME`). WSL: heat error ~1 × 10⁻⁴, Navier ~1.1–1.6 × 10⁻².
AMR now refines and coarsens on measured gradient jumps.

### D-031 · 2026-10-22 · 🟡 Measured load
A block's load is its measured compute time per step (moving average); a
rank's load is the sum. Replaced: predicted size² load and the speed models
(`--speed-model`). The decision engine now works in measured seconds.

### D-032 · 2026-10-22 · 🟡 Energy and carbon fully measured
Node leaders read every RAPL domain (package, DRAM, psys where present) every
step with wrap-around handling; `METRIC_REAL_RAPL_ENERGY_JOULES` (packages),
`METRIC_RAPL_DRAM_JOULES`, `METRIC_RAPL_PSYS_JOULES`. Carbon = Σ (measured energy
of each step × grid intensity of that step), using psys when every node has it,
else package + DRAM (`METRIC_CARBON_BASIS`). **Author approved the data source:**
National Grid ESO Carbon Intensity API, measured ("actual") half-hourly GB
intensity 2025-01-06 … 2025-01-20, CC BY 4.0, 673 points, 42–274 gCO₂/kWh,
saved as `data/carbon_trace_uk.csv`. No open hourly Indian dataset was found
(Electricity Maps needs a login, WattTime is paid, Ember India is monthly).
One simulation step = one trace half-hour; the start offset comes from the
seed (same window for every balancer within a trial). The governor's
thresholds are the trace's quartiles. The run aborts if the trace is missing.
Modelled energy and FLOP counts were removed from the outputs. Not measured:
NIC, switch, disks, PSU losses.

### D-033 · 2026-10-22 · 🟡 PINN and GNN removed; RL learns from measured outcomes
**Author's choice: drop PINN** (a real surrogate of a cheap explicit stencil
would be slower than the solver). The "GNN" picker was a heuristic and is
gone; blocks are picked by measured cost (or Hilbert position for proposed).
hybrid-ai actions: migrate / approximate / no action. State: imbalance, block
transfer time on the measured network, measured error / limit, resolution.
Reward (online_trainer.py) = 10 × relative step-time reduction − 2.5 × error/limit,
from logged measured outcomes. The pre-trained policy (from the synthetic
`offline_trainer.py` environment) is replaced by a neutral uniform policy
(`ai_models/init_policy.py`), re-initialised at the start of every suite run.
WSL check: from neutral, 23 / 17 / 11 migrate / approximate / none in 60 steps;
training on that log moved P(approximate) 0.333 → 0.343.

### D-034 · 2026-10-22 · ✅ No fabricated numbers in reports
`plot_hybrid_ai_deep_dive.py` inserted a constant 14.8 % PINN share when the
metric was missing and wrote fixed "observed" values (e.g. residual 0.120642)
into every report; `analyze_workload1.py` wrote canned conclusions ("shows
competitive wall-time performance"). All three removed. Reports now contain
only computed values and say "not available" when data is missing.
Retired files (moved to `mca_project_legacy_backup_2026-10-22/v5_simulated_components/`):
`workload1_solver.*`, `workload1_convergence.c`, `workload1_poisson_test.c`,
`convergence_study.py`, `validate_accuracy.py`, `generate_dashboard.py`, the
PINN/GNN models and trainers, `offline_trainer.py`, `export_onnx.py`, and
the v5-era generated reports.

### D-035 · 2026-10-23 · 🟡 Contiguous rank placement
**Applied (author's go-ahead, 2026-10-23):** every launch now uses
`--map-by ppr:⌈ranks/nodes⌉:node` instead of `--map-by node`:
`map_by()` in `scripts/mpi_launch.py` and `map_args N` in `cluster_env.sh`
(used by `run_cluster_suite.sh` Phase 0/stress and `test_cluster_network.sh`).
Consecutive ranks share a node, rank 0 stays on the master; with N not a
multiple of 3 the last node gets fewer (16 → 6/6/4). All wall times change
vs the 2026-10-23 run.
**Finding (first v6 cluster run, analysis/CLUSTER_RUN_2026-10-23.md):**
communication is 97–99.8 % of per-rank time from 12 ranks up. `--map-by node`
puts rank r on node r mod 3, while the Hilbert partition gives consecutive
ranks neighbouring chunks, so 85–92 % of rank-to-rank block faces cross the
100 Mbit/s link at 12–72 ranks. With contiguous placement
(`--map-by ppr:⌈ranks/3⌉:node`) the share would be 32 / 37 / 14 / 14 % at
12 / 24 / 48 / 72 ranks (computed from the real partition). Change would go in
`scripts/mpi_launch.py` and `cluster_env.sh`. Changes all wall times
(🟡 once applied).

### D-036 · 2026-10-23 · 🟡 Hard error limit for approximation
**Applied:** `--error-limit` is now a per-block hard constraint (proposed and
hybrid-ai share the execution path). (1) A newly approximated block gets a
shadow step on its first step (not only every 4th step), so its error is known
after one step. (2) Any approximate block whose measured error exceeds the
limit returns to full resolution at once and may not be approximated for 16
steps (`APPROX_BAN_STEPS`; the ban travels with a migrated block). (3) An
approximation the engine asks for with no eligible block is refused, not
counted. New metrics: `METRIC_APPROX_REFUSED`, `METRIC_APPROX_REVERTS`,
`METRIC_APPROX_ERROR_OVER_LIMIT` (samples above the limit). The violating
sample itself stays in the mean/max error, so the max can still exceed the
limit (by one step per revert); `METRIC_APPROXIMATIONS` now counts only
approximations actually applied. WSL check (12 ranks, Navier, limit 0.001 /
0.005): every over-limit sample was followed by a revert (3/3, 9/9, 1/1, 6/6),
all runs exit 0.
**Finding:** proposed approximates whenever migration does not pay back; the
α guard only lowers α. Measured Navier approximation error 1.4–2.7 × 10⁻² per
step, above `--error-limit 0.02` at 12 ranks (2.7 × 10⁻²); at 3 ranks the
final divergence is 0.140 vs 0.013 for baseline. Option: refuse (or undo) an
approximation when the latest shadow-measured error of that block exceeds the
limit, and report the number of refusals.

### D-037 · 2026-10-23 · ❓ Migration on a 100 Mbit/s network
**Finding:** with measured costs, proposed never migrated (a 1–6 MB block at
10.7 MB/s never pays back within the 10-step horizon), so the α sweep is flat.
Zoltan/diffusion/greedy migrate dozens to hundreds of times and run
0.06–0.91× baseline; with communication dominant, measured compute imbalance
is small and noisy, and greedy/diffusion chase that noise. Options: hysteresis
(act only on imbalance that persists for several cycles) for the comparison
balancers, and longer runs or more compute per step (larger `--block-cells`,
more steps) so 3–6-rank runs are not 0.25–3 s with cv up to 98 %.

### D-038 · 2026-10-23 · 🟡 Approximation error measured correctly
**Investigation (WSL, `SLHLB_SHADOW_DEBUG=1` builds three shadow variants per
sample and prints all three errors; limit set to 10 so nothing is reverted):**
1. Prolonging the coarse block by injection (piecewise constant) **overstates
   the error**: the fine stencil sees 2 × 2 steps the coarse stencil does not.
   Navier, first steps: injection median 6.6–9.0 × 10⁻³, the block's real fine
   data 1.6–2.9 × 10⁻⁴ (about 30× lower); periodic samples: injection 7.2 × 10⁻³ vs
   conservative linear 1.6 × 10⁻³.
2. The spikes (0.3–34) came from **blocks with no signal**: a block at rest has
   a field norm of about 10⁻²⁰, so the relative error is rounding noise divided by
   rounding noise.
3. A block restored from approximation (or refined by AMR) was filled by
   injection, so it carried 2 × 2 steps in the real solution.
**Applied:** (a) first sample of a new approximation starts from the block's
fine data saved when it was coarsened (`fine0`, exact reference); (b) periodic
samples start from a conservative linear prolongation (minmod slopes,
children average exactly to the parent); (c) the reference norm has a floor
of 1 % of the characteristic scale per cell (`ERR_FLOOR_FRAC`; Navier: lid
speed 1; heat: global RMS of T at t = 0); (d) `block_resize` prolongs with the
same conservative linear scheme (AMR refine, end of approximation).
**After the fix (WSL):** Navier max error 4.7 × 10⁻³–2.2 × 10⁻² (was up to 0.94);
first-step median 1.6–2.9 × 10⁻⁴. Validation unchanged (Ghia 0.00167 / 0.00420,
heat 5.7 × 10⁻⁴), heat conservation unchanged (1.4 × 10⁻⁵), physics identical
for all migration-only balancers. Periodic samples still use a reconstructed
start, so they remain an estimate (upper side) of the true error.
Error numbers are not comparable with earlier runs.

**Original finding (second cluster run, analysis/CLUSTER_RUN_2026-10-23b.md):** with
D-036 every new approximation is sampled on its first step. Navier maxima at
3–12 ranks are 0.13–0.50 (the 10:35 run, sampling only every 4th step,
reported 0.05–0.11), so **the 10:35 run's error statistics were biased low**.
The shadow starts from the coarse field prolonged by injection, so part of
this may be a measurement transient rather than real approximation error.
Options: keep the fine data from before coarsening as the shadow's start,
and/or report first-step and steady samples separately. Also affects the RL
reward (−2.5 × err/limit, err/limit up to 25).

### D-035/D-036 measured effect (2026-10-23 11:15 run)
Baseline 1.4–5.3× faster at 6–72 ranks; Ghia validation 74 s → 45.6 s; stress
run communication 213.6 s → 83.1 s; reverts = over-limit samples in every
configuration; Navier mean error at 24–72 ranks 2.0–2.2 × 10⁻² → 1.1–1.2 × 10⁻².

### D-039 · 2026-10-23 · 🟡 hybrid-ai migrates within the node first
The RL "migrate" action sent the hot rank's block to the least-loaded rank
anywhere, usually on another node. It now picks the least-loaded rank on the
hot rank's node when that rank is below the average load (shared-memory
move), otherwise the least-loaded rank anywhere. New metric
`METRIC_ACTION_MIGRATIONS_LOCAL`. The policy's state is unchanged.

### D-040 · 2026-10-23 · 🟡 Intra-node bandwidth in the migration cost
**Applied (author's go-ahead):** the topology probe now also measures
intra-node bandwidth (8 B and 128 KiB ping-pong between the first pair of
ranks that share a node; same pair on every rank, result broadcast). Same-node
moves in `proposed_decision()` are priced with it; cross-node moves keep the
network value. Without a same-node pair (e.g. 3 ranks, 1 per node) the network
value is kept, since no move can stay inside a node. New metric
`METRIC_NET_INTRA_BANDWIDTH_MBPS`. WSL (single machine): 3.3–7.8 GB/s,
validation unchanged, all runs exit 0. Expect proposed to migrate within a
node on the cluster from now on; not yet verified there.

**Original finding:** `proposed_decision()` prices every move as latency × `lat_matrix` + bytes /
network bandwidth (10.7 MB/s), even between two ranks on the same node, where
the copy goes through shared memory. This is probably why proposed made 0
migrations in both cluster runs. Option: measure intra-node bandwidth in the
topology probe (as latency already is) and use it for same-node moves.

### D-041 · 2026-10-23 · 🟡 Perturbation event applied to the saved fine copy
**Finding (third cluster run, analysis/CLUSTER_RUN_2026-10-23c.md):** single
error samples of 0.4–2.9 remained after D-038, one per affected run. Cause: the
perturbation event (every 8 steps) was injected into a block that had just
been coarsened, but not into its saved fine copy (`fine0`), so the first-step
comparison counted the event as approximation error (reproduced in WSL:
3.73 from `fine0` vs 1.0 × 10⁻⁴ from the linear start on the same sample).
**Applied:** the event is also injected into `fine0` (the event is
resolution-independent). WSL, 100 steps, 3/6/12 ranks × heat/navier ×
proposed/hybrid-ai: 0 samples above 0.05, max 4 × 10⁻³, all runs exit 0.

### D-042 · 2026-10-23 · ✅ Weak vs strong scaling
**Applied:** suite phase 5 runs strong scaling: fixed 9 × 9-block domain
(`--blocks-per-side 9`) at every rank count of the ladder, baseline /
proposed / hybrid-ai, both workloads (`scripts/run_paper_experiments.py
--mode strong` → `strong_scaling.json`); `scripts/analyze_paper.py` reports
time, speed-up S = T(r₀)/T(r) and efficiency S·r₀/r with
`results/figures/fig_strong_scaling.png`. The ladder (phases 1–2) stays weak
scaling.

**Original finding:** The suite only runs weak scaling (M = ⌈√(3 × ranks)⌉, domain grows with
ranks). Baseline throughput falls from 9.1 × 10⁷ to 3.3 × 10⁷ cells/s (Navier, 3 →
72 ranks): halo traffic grows 27 → 615 MB, per-core speed falls 4× once ranks
use E-cores and Hyper-Threading, and halo waiting is counted as
communication. A fixed-domain strong-scaling phase (e.g. `--blocks-per-side 9`,
3 → 72 ranks) is needed for the paper; `MAX_LOCAL_BLOCKS` (48) limits M at 3
ranks.

### D-043 · 2026-10-23 · 🟡 Hysteresis for migration balancers → default 1, best-config baselines
**Resolved (author's choice):** `--hysteresis` defaults to 1 (off) again. The
ladder runs greedy, diffusion and Zoltan both ways (labels `greedy-h3`,
`diffusion-h3`, `zoltan-h3` → `--hysteresis 3`, `split_label()` in
`mpi_launch.py`), and `analyze_paper.py` reports each in its best
configuration per rank count, naming the variant. Proposed runs with 1;
the ablation keeps a `hyst3` variant.

**Measured (cluster, 14:21 run, analysis/CLUSTER_RUN_2026-10-23d.md):** fewer
moves for Zoltan (96 → 32 per run) and proposed (50–80 → 29–32), but **more** for
greedy (e.g. Navier 12 ranks 14 → 145) and diffusion (12 → 170), both slower.
The common imbalance test is almost always true (threshold 10 % / log₂(ranks
+ 1); the imbalance is persistent), so the gate only delays and the planners
then fire a batch of up to 10 moves that overshoots. Reproduced in WSL
(greedy 77 → 160); a fixed 10 % threshold did not help; a cooldown-after-move
variant helped greedy but not diffusion. Proposed's ablation: `nohyst` 1.20×
vs 1.02× (Navier 12 ranks). Options: default back to 1 and report each
baseline in its best configuration, or cap moves per action at 1 when gated.

**Why:** with cheap moves, greedy, diffusion, Zoltan and (after D-040)
proposed reacted to short, noisy imbalances (e.g. greedy heat 24 ranks: 671
moves per run; proposed 24 ranks: 80 moves, 0.70–0.77×). Comparing SL-HLB with
balancers that chase noise would not be a fair baseline.
**Applied:** `--hysteresis H` (default 3). All migration decisions (greedy,
diffusion, Zoltan, proposed's migrations) need the common imbalance test
(max load > average × (1 + threshold), the threshold proposed already used)
to hold for H consecutive cycles; the streak restarts after a move. Every rank
computes the same streak from the gathered loads, so the collective Zoltan
path stays consistent. Approximation and hybrid-ai's learned actions are not
gated. Metrics `METRIC_HYSTERESIS`, `METRIC_DEFERRED_ACTIONS`. `--hysteresis 1`
restores the old behaviour (ablation variant `nohyst`). Changes all balancer
results vs earlier runs.

### D-044 · 2026-10-23 · ✅ End-to-end accuracy against a full-resolution run
**Why:** the shadow error is a one-step local measure; a paper needs the
error of the final solution.
**Applied:** `--ref-out F` writes the final fields (heat T; Navier u, v) on a
common grid of base_n/2 cells per block side (restricted average from finer
blocks, conservative linear prolongation from coarser), gathered on rank 0;
`--ref-in F` compares with such a file and prints `METRIC_FINAL_L2_ERR`
(relative L2 over all cells), `METRIC_FINAL_LINF_ERR` (max error / max |ref|)
and `METRIC_FINAL_REF` (ok / missing / mismatch). The drivers run baseline
first for each (workload, ranks, trial) with `--ref-out`, the others with
`--ref-in` (`scripts/mpi_launch.py`: `ref_args`, `baseline_first`,
`clear_refs`); reference files live in `results/ref/` only while needed and
are not archived. Seeds are per trial (1000 + trial), so the scenario is
identical across balancers.
**Check (WSL):** zoltan, greedy and diffusion give **exactly 0** error (the
solution does not depend on the decomposition, and migration does not change
it); proposed 2.5 × 10⁻⁵ (Navier) / 6.4 × 10⁻⁵ (heat), hybrid-ai
1.7 × 10⁻³ / 1.5 × 10⁻⁴ at 6 ranks, 40 steps.

### D-045 · 2026-10-23 · ✅ Ablation variants of the proposed engine
`--ablation migonly | apxonly | noguard | nocarbon` switches one component off:
migrate only (no approximation), approximate only (no migration), no hard
error limit (D-036 off; error still measured), no carbon governor (no α caps,
no carbon-scaled migration cost). Suite phase 6 (`run_paper_experiments.py
--mode ablation` → `ablation.json`) runs, at 4 and 16 ranks per node: baseline,
proposed, the four ablations, `nohyst` (`--hysteresis 1`) and error limits
0.005 / 0.05 (accuracy/speed trade-off). `analyze_paper.py` writes the
tables and `results/figures/fig_accuracy_tradeoff.png`.

### D-046 · 2026-10-23 · 🟡 Accumulated-error budget
**Applied:** `--error-budget B` (default 0.01). Every step a block is coarse
it adds its latest measured per-step error to `err_acc` (carried with the
block when it migrates); once `err_acc > B` the block returns to full
resolution for the rest of the run. `noguard` disables both the per-step
limit and the budget; `--error-budget 0` disables the budget. Metrics
`METRIC_ERROR_BUDGET`, `METRIC_BUDGET_RESTORES`, `METRIC_ERR_ACC_MAX`,
`METRIC_ERR_ACC_SUM`. Ablation variants `budget-0.002`, `budget-0.05`,
`budget-off` (with the default 0.01 in `proposed`) give the accuracy/speed
curve. **WSL check** (Navier, 6 ranks, approximation forced with `apxonly`,
100 steps): budget off → final L2 1.1 × 10⁻¹ (886 coarse block-steps, 1.97 s);
0.05 → 4.9 × 10⁻⁴ (262, 3.45 s); 0.01 → 1.6 × 10⁻⁴ (16, 3.65 s); 0.002 →
1.8 × 10⁻⁴ (4, 3.75 s). Heat per-step errors (~10⁻⁵) never reach the budget.

**Original finding:** **Measured:** Navier proposed has per-step error 2–8 × 10⁻⁴ but final L2 vs the
full-resolution run 4.6–5.6 × 10⁻² (3 ranks) and 1.0–1.1 × 10⁻¹ (6 ranks), same in
all trials; the final error follows the coarse block-steps (~1,130 at 6 ranks
vs 40–154 at 12 ranks → 4–6 × 10⁻⁴). The per-step limit never triggers, and
limits 0.005 / 0.02 / 0.05 give the same results. Ablation: the speed gains
come from approximation (heat approximation-only 1.53× / 1.85× at 12 / 48
ranks; migration-only 0.79–1.07×). Option: an accumulated-error budget (coarse
block-steps or summed measured error per block; restore when spent), swept
for the accuracy/speed curve.

### D-047 · 2026-10-23 · 🟡 Pinned timing runs, at most 16 ranks per node
**Applied:** `--bind-to core` in `mpi_launch.mpirun_cmd` and `cluster_env.sh`
(cluster runs only; local runs stay unpinned). The rank ladder is 1, 2, 4, 8,
16 ranks per node (3–48 on the default hostfile; the 72-rank point with
Hyper-Threading siblings is dropped). Recommended trials: 5
(`./run_cluster_suite.sh 5 100`). Strong scaling uses a larger fixed domain:
12 × 12 blocks of 256² cells, one AMR level (`--max-level 1`), 3.3× more Navier
cell updates than the 9 × 9 domain for about the same halo traffic (WSL, 3
ranks); `MAX_LOCAL_BLOCKS` raised from 48 to 96 so 3 ranks can hold 48 blocks
with room for migrations. Note: with 16 ranks per node, half run on E-cores
(the i9-12900 has 8 P + 8 E cores); ≤ 8 per node stays on P-cores.

**Original finding:** cv up to 53 % (ablation) and 69 % (ladder): 24 ranks per node use
Hyper-Threading siblings and E-cores, ranks are not pinned. Options:
`--bind-to core`, at most 16 ranks per node for timing runs, 5 trials.
Strong scaling (fixed 9 × 9 domain) shows no speed-up past 6 ranks on this
network; a larger fixed domain is needed to show scaling.

### D-046/D-047 measured effect (2026-10-23 18:30 run, 5 trials, pinned)
Navier proposed final L2 1.5–7.8 × 10⁻⁴ at every rank count (was up to 1.0 × 10⁻¹)
while still significantly faster at 3, 6, 48 ranks (1.20–1.32×, 95 % CIs
non-overlapping). Baseline cv 0.1–3.4 % at 3/6/24/48 ranks (12 ranks
15–18 %). Strong scaling with the 12 × 12 × 256² domain still peaks at 6 ranks
(efficiency 0.04 / 0.02 at 48). analysis/CLUSTER_RUN_2026-10-23e.md.

### D-048 · 2026-10-24 · 🟡 Carbon-aware accuracy budget (replaces the α-cap governor)
**Applied:** with t = position of the grid intensity between the trace's
p25 and p75 (0 clean … 1 dirty): (1) **clean grid (< p25): no new
approximations** (`METRIC_APPROX_CARBON_HELD`); (2) a block may *start* an
approximation only while its accumulated error is below
`--error-budget × (0.5 + 1.5 t)`; (3) a coarse block is forced back to full
resolution at a fixed cap of `2 × --error-budget` (a drifting factor made
blocks flip between coarse and fine and waste budget on first-step
errors; seen in WSL: 11 vs 3 restores); budget spent no longer bans a block
for good, so headroom returns when the grid gets dirtier; (4) α window
[1 + t, 1.5 + 2t]. The migration cost keeps its carbon scaling. The old
governor stays as `--ablation oldcarbon`. Trace windows: offset =
seed × 7919 mod trace length (was seed mod length, so seeds 1000–1004 saw
neighbouring windows with the same grid conditions). New metrics:
`METRIC_BUDGET_FACTOR_MEAN`, `METRIC_APPROX_BLOCK_STEPS_CLEAN/_MID/_DIRTY`,
`METRIC_CARBON_STEPS_CLEAN/_MID/_DIRTY`.
**WSL check** (Navier, 6 ranks, 5 trace windows, new / old / none): share of
coarse block-steps in dirty periods highest with the new mode in 4 of 5
windows (19 / 11 / 15 %, 6 / 5 / 5 %, 51 / 42 / 46 %, 37 / 32 / 35 %); clean-window
seed: 4 vs 796 / 722 coarse block-steps, final L2 3.9 × 10⁻⁵ vs 4.6 / 4.0 × 10⁻⁴;
final error equal or lower in 4 of 5. CO₂ needs the cluster (no RAPL in WSL).

**Original finding:**
**Measured (ablation, 5 trials):** without the governor proposed is faster in
all four cells (e.g. heat 12 ranks 1.38× vs 1.11×) and emits 6–18 % less CO₂
(Navier 12 ranks 0.051 vs 0.058 g). The governor caps α in dirty-grid periods
(final α 1.8–2.0 vs 3.1–3.4), i.e. less approximation and longer, more
energy-hungry runs exactly when energy is most carbon-intensive. Option:
invert it into a carbon-aware accuracy budget (spend more of the error budget
when the grid is dirty, compute at full resolution when it is clean).

### D-049 · 2026-10-24 · 🟡 Noise-aware migration gate
**Applied:** every rank keeps an EMA mean and variance (β = 0.25) of each
rank's measured load; a move in `proposed_decision()` must save more than
`--noise-gate K` (default 2) standard deviations of the load difference
sqrt(var_hot + var_target), otherwise the engine approximates instead.
`METRIC_NOISE_GATED` counts decisions where the gate blocked every move;
ablation variant `nogate` (`--noise-gate 0`). WSL (Navier, 12 ranks, 100
steps, 2 seeds): 84 → 3 migrations, 86–89 gated decisions, time unchanged
within noise (moves are nearly free in WSL; the cluster's 24-rank case is the
real test).

**Original finding:**
**Measured:** at 24 ranks (8 per node, all P-cores) proposed is significantly
slower on both workloads (0.74–0.77×, 53–81 migrations); at 48 ranks (half on
E-cores) migration-only is the best ablation variant (1.32× / 1.52×). The
migration test (saving over 10 steps vs measured move cost) does not account
for the noise of the measured loads. Option: require the predicted saving to
exceed the measured load noise (e.g. 2 standard deviations over recent
cycles).

### D-050 · 2026-10-24 · 🟡 Communication: aggregation, overlap, fused collectives
**Why:** communication is 80–99 % of per-rank time on the cluster (every run
since 2026-10-23); balancing and approximation only work on the remainder.
**Applied (each part has a switch, default on):**
1. `--aggregate 1`: one halo message per neighbour rank per stage (all faces
   to that rank, ordered by the receiving block id and face on both sides),
   not one per block face. WSL: halo messages 13,226 → 7,002 (Navier 6 ranks),
   29,564 → 16,338 (12 ranks).
2. `--overlap 1`: the exchange is split into begin/end
   (`domain_exchange_begin/_end`); every block's interior cells (no ghost
   reads) are computed into a scratch buffer while messages are in flight,
   with `MPI_Testall` between blocks (messages above the eager limit only
   progress inside MPI calls; without it the overlap made WSL 2–8 % slower);
   the boundary ring follows the exchange. Solver kernels gained
   `*_update_part(…, PART_INTERIOR | PART_RING | PART_ALL)`; results are
   bit-identical to one full sweep.
3. `--fused-collectives 1`: per step, one `MPI_Allgather` carries loads,
   block counts/bytes, error sums, migration counts and rank 0's cycle time
   (replaces the error `MPI_Reduce`, the load `MPI_Allgather` and the telemetry
   `MPI_Reduce`); every rank computes the same decision (proposed, greedy,
   diffusion; identical inputs, so no `MPI_Bcast` of the plan; hybrid-ai still
   broadcasts, its model runs on rank 0); the "approximation applied" flag
   rides on the table-sync `MPI_Allreduce` (was an extra `MPI_Bcast`); the
   per-step `MPI_Barrier` is kept only at the warm-up step to start the timer.
   Collectives per step: 7 → 2 (Allgather + Allreduce). They cannot be one:
   the decision needs the gathered loads and the next halo exchange needs
   the tables after the decision is executed.
New metrics `METRIC_HALO_MESSAGES`, `METRIC_OVERLAP`, `METRIC_HALO_AGGREGATE`,
`METRIC_FUSED_COLLECTIVES`. Ablation variants `legacycomm` (proposed) and
`baseline-legacycomm` (all three off) give the cluster A/B.
**WSL results:** 48/48 comparisons (2 workloads × 6/12 ranks × 3 seeds × 4
modes) bit-identical to the legacy mode (final L2 = 0); all balancers finish
with replicated decisions, migration-only physics identical; validation
unchanged. Wall time within ±5 % of legacy in every mode, over shared memory
and over TCP loopback (0.98–1.03×), while measured communication time falls
5–25 % (TCP loopback): WSL latency is 1–20 µs, so there is little to save; the
effect has to be measured on the cluster (300 µs).

### D-051 · 2026-10-28 · 🟡 Network changed: D-Link removed
The author removed the D-Link 100 Mbit/s switch; the nodes now use the
institute network (same `cl0` addresses). Measured: 65 µs, 87 MB/s between
nodes (was 300 µs, 10.8 MB/s). Runs before 2026-10-28 are a different
network regime and are not comparable; the paper uses both as two measured
regimes (analysis/CLUSTER_RUN_2026-10-28.md).

### D-052 · 2026-10-28 · ✅ Architecture frozen; paper built from the data
**Author's request:** analyse where the work stands and move to the end goal
before the submission date. **Decision:** no new mechanisms; the final
architecture (v7) is the current code: measured-cost hybrid engine with
noise gate, shadow-verified error control with accumulated budget,
carbon-aware budget, SL-HLB-RL, D-050 communication layer, contiguous pinned
placement. **Paper:** `paper/slhlb_paper.tex` (IEEE conference, 6 pages,
compiles with pdflatex); every number, table and figure is generated by
`scripts/make_paper_figures.py` from `paper/data/` (copies of the
2026-10-28 fast-network run and the 2026-10-23 18:30 slow-network run).
Claims were checked against the tables; known weaknesses are stated in the
paper (slow-network data from the earlier code version, noise gate too strict
on the fast network, mixed CO₂ effect, three nodes). Open for the author:
author list, venue, reference check (all entries are published works; verify
pages), optional controlled re-run of the slow regime with `tc` throttling
on the nodes.

### D-053 · 2026-10-28 · 🟡 SL-HLB chooses a strategy per cycle (plan-level cost model)
**Why (author):** the hybrid did not dominate: on the fast network plain
greedy migration beat it on Navier–Stokes by up to 1.6×, because the engine
moved at most one block per cycle and the noise gate blocked useful moves.
Goal (author, with a one-month extension): a hybrid that matches or beats the
best single strategy in every configuration.
**Applied:**
1. `evaluate_plans()` builds the greedy plan, the diffusion plan and the best
   single move, replays each on the measured rank loads (predicted gain of
   the maximum load) and charges every move its measured transfer cost along
   the critical path (net = HORIZON × gain − cost). Approximation keeps its
   α-weighted benefit. SL-HLB runs the ungated plan with the largest positive
   net if it beats approximation, else approximates if that passes the gate,
   else does nothing. `METRIC_STRATEGY_*` counts the choices.
2. Noise gate revised: the first version (variance of each rank's total load)
   was inflated by our own moves and by AMR and blocked almost every plan
   (trace: greedy plans with net 10× the approximation benefit gated). Now each
   block keeps an EMA variance of its measured step time; a rank's noise is
   the sum over its blocks (carried in the fused allgather and with migrated
   blocks); every action, approximation included, needs gain > K σ.
3. SL-HLB-RL: 5 actions (greedy plan, diffusion plan, single local-first move,
   approximate, none) and a 7-value state (the 4 measured features + the
   evaluator's predicted nets of greedy, diffusion, approximation).
   `ai_engine`, `online_trainer.py`, `init_policy.py`, `rl_agent.py` updated
   (`STATE_DIM`, `N_ACTIONS` in one place); experience rows `s0..s6,action,
   n0..n6,…`; learning history counts actions by name.
4. `network_regime.sh slow|fast|status`: `tc netem` on `cl0` of every node
   (100 Mbit/s, 150 µs one-way) so both network regimes can be measured with
   the same code.
**WSL check (12 ranks, 100 steps, 2 seeds; single runs):** SL-HLB now picks
greedy plans early and no action once the imbalance is within noise; Navier
2.46 / 2.97 s vs greedy 2.67 / 2.62 s, diffusion 2.61 / 2.60 s, baseline
3.54 / 3.81 s; heat 0.81 / 1.01 s vs greedy 0.90 / 0.97 s, baseline 0.87 /
0.88 s; migration-only physics unchanged (final L2 = 0). Trainer round trip
with the new format verified (ONNX [1,7] → [1,5]).

### D-054 · 2026-10-28 · 🟡 Sequential noise test; SL-HLB-RL learns over horizons with guidance
**Measured (D-053 runs, analysis/CLUSTER_RUN_2026-10-28b.md):** analytic
SL-HLB never significantly slower than the best single strategy in 18 of 20
configurations (slow network 6 wins / 4 matches / 0 losses; fast 2 / 6 / 2);
SL-HLB-RL collapsed to "no action" (0 wins, 12 losses).
**Applied:**
1. Noise test: threshold = K sqrt(var_noise × 1/3 / n) — 1/3 because decisions
   use EMA costs (weight 0.5), n = consecutive cycles with the same hot rank.
   The previous threshold (one sample's noise) blocked persistent real
   imbalances (WSL trace: 10–20 % gains gated for tens of cycles).
2. SL-HLB-RL: reward over the next 5 decisions of the same run (one-step
   reward penalised every migration); experience appended over the campaign
   with an episode id per run (was overwritten each run); guided exploration:
   with probability 0.5 × 0.97^updates (≥ 0.05) the analytic choice is executed
   and logged (`METRIC_RL_GUIDED`); the trainer writes `ai_models/rl_updates.txt`,
   reset by the suite with the neutral policy.
**WSL:** SL-HLB / best single strategy 0.90–1.01 (3 seeds, 6/12 ranks, both
workloads); experience accumulates across runs; trainer counts updates.

### D-088 · 2026-11-10 · Paper to IEEE conventions (author review)
The authors asked for six changes; the venue is still open, so the paper
follows the general IEEE conference format (IEEEtran `conference`):
1. **Index Terms in alphabetical order.**
2. **References numbered in order of first citation.** The
   `thebibliography` items are reordered by first `\cite` in the source; all
   30 are cited. Checked in the PDF: first appearances run 1 … 30.
3. **Acronyms in full at first use**, in the abstract and again in the body:
   * RAPL (Running Average Power Limit), ECMWF (European Centre for
     Medium-Range Weather Forecasts), IFS (Integrated Forecasting System);
   * FP32 / FP64 (single / double precision), E-/P-cores, AMR;
   * PDE, MPI, FTCS, RMS, TCP, L3, PE (processing element), UK;
   * q16 (named where it is defined), Gcell/s.
   * The table row "SL-HLB migration", undefined in the paper, is now
     "Migration engine".
4. **"What Did Not Work" removed**, with its denormal figure and every
   pointer to it (abstract, introduction, System, main comparison,
   overheads, conclusion).
   * Kept inline, where they explain a result: flush-to-zero with its reason
     (E-core kernels up to 4.5× slower with gradual underflow), and why
     migration gains vanish with E-cores (kernel time per cell depends on how
     many ranks of a node compute at once).
5. **New Future Work section** before the Conclusion: a cheaper bound (data
   on the halos), a tighter bound across refinements, compression inside the
   tolerance controller, non-monotone schemes, bandwidth-aware cost models,
   and a wider evaluation.
6. **Acknowledgment heading kept, text left blank** for the authors.

Builds at 9 pages, no warnings.

### D-087 · 2026-11-05 · All campaigns re-run on the D-086 binary; paper data swapped
**Archives**, run one after another from 09:13 to 15:43 (checked from the file
times; no campaign overlapped another):

| archive | runs | notes |
|---|---|---|
| phase9 `..._143014` | 518 | AMR 100 %, bound 334/334 |
| phase7 fast `..._143944` | 254 | AMR matched except coarse/el-c, as at K = 1; bound 63/63 |
| phase7 slow `..._154111` | 140 | AMR 100 %, bound 10/10 |
| phase10 `..._144722` | 12 | AMR 100 % |
| amrex fast / slow | 45 + 45 | |
| charm fast `..._150420` | 96 | **invalid for our side**, see below |

* Every slhlb log reports `SYNC_EVERY: 8`; every bound log reports
  `BOUND_EXCHANGE`.
* No run failed.
* **phase9:** ran `all` twice on the same binary, then `x5,x6`, so the CSV
  has 928 rows.
  * Kept: the second `all` (rows 411–820, whose logs are in the archive)
    plus `x5,x6`, 518 rows.
  * The two `all` runs agree: wall-time ratio 0.996 (90 % of pairs within
    ±7 %); final errors identical in 406 of 410 (the other 4 are speed
    placement).
* **charm:** the 36 slhlb runs ran at K = 1.
  * `charm_campaign.sh` set `SLHLB_SYNC_EVERY=1` for every non-`-ns` slhlb
    variant, since D-084.
  * Fixed: unset by default (binary default 8); `-ns` sets 1000; the `sync`
    set's comparison variants set 1.
  * The Charm++ runs are valid; our side must be re-run.
  * Until then the Charm++ section's "ours" numbers are the old K = 1 runs.

**Data:** the previous data of phase7, phase9, phase10, amrex and charm is in
`paper/data/pre_d085/`. New CSVs and logs are in place. `charm_comm` and
`charm_sync` are unchanged: Charm++-only rows, and the D-084 diagnosis at
K = 1 on purpose.

**Changes in the paper's numbers** (100 macros changed):
* FP64 is 1.1–2.0× faster, so FP32 speed-ups over FP64 shrink a little:
  * phase 7: FP32 1.75–1.97× (was 1.88–2.17×); full system 1.88–2.52×
    (was 1.66–2.64×);
  * the slow network's full system improves: 1.92–2.52× (was 1.66–2.06×).
* **AMReX:** our FP64 is now 1.11–1.22× AMReX on P-cores (was 0.90–1.06×)
  and 0.96× with E-cores (was 0.70×). On the slow network our full system is
  3.14–4.58× AMReX FP64 (was 0.93–2.31×).
* **Carbon-elastic with the bound, heat, 12² domain:** 1.02–1.03× FP64
  (K = 1: 1.26–1.67×). The bound's per-step neighbour exchange (3 blocks per
  rank, up to 12 partners) and max |u| pass cost 62 % for heat at
  16 per node (K = 1: 18 %). On 24² it is 1.12–1.40×.
* **Bound growth over refinements** is much smaller, because regridding
  every 8 steps means fewer refinement events:

  | | K = 1 | now |
  |---|---|---|
  | x6 at 1200 steps, heat | 2.5e2 M0 | 36 M0 |
  | x6 at 1200 steps, advdiff | 1.3e4 M0 | 7.8e2 M0 |
  | phase 10 control, heat | 1.4e13 M0 | 1.2e10 M0 |

* Carbon savings: FP32 −45/−55 % (was −44/−46 %); FP64-clean −49 % (was
  −33 %).
* E-cores: the full system at 16 vs 8 per node is 1.00–1.11× on the
  normal network (was 0.96–1.00×) and 0.78–0.93× on the slow one.

**Text revised:**
* the sync interval (System) and the step diagram;
* the bound's communication;
* E-cores ("add little");
* 48² placement seeds (advdiff and NS every seed, heat two of three);
* Charm++ (P-core ratio as a range; the per-step collectives as the
  diagnosis behind the 8-step synchronisation);
* the bound's overhead and why the elastic heat result falls on 12²;
* future work (a bound whose neighbour data rides on the halos).

Builds at 9 pages, no warnings.

**Charm++ re-run** (`charm_fast_results_20261105_171011`, 16:54–17:10):
* The CSV holds the old 96 rows and the new 96, because the binary did not
  change and so the folder was kept. Kept: rows 97–192, with their logs.
  `summary.txt` is rewritten from those rows.
* All 36 slhlb logs report K = 8; no run failed. Charm++ FP64 repeats
  within 3 % (`ChmRepeatMax`).
* **Ours vs Charm++ FP64:**

  | | 8 per node | 16 per node |
  |---|---|---|
  | FP64 | 1.08–1.23× (was 0.99×) | 0.86–0.94× (was 0.67–0.79×) |
  | FP64 with speed placement | | 0.90–1.11× |
  | full system | 1.58–3.49× | 1.29–2.20× |

  These match the D-084 runs without per-step collectives (1.25 / 0.96 /
  1.12 on 24²; 0.87 on 48²).
* **Paper:**
  * new macros `ChmSpeedSixMin/Max`;
  * the Charm++ sentence now compares with Charm++ directly at 16 per
    node, instead of our own 8-per-node throughput (0.74×, only because
    ours at 8 per node is now faster than Charm++);
  * fixed an older error: the comparison's full system runs without the
    bound, but the text said "with its bound".
* Builds at 9 pages, no warnings. All campaigns are in; nothing pending.

### D-086 · 2026-11-05 · Bound by neighbour exchange instead of a table reduction
**Problem:** in the valid K = 8 phase 9 run
(`phase9_fast_results_20261105_010203`; 410 runs, all logs K = 8, no
failures, AMR 100 % matched, bound 158/158 held), runs with the bound barely
gained:
* carbon-elastic with the bound: 0.96–1.02× FP64 at 4 and 8 per node
  (K = 1: 1.23–1.29×);
* the K = 1 logs show where the time goes: the per-step max |u| pass is
  cheap (0.02–0.14 s), but the bound's per-step `MPI_Allreduce` of the
  whole table (8 doubles × every block) costs 0.27 s of 0.46 s on 12²
  blocks and about 1.1 s of 2.3 s on 24².
* An own block's bound needs only neighbour data: bounds within
  substeps + 1 blocks, table entries within substeps + 2 (the 5 × 5 window
  of block maxima). Plus a few global scalars.

**Decision:**
* Each step, every rank sends the table entry and the bound of its own
  blocks to every rank that owns a block within R = substeps + 2
  (Chebyshev). Messages are point-to-point on a duplicated communicator.
  The relation is symmetric, so both sides derive the same ascending id
  lists and the messages carry no ids.
* The update loops are unchanged. Only own blocks and the ring are
  current, and an own block's result depends only on them, so its
  arithmetic is exactly the replicated one.
* Global quantities come from own blocks and **one MAX reduction of 7
  doubles**: max |u| (M0 and Mmax), not-monotone flag, the tolerance's
  d32, max bound before and after refinement (amplification and the bound
  itself), refinement flag, coarse flag.
* **Fixed along the way:** the coarse flag in `BOUND_VALID` was rank 0's
  only.
* When owners change (migration, sync steps only), the bounds of the moved
  blocks are shared once by a reduction, and the lists are rebuilt.
* SL-HLB's block-table reduction no longer carries the bound table.
  proposed + bound now updates the bound in the AMR section like every
  other run, so its order differs; not used in the paper.
* New metric `METRIC_BOUND_EXCHANGE` (rank 0's neighbours and messages).
  The campaign guards require it.

**WSL test:** 56 of 56 comparisons against the D-085 binary are
bit-identical in BOUND_ABS / REL / M0 / MMAX / VALID / HOLDS / TRIPPED_STEP,
TOL_* (bound, met, d32, FP32-on step, switches, amplification), final
errors, AMR hash, FP32 steps and heat total.
* Configurations: heat FP32 with the bound; heat elastic with q16 and the
  bound; advdiff FP32 and FP32 + q16 with the bound; heat and advdiff
  tolerance; `--bound-limit`.
* Geometries: 12 ranks on 8², 7 on 12², 3 on 8², 12 on 24²; each at K = 8
  and K = 1.
* Ranks exchange with 2–11 neighbours.
* With migrations (diffusion, proposed migonly + bound) the bound is valid
  and holds.

**Consequence:** the K = 8 phase 9 data (D-085) is superseded; every
campaign is re-run on the D-086 binary (`fresh_results_dir` moves the old
folders aside).

**Cluster check** (`phase9_fast_results_20261105_015151`; 410 runs, all K = 8
with the exchange, no failures, AMR 100 %, bound 158/158 held, tolerance
unchanged):
* The exchange helped only a little.
  * Carbon-elastic with the bound on 24²: 1.10× FP64 at 4 and 8 per node
    (D-085: 0.99–1.02×; K = 1: 1.23–1.24×).
  * Tolerance runs gained 0.02–0.14.
* The `amr` timer is still 0.9–1.2 s in carbon-elastic runs (fp32:
  0.02 s), while `gather` fell from 0.17 to 0.01 s.
* So the cost was never the table's size. It is the global
  synchronisation: every rank waits for the slowest one at the per-step
  reduction, and the 7-value reduction does the same.

**Second change (same decision):**
* The per-step 7-value reduction now runs only when the global values steer
  a decision: tolerance controller, `--bound-limit`, and step 0 for M0.
* A plain `--bound` run keeps local maxima (Mmax, not-monotone,
  coarse, own max bound). `bound_finalize()` reduces them once after the
  loop, on all ranks and untimed. The final values are the same.
* WSL: again 56 of 56 bit-identical against D-085; migration runs valid
  and holding.
* The cluster data `..._015151` is therefore superseded as well.

### D-085 · 2026-11-04 · Decisions every 8 steps (`--sync-every`, default 8)
**Problem:** the two per-step global collectives (D-084) cost 0.8–2.5 ms
per step on every run, while carrying nothing on most steps. The author
decided to change the system and re-run all campaigns.

**Decision:** `--sync-every K`, default 8 (also `SLHLB_SYNC_EVERY`, which
overrides it). Sync steps are every K-th step, and every step during
warm-up.
* **Only on sync steps:**
  * the load allgather;
  * the block-table reduction of SL-HLB's plan valuation;
  * `domain_sync_tables`;
  * every decision: migration plans (greedy, diffusion, Zoltan, proposed),
    approximation picks, the restore of blocks on ranks that are no longer
    hot, `tune_alpha`, and the hysteresis streak, which now counts sync
    cycles;
  * the AMR regrid. The indicator is skipped in between, except on bound
    runs, which still need max |u| every step;
  * size changes of coarse blocks: budget restores and error-limit
    reverts.
* **Still every step:**
  * the bound's own allreduce, so the guarantee is unchanged;
  * FP32-block reverts (they do not change a block's size), the bound
    guard and the tolerance controller;
  * carbon-elastic fidelity, which still syncs the tables every step when
    a level is `coarse`. This affects only el-c and coarse, where the
    collective stays.
* **Why 8:** the perturbation events come every 8 steps
  (`INJECT_INTERVAL`), so each event is regridded on the step it happens.
  Refinement and coarsening between events lag by at most 7 steps. FP64
  references use the same K, so AMR histories still match.
* **Not supported:** hybrid-ai, and `--approx-kind auto` without carbon
  fidelity (knob epochs). They fall back to K = 1 and warn only if K was
  set explicitly.
* **Campaign guards:** phase7, phase9, phase10, amrex and charm stop with
  "predates D-085" if the binary lacks `--sync-every`.

**WSL test** (12 ranks, 8², 40 steps):
* **K = 1 is bit-identical to the D-084 binary** in all 8 configurations:
  heat FP64; heat elastic with q16 and the bound; advdiff FP32 with the
  bound; tolerance; Navier full; coarse; diffusion; migonly. Only
  timing-dependent values differ (halo bytes and efficiency ratio under
  speed placement or migration).
* **K = 8:** heat, advdiff and Navier runs match their own K = 8
  reference's AMR hash, and the bound holds (valid) for heat and advdiff.
* **Every mode runs:** diffusion, migonly, proposed, tolerance (met),
  coarse, el-c, Zoltan and the uniform grid. Hybrid-ai falls back to 1.
* Heat conservation error with AMR is the same order at K = 1 and K = 8
  (2.9e-5, from interpolation at refinement).

**Consequence:** every number in the paper comes from K = 1. All campaigns
are re-run with the D-085 binary; the old data moves to
`paper/data/pre_d085/`.

**First re-run invalid (2026-11-05):** `phase9_fast_results_20261105_001507`
must be discarded.
* The campaigns create an FP64 reference only if its `.bin` is missing, and
  the K = 1 references were still on the cluster. The K = 8 runs were
  therefore compared against them: AMR mismatches, and invalid error and
  bound columns.
* Every campaign also appends to an existing `runs.csv` (957 rows: old and
  new mixed).
* The wall times are K = 8, but the run cannot be used.
* **Fix:** `fresh_results_dir` in `cluster_env.sh`, used by phase7, phase9,
  phase10, amrex and charm.
  * Each results folder stores the md5 of `scripts/slhlb_sim` in
    `.binary_md5`.
  * A folder written by another binary, or one without the file, is moved
    to `<folder>_pre_<timestamp>` (unique name, nothing deleted).
  * Parts of one campaign run on the same binary share the folder.
  * Tested in WSL: first run moves the old folder, the same binary keeps
    it, a changed binary moves it again.

### D-084 · 2026-11-04 · Where our 16-per-node loss goes: per-step global collectives
**Problem:** Charm++ keeps 0.91–0.99× of its 8-per-node throughput at 16
per node, and our FP64 only 0.67–0.79× (D-082). Is that the hardware or our
code?

**Analysis** of the D-082 logs (RANKTAB, our FP64 with even placement, 300
steps, mean over ranks and 3 trials), in seconds:

| configuration | wall | slowest-rank solve | gather + exec |
|---|---|---|---|
| 24², 8 per node | 1.19 | 0.90 | 0.30 |
| 24², 16 per node | 1.79 | 1.24 (E) | 0.55 (E) |
| 48², 8 per node | 6.10 | 5.55 | 0.55 |
| 48², 16 per node | 8.42 | 7.57 (E) | 0.84 (E) |

* gather and exec are two global collectives that run every step, even
  with `--balancer baseline` and a static placement:
  * the load `MPI_Allgather` (21 doubles per rank);
  * `domain_sync_tables`, an `MPI_Allreduce` of 2 × nb + 1 ints.
* On a run that does not balance they carry nothing. Charm++ has no
  per-step global synchronisation.
* At 24² our E-rank solve per substep (2.1 ms) equals Charm++'s whole
  substep (2.0 ms); the extra is the collectives (about 0.9 ms per
  substep).
* At 48² both parts contribute: the E-rank kernel is about 13 % slower than
  Charm++'s substep, and the collectives add about 1.4 ms per substep.

**Decision (diagnosis switch):** `SLHLB_SYNC_EVERY=K` runs these two
collectives only every K steps (during warm-up, every step).
* It is only allowed where they carry nothing: `--balancer baseline`,
  `--max-level 0`, no `--bound`, fused collectives. Otherwise it prints a
  warning and is ignored.
* A rank's own allgather entry is still updated.
* `charm_campaign.sh fast 3 300 sync` runs slhlb-fp64, slhlb-speed and
  slhlb-full with and without the collectives (`-ns`, K = 1000), plus
  charm-fp64: 84 runs.

**WSL test** (12 ranks, 24², 60 steps):
* With K = 1000 the final field is identical to the per-step run
  (`--ref-in`: L2 and L∞ error 0).
* Heat total is identical for baseline, speed and full.
* `--balancer proposed` refuses the switch.
* The WSL timings say nothing, because collectives on one machine are
  cheap.

**Cluster result** (`charm_fast_sync_results_20261104_232216`, copied to
`paper/data/charm_sync/`; 84 runs, none failed; all 36 `-ns` logs report
SYNC_EVERY 1000).
* **Results unchanged:** heat totals are identical between each pair,
  except the full system at 16 per node on 24². There they differ in the
  7th digit, as much as between trials with the collectives on: speed
  placement measures core speeds anew in each run, so the q16 face layout
  changes.
* **Cost of the collectives:** 0.8–2.5 ms per step (0.9 ms at 24 ranks on
  24², 2.5 ms at 48 ranks on 48²).
* **Throughput relative to Charm++ FP64**, same campaign:

  | configuration | with collectives | without |
  |---|---|---|
  | 24², 8 per node, FP64 | 0.97 | 1.25 |
  | 24², 16 per node, FP64 | 0.68 | 0.96 |
  | 24², 16 per node, speed placement | 0.71 | 1.12 |
  | 48², 16 per node, FP64 | 0.79 | 0.87 |

  * On 24² the collectives explain the whole gap to Charm++.
  * On 48² they explain part of it; a slower E-core kernel remains. Speed
    placement gains nothing there without the collectives (0.83 → 0.82).
* **Full system** without the collectives: 1.07–2.78× faster. On 24² at
  8 per node it is 3.88× Charm++ FP64, because the FP32 working set fits
  in L3.
* **Paper:**
  * The Charm++ paragraph now says where the loss goes, and that all other
    results include these collectives.
  * New future work: decisions that need no global collective every step.
  * Still 9 pages.
* **Consequence (not done):** the main system could run its decision
  collectives every K steps. That would change every measured number, so
  it is not part of this paper's data.

### D-083 · 2026-11-04 · Charm++ communication-aware balancers
**Problem:** GreedyLB and RefineLB (D-082) ignore communication by design,
so a reviewer can say we picked the wrong Charm++ balancers.

**Decision:** test the two communication-aware balancers built in Charm++
8.1.
* MetisLB partitions the measured object communication graph with METIS.
* RecBipartLB bisects that graph recursively.
* Both need `+LBCommOn`, because Charm++ does not record communication by
  default. Both run rate-aware (`+LBTestPESpeed`).
* The baseline now links `-module MetisLB -module RecBipartLB`.
* `charm_campaign.sh fast 3 300 comm` runs charm-fp64, charm-metis,
  charm-recbip and slhlb-speed on 24² and 48² blocks, at 8 and 16 per
  node: 48 runs, into `results/charm_fast_comm`.
* `charm_setup.sh` must be re-run to rebuild the baseline; Charm++ itself
  is kept.

**WSL test** (12 ranks, 3072², 200 + 10 steps):
* Both balancers run, move blocks (44–52 per PE) and leave the field
  identical to AMReX.

| run | time |
|---|---|
| no balancing | 1.11 s |
| MetisLB | 1.26–1.37 s |
| RecBipartLB | 1.25 s |
| GreedyLB | 1.43–2.58 s |

* Campaign dry run: the variant set, file names and CSV rows are right.
  Launching needs the cluster.

**Cluster result** (`charm_fast_comm_results_20261104_230235`, copied to
`paper/data/charm_comm/`; 48 runs, none failed):
* The no-LB reference repeats the D-082 campaign within 1 %; slhlb-speed
  matches too.
* **Both balancers slow the run down:**

  | balancer | 24², 8 per node | 24², 16 per node | 48² |
  |---|---|---|---|
  | MetisLB | 0.31× | 0.18× | 0.40–0.41× |
  | RecBipartLB | 0.28× | 0.19× | 0.45× |

  That is better than GreedyLB (0.11–0.15×) but worse than RefineLB
  (0.66–0.90×) and than no balancing.
* They leave between 2 and 163 blocks on a PE, against 12–96 under the
  default map. E-cores keep about half the blocks.
* The field is identical to the runs without load balancing.
* **Paper:** two rows added to `tab:charm`, plus one sentence in
  `sec:charm`. The threats now say five of Charm++'s balancers were tried,
  not all. Still 9 pages.

### D-082 · 2026-11-04 · Charm++ baseline: an established load balancer on P- and E-cores
**Problem:**
* The paper claims that moving work does not pay on these nodes, and that
  even speed placement cannot make the E-cores useful.
* A reviewer will ask whether an established load balancer does better.

**Decision:**
* `charm_bench/heat` implements the same uniform FTCS heat problem as the
  AMReX baseline in Charm++ v8.1.0 (released 2026-10-13; the v9 releases
  are alphas).
  * Each 128² block is a migratable chare in a 2D chare array.
  * Ghosts are exchanged by SDAG messages, matched by step number.
  * Charm++ measures object loads and balances them at AtSync every 100
    steps.
* It is built on the MPI machine layer, so it is launched by `mpirun` with
  the same binding as `slhlb_sim`. FP64 and FP32 builds.
* `charm_setup.sh` builds Charm++ and the baseline on the master and copies
  them to the workers.
* `charm_campaign.sh <regime>` runs the following variants on 24² and 48²
  blocks, at 8 and 16 ranks per node, 3 trials:

  | variant | what it is |
  |---|---|
  | charm-fp64 | default block map, no LB |
  | charm-greedy0 | GreedyLB, PEs assumed equal (the Charm++ default) |
  | charm-greedy | GreedyLB with `+LBTestPESpeed` (rate-aware) |
  | charm-refine | RefineLB, rate-aware |
  | charm-fp32 | FP32 build, no LB |
  | slhlb-fp64 | our code, FP64, even placement |
  | slhlb-speed | our code, FP64, speed placement |
  | slhlb-full | our code, FP32 + speed placement + q16 halos |

  * Rate-aware means each PE's speed comes from a 0.2 s CPU-timing loop
    (`LDProcessorSpeed`), and the object loads are scaled by it.
  * Each run reports blocks per PE, and how many blocks sit on E-core PEs
    (from `/sys/devices/cpu_atom/cpus`).

**WSL test** (12 ranks, 3072², 200 + 10 steps):
* The field maximum (1098.574149) and sum (3068337503) are identical to
  AMReX FP64, with and without load balancing.
* FP64 takes 1.00 s, against 0.98 s for AMReX; FP32 takes 0.63 s.
* The balancers run and move blocks (43–53 per PE with Greedy).
* `slhlb_sim --placement speed` in FP64 runs.
* The Charm++ build needs `-j4` in WSL (7 GB); `-j16` was killed.

**Cluster result** (`charm_fast_results_20261104_221538`, copied to
`paper/data/charm/` with the logs; 96 runs, none failed). All ratios are
relative to Charm++ FP64 without load balancing, paired by trial.
* **Same field:** all Charm++ FP64 runs end with the same field maximum,
  with and without load balancing.
* **Equal FP64 speed on P-cores:** our FP64 runs at 0.99× Charm++ FP64 at
  8 per node.
* **Every balancer slowed the run:**
  * GreedyLB: 0.11–0.15×, the same with or without `+LBTestPESpeed`. It
    scatters neighbouring blocks over the nodes, leaves up to 7 PEs empty
    (12 of 24 runs had an empty PE), and at 16 per node puts only 20–29 %
    of the blocks on E-cores.
  * RefineLB: moved no block, yet 0.66–0.90×, from the cost of measuring and
    synchronising.
* **E-cores:** Charm++ at 16 per node, with half the blocks on E-cores,
  keeps 0.91–0.99× of its 8-per-node throughput; ours keeps only
  0.67–0.72×, and speed placement recovers 1.07–1.09×.
  * The nodes' bandwidth is saturated, so the E-cores add nothing to
    either code.
  * Our larger loss at 16 per node is our implementation's, not the
    hardware's.
  * The paper's placement paragraph (written for D-081) said only
    "memory bandwidth", which was incomplete; it is now corrected.
* **FP32:**
  * Charm++ FP32 is 1.88–1.98× faster on 48² blocks.
  * On 24² blocks at 8 per node it is 6.08×, because the working set fits
    in L3, as with AMReX.
  * Our full system is 1.20–1.43× on 48² and 2.13× on 24² at 8 per node.
* **Paper:**
  * New subsection `sec:charm` with `tab:charm`, after the AMReX
    subsection.
  * Updated: the abstract, the introduction, related work, the setup, the
    placement paragraph and the threats (communication-aware Charm++
    balancers not tried).
  * The paper is now 9 pages: references 14–30 are on page 9.

### D-081 · 2026-11-04 · Larger domain and long runs (x5, x6)
**Problem:**
* Runs last seconds, and the largest domain was 24² blocks.
* Reviewer point 4 asks for a larger domain, where the E-cores and speed
  placement could show a gain.

**Decision:** two new phase 9 experiments, not part of `all`
(`./phase9_campaign.sh fast x5,x6`, about 1 h):
* `x5`: 48 x 48 blocks of 128² (6144² base cells, 16x phase 7), 300 steps,
  8 and 16 ranks per node, heat / advdiff / navier, the x1 variants
  (fp64, fp32, full, full-elastic with the bound), 3 seeds.
  * 4/node would need 192 blocks per rank, so it is left out. Refined
    blocks keep their identity (their n grows), so the block count stays
    48².
* `x6`: 24 x 24 blocks, 16/node, LONG steps (default 1200, 4x x1), same
  variants and seeds.

**Code:** `MAX_LOCAL_BLOCKS` 96 -> 192, because speed placement gave the
faster ranks more than 96 of 48² blocks.
* Bit-identical results (heat FP32 + q16 + bound vs the D-080 binary).
* Numerics unchanged.

**Other changes:**
* The phase 9 archive now excludes the `ref_*.bin` files (900 MB at 48²);
  the analysis does not read them.
* `scripts/phase9_tables.py` prints X5 / X6 tables.

**Test (WSL):**
* A 48² Navier run with speed placement at 24 ranks completes.
* `x6` dry run (24 steps, 1 seed) gives complete tables.

**Cluster result** (`phase9_fast_results_20261104_212421`; x5/x6 rows added
to `paper/data/phase9/runs.csv`, old x1–x4 rows byte-identical):
* 108 runs, none failed; every run matched the reference's AMR history, and
  the bound held in all 36 runs that tracked it.
* x5, 48²: FP32 is 1.45–1.61× (heat/advdiff) and 1.57–1.75× (NS) faster
  than FP64, less than at 24² (1.67–2.11×).
* The E-cores still do not pay at 48 blocks per rank. At 16 vs 8 per node,
  FP64 runs at 0.64–0.78× and the full system at 0.76–0.98×. So the old
  "too little work per rank" explanation was wrong; the paper now says
  memory bandwidth.
* Speed placement plus q16 at 16 per node is 1.09–1.12× faster than FP32
  alone:
  * NS gains in all 3 seeds;
  * heat and advdiff gain about 1.18× in seeds 1002 and 1003 and nothing in
    seed 1001 (the first run of each set), so the gain is not significant;
  * at 8 per node the placer falls back to an even split (about 1.00×).
* x6, 1200 steps at 16 per node: the speed-ups hold:

  | | 1200 steps | 300 steps |
  |---|---|---|
  | FP32 | 1.85–1.86× | 1.87–2.11× |
  | full | 2.12–2.24× | 2.20–2.38× |
  | elastic | 1.67–1.82× | |

  The longest run takes 154 s. The bound holds but grows to 2.5e2 M0
  (heat) and 1.3e4 M0 (advdiff), while the error is at most 2.7e-5.
* Paper: the scale table gained columns for 48² (8 and 16 per node) and the
  long runs. Also updated: the scale paragraph, the reason in the
  placement paragraph, the threats ("longest run 154 s"), the abstract
  ("four and 16 times larger") and the setup. Still 8 pages.

### D-080 · 2026-11-04 · Navier-Stokes error evidence: error history, amplification, estimate
**Problem:** the bound covers monotone schemes only. For Navier-Stokes the
paper had only the final measured error (reviewer point 4).

**Decision:** three new measurements, and an estimate built from them (not
a guarantee).
* `--series-every K`: every K steps the sampled fields go to
  `<ref-out>.series`, or are compared with `<ref-in>.series` (`SERIES step
  linf l2 rmax`). This gives the history of the end-to-end error, not just
  its final value.
  * `final_fields` reads the FP32 working copy of FP32 blocks, so sampling
    changes nothing in the run.
* `--perturb S:delta[:u]`: at the start of step S, add delta to every
  interior value of an FP64 run. The perturbation is either uniform (`u`) or
  `delta * xi`, where xi is a hash of block, field and cell and so does not
  depend on the decomposition. Compared with the reference, this measures
  how much the scheme amplifies an error of FP32 size.
* `METRIC_SHADOW_LINF_MAX` / `_REL`: the largest one-step FP32 error that
  the FP64 shadow steps measure (max-norm, the same state as input).

**Estimate:** E(T) ≈ A* · (FP32 steps) · d, where A* is the largest
amplification measured and d the largest one-step error.

**Test (WSL, 12 ranks):**
* Without the new options the binary is bit-identical to D-078 (Navier
  FP32; heat FP32 + q16 + bound).
* The sampling does not change the run.
* Navier 12², 160 steps:

| run | measured |
|---|---|
| FP32 error | 1.0e-6 at 120 steps, 1.5e-6 at 160, growing about linearly |
| uniform 1e-7 perturbation | stays 1.0e-7 (A ≈ 1) |
| 1e-5 perturbation | exactly 100x (linear) |
| random perturbation | decays |
| one-step error d | 8.9e-8 |
| estimate | 1.4e-5 (about 10x the measured error) |

* Heat 160 steps: perturbation preserved (A = 1, as the theory says); the
  estimate is 1.7e-5 against a measured 4.7e-6, while the guaranteed bound
  is already 1.4 M0 after refinements.

**Campaign:** `phase10_campaign.sh` (ns12: 960 steps, fp32 / full / four
perturbations; ns24: 480 steps; ctl: heat, advdiff with the bound),
16/node, one run per configuration. The seed only picks the carbon window,
so more seeds would not change the numerics.

**Cluster result (phase10_fast_results_20261104_200128, 12 runs, all with the
reference AMR history):**
* Navier FP32: 8.1e-8 after 32 steps, 6.2e-6 after 960 steps (24^2: 3.4e-6
  after 480), growing about linearly.
* Amplification: uniform 1.03 (1.02 from step 480), random 0.71, and 1e-5
  gives the same as 1e-7 (1.000x).
* Estimate A n d: 21-98x above the measured error at every frame. Heat and
  advdiff: 6-19x above, while their guaranteed bound reached 1.4e13 and
  9.4e17 M0 (it held).
* With q16 halos the error is 2.7e-5, 5.2x below the estimate, which leaves
  the halo error out.
* Paper: new subsection sec:evns with Fig. fid_ns; abstract, System,
  Threats and Conclusion updated. Still 8 pages.

### D-079 · 2026-11-04 · Re-run with the D-078 kernel; AMReX comparison in the paper
**Data:** phase 7 (fast 175817, slow 185500), phase 9 (fast 183956) and AMReX
(fast 184106, slow 185752) re-run with the D-078 binary replace
`paper/data/phase7`, `phase9`, `amrex`; the old sets are kept in
`paper/data/pre_d078/`.
* **Numerics unchanged:** validation logs differ only in wall time; every
  bound held, with the reference AMR history. The phase 7 q16 bound ratio is
  now 189x (was 784x, a pre-D-073 binary), equal to phase 9.
* **Timing changes that changed the text:**
  * FP32 blocks alone, slow network, heat 8/node: 0.97x (was > 1), so "FP32
    faster in every setting" is gone.
  * SL-HLB migration on P-cores: 0.86-1.20x.
  * FP64 throughput from 4 to 8 ranks/node: 1.02-1.08x, and at 16/node
    0.66-0.80x (was "flat", 0.93-1.00).
  * Block cost model: heat 1.16x slower than average-block (was not
    significant).
  * Bound tracking costs 18 % (was 9 %), because the kernel is faster.
* **AMReX (uniform 3072^2 heat, 3 trials, paired by trial), relative to
  AMReX FP64:**

| | normal 4 | normal 8 | normal 16 | slow 4 | slow 8 | slow 16 |
|---|---|---|---|---|---|---|
| AMReX FP32 | 4.03 | 4.52 | 3.37 | 1.94 | 1.92 | 1.94 |
| ours FP64 | 1.06 | 0.90 | 0.70 | 1.18 | 1.06 | 0.69 |
| ours FP32 | 1.98 | 1.56 | 1.24 | 1.15 | 1.06 | 0.69 |
| ours full | 2.13 | 1.91 | 1.41 | 2.31 | 1.91 | 0.93 |

  * AMReX FP32 beats ours on the normal network: its FP32 working set fits
    in L3, and our FP32 blocks keep the FP64 field plus the shadow step.
  * Ours (q16) beats AMReX FP32 on the slow network at 4 and 8 per node.

**Paper:**
* new subsection `sec:amrex` with `tab:amrex`, built from the `Amx*` macros
  in `make_fidelity_figures.py`;
* AMReX cited in the abstract, introduction, related work and threats
  (zhang2019, checked against the JOSS page);
* the bound paragraphs merged, since both phases now use the same bound;
* the scaling, migration, overheads and "which knob" texts revised.

The build is 8 pages: page 8 holds references 17-30.

### D-078 · 2026-11-04 · Kernel buffer swap and vectorised AMR indicator; campaigns re-run
**Decision:**
* **Buffer swap:** the scalar kernels (heat, advdiff) write their result
  straight into a second buffer in the block's own layout. `PART_NOPUT` plus
  `solver_commit_swap()` then make that buffer the block's field (FP32
  blocks: the FP32 working copy) and hand the old one back as the next
  scratch. Before, the kernel wrote to a scratch buffer per block that was
  copied back (`put_d` / `put_f`).
  * The ghost ring is copied over, so every reader sees exactly the old data.
  * Navier–Stokes keeps the copy.
* **Indicator:** the AMR indicator and the field maximum of the bound are
  branch-free and vectorised: the same maxima, in another order.
* **Uniform grid:** with `--max-level 0` (and no bound), the indicator is
  skipped.
* **Switch:** `SLHLB_NOSWAP=1` restores the copy.
* **Guards:** the campaign scripts refuse a binary without D-078.

**Why (D-077):** on the cluster, our FP64 ran at 0.43–0.52× the throughput of
AMReX on the same problem.
* The kernel (1.76 s per rank) was slower than AMReX's whole run (1.33 s).
* The indicator sweep took another 0.4 s.

**Check (WSL, 4 ranks, 8², 40 steps, 10 configurations):** final fields,
AMR hash, bound, tolerance metrics, FP32 steps and heat total are
bit-identical to the phase 9 binary, with swap and with `SLHLB_NOSWAP=1`.
* The configurations: heat FP64, full + bound, elastic, tolerance; advdiff
  FP64, FP32 + q16 + bound; migration engine; diffusion; Navier FP32;
  uniform grid.
* Only the halo bytes of the migrating runs differ, because their migration
  counts follow measured timings.
* Runs are 1.4–2.1× faster.

**Uniform 3072², 12 ranks (WSL):**

| | before (Gcell/s) | after (Gcell/s) | AMReX (Gcell/s) |
|---|---|---|---|
| FP64 | 0.80 | 1.59–1.66 | 1.81 |
| FP32 | 1.25 | 2.05–2.29 | 3.67 |

* So FP64 is now 0.9× AMReX.
* FP32 is left with the FP64 shadow step every 16 steps (our measured local
  error) and the conversions of the ghost ring.

**Consequence:** every measured number of phases 7 and 9 and of the AMReX
comparison comes from the old kernel, so all three campaigns are re-run
with this binary, into fresh result folders.

### D-077 · 2026-11-04 · AMReX baseline: same heat problem in an established framework
**Decision:**
* `amrex_bench/heat/main.cpp` implements the same FTCS kernel the idiomatic
  AMReX way (MultiFab, ParallelFor, FillBoundary; boxes on a space-filling
  curve).
* It is built with AMReX 26.10 by GNU make, in FP64 and in FP32
  (`PRECISION=FLOAT`). In AMReX, FP32 is the whole program, fixed at compile
  time.
* `amrex_setup.sh` builds it on the master and copies it to the workers.
* `amrex_campaign.sh <regime>` runs it against `slhlb_sim --max-level 0`
  (uniform grid), both on 3072² cells in 128² boxes at 4, 8 and 16 ranks per
  node.
* Variants: amrex-fp64, amrex-fp32, slhlb-fp64, slhlb-fp32, slhlb-full.

**Why:** a reviewer will ask whether our FP64 baseline is competitive with an
established framework.

**WSL test** (12 ranks oversubscribed, 3072², 100 steps):

| code | FP64 Gcell/s | FP32 Gcell/s | FP32 gain |
|---|---|---|---|
| AMReX | 1.90 | 3.33 | 1.75× |
| slhlb_sim | 0.80–0.85 | 1.25 | 1.47× |

* So AMReX is about 2.2× faster per cell in FP64.
* The FP32 gain is a property of the kernel, not of a slow baseline: it is
  at least as large in AMReX.
* **Where our time goes** (RANKTAB):
  * The kernel writes into a scratch buffer that `put_d` / `put_f` then copy
    back into the block, which doubles the memory traffic of a memory-bound
    kernel. AMReX swaps two MultiFabs instead.
  * The AMR indicator sweep runs every step even with `--max-level 0`
    (about 15 % of the loop).
* Not changed yet: changing the kernel would change every measured baseline
  of phases 7 and 9.

### D-076 · 2026-11-04 · Phase 9 results; x3b: tolerance without q16
**Cluster results (phase9_fast_results_20261104_153216, includes the 14:51 run):**
* **x3 missed every eps <= 1e-3 even with 0 % FP32:** the variants used q16
  halos, which the controller does not switch. q16 alone puts a floor on the
  bound (heat 24², 300 steps: 1.46e-3 · M0 with no FP32 step at all; the
  all-FP32 + q16 bound is 2.35e-3). eps = 1e-2 was met 3/3 (FP32 share
  83 % heat, 45 % advdiff; 1.39× and 1.16×).
* **New experiment x3b:** the same runs without q16 (FP32 + speed placement),
  eps 1e-2, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, so the tolerance governs the only
  rounding source it controls.
* **The bound grows exponentially with refinements:** weak-scaling 12²,
  300 steps (52 blocks refined) ends at 3.2 · M0 for advdiff and 0.18 for
  heat, which is vacuous; 24² gives 4e-3 and 2e-3. It is identical at 4, 8
  and 16 ranks per node (it does not depend on the decomposition), and it
  held in every run.
* **Scaling:** throughput is flat from 4 to 16 ranks per node (strong,
  24²: heat FP64 1671 → 1558 Mcell/s), so the nodes saturate at 4 ranks.
  The FP32 speed-up grows with ranks (heat 1.56× → 1.81×), consistent
  with a memory-bound kernel.

**x3b result (phase9_fast_results_20261104_160533, 410 runs in all):** all
36 certified runs met eps from 1e-2 to 1e-6.
* FP32 share: heat 65 / 43 / 25 / 13 / 2 / 0 %; advdiff 56 / 29 / 18 / 9 / 1 / 0 %.
* Speed-up: heat 1.37× at 1e-2 and 1.22× at 1e-3.
* The controller is conservative at loose eps. At 1e-2, heat ends at
  7.1e-4 · M0, although all-FP32 would end at 1.6e-3, because it
  extrapolates the amplification seen so far.

**Paper:** the data is in `paper/data/phase9/`. `make_fidelity_figures.py`
adds `fid_tab_tol`, `fid_tab_scale`, advdiff in `fid_bound` and the phase 9
macros. New sections: certified operation (system and evaluation), larger
domain and scaling, and the bound's exponential growth as a limitation.
7 pages.

### D-075 · 2026-11-04 · Phase 9: extension campaigns (scale, certified operation, advdiff)
**Decision:** `phase9_campaign.sh <regime> <exps> [seeds] [steps]` on the
same 3 nodes, tables by `scripts/phase9_tables.py` (paired statistics of
`phase7_tables.py`, throughput = cell updates / wall time).

**Experiments:**
* **x1, strong scaling:** 24 × 24 blocks (4× the phase 7 domain), 300 steps,
  heat / advdiff / Navier at 4, 8 and 16 ranks per node.
* **x2, weak scaling:** about 12 blocks per rank (12², 17², 24²).
* **x1 / x2 variants:**
  * `fp64`;
  * `fp32`: static FP32 everywhere, no bound, the plain mixed-precision
    baseline;
  * `full`: FP32 + speed placement + q16;
  * `full-elastic`: carbon bands fp64/fp32/fp32, plus the bound for the
    scalar workloads.
* **x3, certified operation (D-074):** heat and advdiff, 24², 16/node: fp64,
  full + bound, and full + `--tolerance` at 1e-2 to 1e-5.
* **x4:** advdiff main comparison and bound check at the phase 7
  configuration (12², 120 steps, 5 seeds); heat bound re-run with D-073.
* **val:** advdiff grid convergence 64² to 512², heat, Ghia.

**Why:** the review of the draft named three weaknesses: very short runs
(1–3 s), one guaranteed workload, no comparison with plain static FP32. No
more machines are available, so scale comes from the domain and the run
length.

### D-074 · 2026-11-04 · Certified operation: `--tolerance eps`
**Decision:** a tolerance switch on the guaranteed bound, relative to M0.

**What the trace showed** (`SLHLB_BOUND_TRACE=1`):
* Every refinement can double the bound. The minmod prolongation is
  1-Lipschitz, so a child carries B + ¼ · 2 · (B + B_nbr); this is a real
  worst case, not slack.
* On 8², 120 steps (WSL) the bound is amplified about e^8 ≈ 3,000× over
  the run by refinements alone. One FP32 step at step 0 followed by pure
  FP64 already ends at 3.6e-3.

So FP32 rounding made early costs the most, and **the error budget is best
spent late**.

**Controller:**
* The run starts in FP64.
* After every step it projects the end bound if FP32 ran from now on:
  P = (B + steps_left · d32) · exp(g · steps_left) · headroom.
  * d32 is the largest per-step growth FP32 can cause: the bound's own
    local terms, guaranteed.
  * g is the observed log-amplification by refinements per step,
    Σ log(max B after / before) / max(steps, 8): a forecast.
* P < 0.8 ε allows FP32 again; P ≥ ε sends every block back to FP64.
* The fidelity knobs cannot override it (`apply_fidelity` is forced to FP64
  while it is off).

The bound remains a guarantee. Whether the end bound met ε depends on
refinements not yet made, so it is measured and reported:
`METRIC_TOL_MET`, `TOL_BOUND_REL_M0`, `TOL_FP32_ON_STEP`, `TOL_SWITCHES`.

**WSL** (heat, 8², 120 steps, 4 ranks): ε = 1e-2 … 3e-5 were all met, with
an FP32 share of 50 / 38 / 26 / 18 / 9 % of block-steps. A first version
with a fixed headroom 2 and FP32 from the start missed every ε ≤ 1e-3; it
was replaced.

### D-073 · 2026-11-04 · Bound generalised to monotone explicit schemes; heat γ corrected; per-face q16 error
**Decision:**
* **Bound table:** 8 doubles per block:
  * fp32 flag;
  * γ;
  * refined;
  * pending conversions;
  * M;
  * ghost weight w_g;
  * not-monotone flag;
  * largest compressed-ghost error actually received.
* **Per-block constants** from `bound_scheme()`:
  * The recursion only needs a monotone explicit scheme (weights ≥ 0,
    sum 1, hence max-norm non-expansive) plus its rounding weight γ and the
    total weight of ghost cells in an edge or corner cell.
  * Heat: γ = 1 + 35r, w_g = 2r, valid for r ≤ ¼.
  * Upwind advection–diffusion (D-072): γ = 3 + 59r + 11cx + 9cy,
    w_g = 2r + cx + cy, valid for 4r + cx + cy ≤ 1.
  * Navier–Stokes: accounting only.
* **Correction:** heat's γ was 1 + 34r. A corner cell reads two rounded
  ghost values (2r u M), and only r was counted. The bound grows about 2 %
  (WSL); the 30/30 "holds" of phase 7 had 82× margin.
* **Compressed halos:** the receiver now records each run's actual error:
  * q16: half a step plus the rounding of lo + c·step plus the zero snap;
  * fp32: one rounding of the decoded maximum, plus the snap.

  The bound adds w_g × that error instead of the worst case u·M. The q16
  bound becomes 12× tighter (WSL heat 8², 30 steps: 1.6e-3 → 1.3e-4, almost
  the bound without compression).

**Check (WSL):** heat and Navier fields, AMR hash and halo bytes are
bit-identical with the previous binary in 5 configurations; only the bound
lines change.

### D-072 · 2026-11-04 · Second guaranteed workload: advection–diffusion (upwind)
**Decision:** `--workload advdiff`:
* **Equation:** dT/dt + a·∇T = κ ΔT, with a = (1, 0.5) and κ = 5e-4.
* **Scheme:** explicit first-order upwind:
  T' = T + r ΔT − cx (T − T_W) − cy (T − T_S).
* **Time step:** 4r + cx + cy = 0.8 on the finest blocks.
* **Boundaries:** the same zero-flux ghosts as heat (outflow east / north).
* **Reused from heat:** init, perturbation events, AMR indicator and
  threshold, FP32 working copy, overlap.

`--validate advdiff` compares with the exact advected, diffused Gaussian.
WSL, 4 ranks: L2 error 0.268 / 0.164 / 0.096 / 0.055 at 64² … 512²,
ratios 1.64 → 1.75, approaching first order (upwind numerical diffusion
~|a| dx / 2).

**Why:** a second workload covered by the theorem, so the guarantee is a
property of the scheme class, not of one equation.

### D-071 · 2026-11-04 · Phase 8: paper draft "Fidelity as a Resource"
**Decision:** a new paper `paper/fidelity_paper.tex` (IEEEtran conference;
the earlier `slhlb_paper.tex` stays as it was). Every number, table and
figure is generated by `scripts/make_fidelity_figures.py` from the measured
data in `paper/data/`:
* `phase7/` — campaigns, D-070;
* `phase0/bench.csv` — P/E kernel benchmark, D-059, header repaired;
* `anomaly/` — denormal diagnosis, D-069.

The script writes `generated/fid_numbers.tex` (macros),
`generated/fid_tab_{e1,carbon,cores}.tex` and `figures/fid_{e1,bound,carbon,denormal}.pdf`.

**Structure:**
* **Contributions:** per-block precision, the guaranteed heat bound
  (theorem with proof sketch), carbon-elastic fidelity, speed-weighted
  placement, error-bounded halo compression.
* **Evaluation:** main comparison (both regimes), bound, carbon vs accuracy.
* **"What did not work":** online knob choice D-062–D-064, migration on
  memory-bound nodes D-061, denormals D-069.
* **Threats to validity.**

5 pages; builds with MiKTeX `pdflatex` (twice), no undefined references.
**Update (author: IEEE conference, 6 pages):** expanded to exactly 6 pages:
* a TikZ system figure (one step, plus start-up);
* the local rounding term of the bound derived step by step (eqs. 2–4);
* a generated overheads table (`fid_tab_e4.tex`) with an Overheads
  subsection;
* a "Which Knob When" section of rules from the measurements;
* code size macro `SrcLines`.

Corrected while checking: coarsening's errors are 10³–10⁵ × FP32's (E3).

**Open before submission:**
* Verify every bibliography entry marked VERIFY.
* Confirm authors, affiliations and the citation of the earlier CONECCT
  paper.
* Choose the venue and its page limit.
* Acknowledgements.

### D-070 · 2026-11-04 · Phase 7: the paper's campaigns
**Author's decision:** proceed with the plan; keep diffusion and the
SL-HLB migration engine as comparisons.
**Design:** one code version, FTZ on (D-069), fixed domain of 12 × 12
blocks (the same problem at 8 and 16 ranks per node: strong scaling; the
default domain grows with the rank count, D-067), 5 seeds (1001–1005, one
carbon window each), 120 steps; every run is compared with an FP64
reference of the same regime (end-to-end error, AMR hash).
* **E1** main comparison, both network regimes, heat and Navier, 8 and 16
  per node: fp64, diffusion, slhlb-mig, fp32, fp32-speed, full (+ q16
  halos), full-elastic (fp64 / fp32 / fp32 by carbon band; heat with the
  bound).
* **E2** error bound, heat: FP32, elastic, FP32 + q16, 8 and 16 per node.
* **E3** carbon vs accuracy, 16 per node with speed placement: the six
  policies of D-066.
* **E4** overheads and ablations, 16 per node, 3 seeds: FTZ off / on, bound
  off / on, legacy / block plan model, calibration time.
* **val** heat and Ghia validation.

`phase7_campaign.sh <regime> <experiments>` appends to
`results/phase7_<regime>/runs.csv`, so sittings can be split.
`scripts/phase7_tables.py` builds every table: mean ± 95 % t interval;
ratios paired by seed, with * when the 95 % interval of the mean log-ratio
excludes 0. It writes CSV and booktabs LaTeX into `tables/`, so the paper's
numbers are generated, not typed. New metric `METRIC_CALIBRATION_S`
(start-up cost of `--placement speed`).
**Cluster results (2026-11-04, `phase7_fast_results_20261104_123503` 254 runs,
`phase7_slow_results_20261104_124903` 140 runs; none failed; measured
75–78 MB/s and 11.1 MB/s; data and generated tables in `paper/data/phase7/`):**

*E1, speed-up / energy paired with fp64 (all marked significant unless
noted):*

| | fast 8/node | fast 16/node | slow 8/node | slow 16/node |
|---|---|---|---|---|
| heat: full | 1.88× / 0.51× | 1.71× / 0.59× | 1.64× / 0.53× | 1.33× / 0.68× |
| heat: fp32 | 1.88× / 0.53× | 1.86× / 0.56× | 1.24× / 0.66× | 1.05× / 0.93× (n.s.) |
| heat: diffusion | 0.77× | 1.00× (n.s.) | **0.12×** | 0.63× |
| heat: slhlb-mig | 1.29× | 0.85× | 1.09× | 0.83× |
| Navier: full | 1.68× / 0.61× | 1.85× / 0.55× | 1.62× / 0.66× | 1.55× / 0.62× |
| Navier: fp32 | 1.69× / 0.62× | 1.65× / 0.60× | 1.30× / 0.81× | 1.30× / 0.73× |
| Navier: diffusion | 0.74× (n.s.) | 1.04× (n.s.) | **0.13×** | 0.97× |
| Navier: slhlb-mig | 1.14× | 1.03× (n.s.) | 1.04× | 0.94× |

End-to-end errors: 1.1–3.7e-6 (fp32), 2.1–5.0e-6 (full).
* Full system (FP32 + speed placement + q16): fastest or tied in every
  setting; on the slow network q16 is what makes FP32 pay.
* Diffusion collapses on the slow network (1,000+ migrations).
* The SL-HLB migration engine helps at 8/node and loses at 16/node
  (memory-bound kernels, D-061).
* Speed placement at 16/node: Navier fp32 1.65× → 1.85×; at 8/node it falls
  back to even (identical to fp32).
* Strong scaling on the same 12 × 12 domain: 16 vs 8 per node does not speed
  this problem up (full 0.96–0.99× fast, 0.65–0.75× slow). With the
  grow-with-ranks domain of D-067 the E-cores added throughput.

*E2:* bound valid, holding and AMR-matched in 30/30 runs; bound / measured
65× (elastic), 82× (FP32), 784× (FP32 + q16).

*E3 (16/node, speed placement), carbon:* heat fp32 0.56×, el-32 0.71×
(n.s.), el-32d 0.94× (n.s.), el-c 0.58× at 1.9e-2, coarse 0.32× at 7.1e-2;
Navier fp32 0.62×, el-32 0.71×, el-32d 0.96× (n.s.), el-c 0.75× at 4.5e-2,
coarse 0.84× at 0.40. Heat bound 5/5 for every fp64 / fp32 policy.

*E4 (3 seeds):* `--bound` +9 % wall (heat 16/node; phase 3 measured
1.6–3.4 %); FTZ on / off 0.97× (n.s.) for whole Navier runs; block / legacy
plan model 1.12× / 0.88× (n.s.); calibration 0.008 s.

*Validation (FTZ):* heat L2 5.70e-4; Ghia u / v RMS 0.00167 / 0.00420, as
before.

### D-069 · 2026-11-04 · 🟡 Denormals flushed in hardware by default (FTZ + DAZ)
**Finding (`anomaly_results_20261104_120925`, Navier, 16/node, normal network,
2 trials):**

| | wall | kernel s | denormals at end |
|---|---|---|---|
| off | 4.06 s | 38.5 | 119,345 |
| off + FTZ | 4.00 s | 29.3 | 0 |
| q16 | 5.86 s | 40.7 | 137,090 |
| q16 + FTZ | 3.98 s | 28.9 | 0 |
| q16 without snap | 5.90 s | 40.8 | 137,090 |
| FP32 halos | 4.32 s | 38.4 | 123,920 |

* The D-068 anomaly is caused by denormals: with FTZ, q16 is as fast as no
  compression.
* Navier produces denormals itself: the cavity's far-field velocities decay
  exponentially. Interior denormals summed over block maxima: 169k
  uncompressed, 213k with q16 (+26 %), ghosts 9.2k vs 14.3k.
* Kernels on denormals are very slow on the E-cores: rank 29 runs at 311
  ns/cell without FTZ and 70 with FTZ (4.4×). q16 moves denormals onto blocks
  on the critical path (rank 26: 58 → 111 ns/cell).
* The zero snap of D-068 made no difference: identical counts and times
  with and without it.
* FTZ cuts the uncompressed kernel time by 24 % (38.5 → 29.3 s); the wall
  time only by 2 %, because the critical path is elsewhere at this size.

**Decision:** MXCSR FTZ + DAZ at start-up by default, the usual HPC setting;
`SLHLB_FTZ=0` restores IEEE gradual underflow, the behaviour of all runs
before D-069. Heat bound: a flushed input or result is off by less than the
smallest normal number, so every substep adds (1 + 34 r) · 17 · 2⁻¹²⁶ (FP32
blocks) or 2 · 2⁻¹⁰²² (FP64), negligible against u M. Heat has no denormals
(T ≥ 10): same error and bound with and without FTZ (WSL); heat and Ghia
validations unchanged. The zero snap stays (harmless).
**Consequence:** Navier results from phases 1–6 were measured with gradual
underflow, where the E-cores lose time on denormals; with FTZ the FP64
baseline is faster, so gains relative to it can shrink. The phase 7
campaigns run with FTZ throughout.

### D-068 · 2026-11-04 · 🟡 Phase 6: error-bounded halo compression between nodes
**Author's decision:** do phase 6 before the campaigns.
**Decision:** `--halo-compress fp32|q16` (default off). It applies only to
aggregated halo messages between ranks on different nodes; inside a node,
shared memory makes compression pure CPU cost.
* **fp32:** values sent as floats, half the bytes, error ≤ 2⁻²⁴ |v|.
* **q16:** per (face, field) run the minimum and maximum, then every value as
  a 16-bit step; about a quarter of the bytes plus 16 B per run; error ≤
  (max − min) / 131070.

Both sides know whether a message is compressed from the node table, so the
receive size is computed the same way; it is received as MPI_BYTE and
decoded before the ghosts are set.

**Heat bound:** a block with a face neighbour on another node gets an extra
local error of 2r × (ghost error) per substep: u M_b for fp32, 2 M_b / 131070
for q16. The ghost enters an edge cell with weight r, a corner cell with 2r.
Metrics `METRIC_HALO_BYTES` (actually sent), `METRIC_HALO_RAW_BYTES` (the
compressed messages uncompressed) and `METRIC_HALO_COMPRESS_ERRMAX`. Test
hook `SLHLB_HALO_ALL=1` compresses intra-node messages too (never on the
cluster).

**WSL (8 ranks, every message compressed through the hook, 120 steps):**

| heat | halo bytes | end-to-end error | bound |
|---|---|---|---|
| off | 28.7 MB | 0 | 6.9e-12 |
| fp32 | 14.4 MB | 9.3e-10 | 8.5e-5, holds |
| q16 | 7.3 MB | 1.9e-6 | 2.2e-2, holds |
| q16 + FP32 blocks | 7.3 MB | 1.9e-6 | 2.4e-2, holds |

Largest compression error per value: 1.5e-5 (fp32), 3.7e-3 (q16), with |T|
up to 1,300. Navier: 90.1 → 45.1 / 23.4 MB, end-to-end error 7.0e-10 /
4.9e-6. No time gain in WSL: all messages stay in shared memory.

**Cluster check:** `phase6_check.sh fast` and, after `network_regime.sh slow`
on the master, `phase6_check.sh slow` (5 variants: FP64 with off / fp32 / q16
halos, the best configuration (FP32 blocks + speed placement) with off / q16;
heat and Navier at 8 and 16 per node).
**Cluster results (2026-11-04, `phase6_fast_results_20261104_114541`,
`phase6_slow_results_20261104_115128`; measured 86.1 MB/s / 65 µs and 11.1 MB/s
/ 217 µs; 3 seeds, 120 steps):** speed-up over FP64 without compression, same
regime and ranks per node:

| | fast | slow |
|---|---|---|
| heat 8/node, FP32 / q16 halos | 1.01× / 1.02× | **1.36× / 1.48×** |
| heat 16/node, FP32 / q16 halos | 1.00× / 1.00× | 1.01× / 1.01× |
| Navier 8/node, FP32 / q16 halos | 1.00× / 1.00× | **1.47× / 1.46×** |
| Navier 16/node, FP32 / q16 halos | 0.93× / **0.63×** | 0.93× / **0.62×** |
| best (FP32 blocks + speed), without / with q16: heat 8 | 1.45× / **1.64×** | 1.00× / **1.59×** |
| heat 16 | 1.99× / 1.88× | 1.03× / **1.31×** |
| Navier 8 | 1.65× / 1.65× | 1.00× / **2.23×** |
| Navier 16 | 2.02× / 1.92× | 1.22× / **1.58×** |

* **Slow network:** compression is what makes the other techniques pay. FP32
  blocks alone gain nothing there (the network is the bottleneck: best-off
  1.00×), while best + q16 reaches 1.31–2.23×. Fast network: compression
  alone gains nothing; the halos are not the bottleneck at 86 MB/s.
* Only the messages between nodes are compressed, and they are a minority of
  the halo bytes (heat 8/node 33 of 77 MB, Navier 16/node 71 of 504 MB:
  Hilbert locality), which limits the gain at 16 per node.
* **Errors:** largest compression error per value within the limits (FP32
  3e-5, q16 4.3e-3 for heat with |T| up to 1,300; Navier 3e-8 / 7e-6). Heat
  end-to-end 3.9e-9 (FP32 halos) and 7e-6 (q16); the heat bound valid and
  holding in every run (60/60 heat runs, both regimes).

**Open anomaly:** q16 alone, with FP64 blocks, Navier at 16/node, makes the
run slower in both regimes (0.62–0.63×). Same cell updates and AMR hash as
uncompressed (not more work). Two E-core ranks of worker 1 (26, 27) run
their kernels about 2× slower per cell (65 → 117–144 and 74 → 96–113 ns/cell);
the other ranks are unchanged or faster. FP32 halos and q16 with FP32 blocks
do not show it. Suspected denormals, from q16 turning zeros next to tiny
values into lo + 65535·step. WSL does not confirm that: the end-of-run
denormal count is unchanged with q16, and oversubscribed per-rank timing is
too noisy. Added anyway: decoded values below 1e-280 (q16) / 1e-30 (FP32
halos) go out as exact zeros (error term added to the bound), and
`METRIC_DENORMALS_FINAL`. The next cluster run will show whether either
matters. Until then: q16 for heat and with FP32 blocks; FP32 halos for FP64
Navier.
**Diagnosis tools (author: "debug the anomaly first"):** environment
switches for the simulator:
* `SLHLB_FTZ=1`: MXCSR FTZ + DAZ, so the CPU flushes denormals in hardware.
* `SLHLB_HALO_NOSNAP=1`: no zero snap.
* `SLHLB_DENORM_SAMPLE=1`: denormals per block every 8 steps, interior and
  ghosts separately, and per-block kernel ns per cell; `BLOCKTAB` lines at
  the end.

Also `METRIC_FTZ` and `METRIC_HALO_NOSNAP`. `anomaly_check.sh`: Navier,
16/node, six variants (off, off + FTZ, q16, q16 + FTZ, q16 without snap,
FP32 halos), 2 trials. If q16 + FTZ is as fast as off + FTZ, denormals are
the cause.

### D-067 · 2026-11-04 · 🟡 Phase 5: speed-weighted placement for P + E cores
**Problem:** every rank starts with the same number of blocks. At 16 ranks per
node the 8 E-core ranks are 2.8–3.7× slower (D-059), so every step waits for
them, and 16 per node has been slower than 8 per node in every phase. The
migration engine cannot repair it at run time (memory-bound kernels, D-061).
**Decision:** `--placement speed` (default `even`, unchanged). At start-up
every rank times the workload's own kernel on one base-size FP64 block, all
ranks at once, so the node's memory contention is included. Best of 3 rounds
of 10 updates after a warm-up round (`calibrate_speed`). The inverse times
weight the initial Hilbert partition (`domain_create_blocks_w`): rank r owns
the curve positions [nb·W_r, nb·W_{r+1}) with W the cumulative weight share,
at least one block per rank. The partition is still contiguous along the
curve, so locality is kept. Migration and AMR work on top as before. Startup
print `PLACEMENT_WEIGHTS` (speed of each rank relative to the fastest),
`METRIC_PLACEMENT`.
**WSL (8 ranks, upper 4 emulated 3.5× slower, 60 steps):** calibration finds
them (weights 0.20–0.39 against 0.78–1.00). Heat without balancing 1.00 → 0.58 s
(migration-only even 0.59 s); Navier 3.45 → 2.18 s (migration-only 1.68 s,
speed + migration 1.65 s). On one node migration is cheap, so placement and
migration reach similar times; on the cluster placement should avoid moves
between nodes.
**Cluster results (2026-11-04, `phase5_results_20261104_113319`, fast network,
120 steps, 3 seeds):**
* **Calibration:** on the master and worker 2 the P-cores measure 0.99–1.00
  and the E-cores 0.22–0.28. On worker 1 (ranks 16–31) the P-cores measure
  0.78 and the E-cores 0.16–0.18: that node is slower overall, which even
  placement cannot see.
* **Domain sizes differ:** the default domain grows with the rank count
  (9 × 9 blocks at 24 ranks, 12 × 12 at 48), so wall times across rank counts
  compare different problem sizes. The comparison is therefore throughput
  (cell updates / s), as a ratio to 8/node even FP64:

| | heat | Navier |
|---|---|---|
| 8/node even FP32 | 1.53× | 1.68× |
| 16/node even FP64 | 0.70× | 1.14× |
| 16/node speed FP64 | 0.74× | **1.35×** |
| 16/node speed + migration | 0.83× | 1.23× |
| 16/node even FP32 | 1.29× | 1.64× |
| 16/node speed FP32 | 1.50× | **2.31×** |

* **Navier:** the E-cores add throughput, and speed placement adds +18 % on
  top in FP64 and +41 % in FP32. 16/node speed + FP32 is the best
  configuration found: 2.31× the P-only FP64 throughput, at 391 vs 1,013 nJ
  per cell (−61 % energy per cell).
* **Heat:** more ranks still lose (the kernel is cheap and communication
  dominates); speed placement helps +6 % in FP64 and +15 % in FP32 at the same
  rank count. Speed + migration is the best FP64 heat variant at 16/node.
* **8/node** (P-cores only): speed placement cost 7–9 %. The calibration
  spread (slowest 0.82–0.87) is not the simulation's speed spread.
**Fix:** weight only when the cores really differ. If the slowest calibrated
rank is ≥ 0.5 of the fastest, placement falls back to even
(`METRIC_PLACEMENT: speed->even (equal cores)`). On the cluster this applies
at 8/node (0.82–0.87) and not at 16/node (0.15–0.28). `phase5_summary.py`
now reports throughput and nJ per cell across rank counts.
**For strong scaling** (same problem at 8 and 16 per node), fix the domain,
e.g. `--blocks-per-side 12`: to do in the phase 7 campaigns.

### D-066 · 2026-11-04 · 🟡 Phase 4: carbon-elastic fidelity
**Decision:** `--carbon-fidelity K_clean,K_mid,K_dirty`, with each K one of
fp64, fp32 or coarse. The fidelity of the whole domain follows the grid's
carbon band of the current step (clean < p25 ≤ mid ≤ p75 < dirty of the real
UK trace). The band is computed from the step's own intensity at the start of
the step, before the solve. Every block is brought to the band's knob
(`apply_fidelity`):
* **fp64:** restore.
* **fp32:** FP32 where the block's budget room allows.
* **coarse:** coarse where `coarse_fits` (FP32 reserve, probed error), else
  FP32.

The block tables are re-synced after conversions that change block sizes.
The error budget, shadow checks and demotion of D-063 apply; the load
balancer's own approximation action is off, since fidelity is global. With
only fp64/fp32 the heat bound (D-065) stays valid, so these policies are
carbon-elastic with a guaranteed error. Energy per band
(`METRIC_ENERGY_J_CLEAN/MID/DIRTY`) comes from the RAPL sample of every step;
carbon = that energy × the step's intensity (as before).

**WSL (8 ranks, 120 steps, seed 1001: 45 clean / 66 mid / 6 dirty steps; no
RAPL here, so time and error only):**

| heat | wall | error | heat bound |
|---|---|---|---|
| fp64 | 1.13 s | 0 | — |
| fp32 | 0.69 s | 7.7e-7 | 1.9e-3, valid |
| fp64 clean / fp32 otherwise | 0.91 s | 4.9e-7 | 1.1e-3, valid |
| fp32 only when dirty | 1.14 s | 6.5e-8 | |
| fp32, coarse when dirty | 0.75 s | 3.3e-3 | |
| coarse always | 0.20 s | 4.5e-2 | |

Navier: fp64 3.02 s, fp32 2.59 s / 9.4e-7, coarse always 2.90 s / 0.40.

**Coarse as global fidelity is a lower-resolution run:** coarse blocks keep
their AMR level, so a domain coarsened from step 0 never refines, and the
error checks (one level finer) do not see that. Static coarse is kept only as
the far end of the curve.

**Bug found while testing:** coarsening at the step start changed block sizes
before the tables were synced → `MPI_ERR_TRUNCATE` in the halo exchange;
fixed by `domain_sync_tables` after the conversions when a band uses coarse.

**Cluster results (2026-11-04, `phase4_results_20261104_111736`, fast network,
120 steps, RAPL on all 3 nodes in 72/72 runs; seeds 1001 / 1002 / 1003 =
45 / 5 / 94 clean steps and 6 / 43 / 11 dirty, mean 172 / 216 / 134
gCO2/kWh):** carbon as a ratio to fp64 on the same seed, mean of 3 seeds,
with the end-to-end max-norm error and, for heat, the guaranteed bound:

| policy (clean/mid/dirty) | heat 8 | heat 16 | Navier 8 | Navier 16 |
|---|---|---|---|---|
| fp64 always | 1.000 | 1.000 | 1.000 | 1.000 |
| fp64 / fp64 / fp32 | 0.973 · 6.5e-7 (bound 8.2e-5) | 0.935 · 7.4e-7 (3.9e-5) | 0.904 · 2.3e-7 | 0.907 · 2.3e-7 |
| fp64 / fp32 / fp32 | 0.777 · 2.0e-6 (1.3e-3) | 0.710 · 2.3e-6 (1.6e-4) | 0.737 · 7.2e-7 | 0.784 · 7.3e-7 |
| fp32 always | 0.671 · 3.1e-6 (2.6e-3) | 0.537 · 3.7e-6 (3.1e-4) | 0.600 · 1.1e-6 | 0.671 · 1.1e-6 |
| fp32 / fp32 / coarse | 0.716 · 1.5e-2 | 0.598 · 1.5e-2 | 0.672 · 5.0e-2 | 0.685 · 5.0e-2 |
| coarse always | 0.292 · 7.1e-2 | 0.254 · 7.1e-2 | 0.880 · 0.40 | 0.940 · 0.40 |

* The heat bound was valid and held in every fp64/fp32 run (3/3 per policy
  and size).
* FP32 always cuts carbon by 33–46 % at end-to-end errors of 1–4e-6.
* The FP64/FP32 mixes form a monotone curve between FP64 and FP32-always.
* Elastic effect: the carbon saving exceeds the energy saving in 11 of 12
  seed × size cases of fp64/fp32/fp32. Mean energy / carbon: heat 8
  0.814 / 0.777, heat 16 0.748 / 0.710, Navier 8 0.766 / 0.737, Navier 16
  0.800 / 0.784. Energy is spent at FP64 when the grid is clean and saved
  when it is dirty.
* Seed 1003 (94 clean steps): fp64/fp32/fp32 stays close to fp64 (energy
  0.85–0.98), as it should.
* Energy follows time for heat; for Navier at 16/node energy drops more than
  time (FP32 0.667 energy vs 0.740 time).
* The small policy differences are within run-to-run noise: per-seed ratios
  vary by about ±10 %, e.g. fp64/fp64/fp32 Navier 8 gives 0.85 / 1.00 / 0.89.
  With 3 seeds, the ±3–10 % of FP32-only-when-dirty is not significant; the
  20–46 % of the other policies is.
* Mixing in coarse is worse than FP32 always on both carbon and error.
  Coarse always is a lower-resolution run: heat −71 % carbon at 7e-2;
  Navier saves little at 0.40.

**Reading for the paper:** FP32 alone gives most of the carbon saving at
~1e-6 error. Elastic fidelity buys a tighter *guaranteed* bound at a carbon
price: heat 16 bound 3.1e-4 (fp32 always) → 1.6e-4 (fp64 when clean) →
3.9e-5 (FP32 only when dirty) for carbon 0.54 → 0.71 → 0.94, and it targets
the saving at high-carbon hours (carbon saving > energy saving).

### D-065 · 2026-11-02 · 🟡 Phase 3: FP32 default knob; guaranteed error bound for heat
**Author's decision:** FP32 becomes the default approximation knob
(`--approx-kind` default `fp32`, was `coarse`; `coarse` and `auto` stay as
options); go on to phase 3.
**Theorem (heat, FP32 blocks, max norm, against the FP64 run with the same
AMR history):**
* FTCS with r = κ dt / dx² ≤ 1/4 (here r ≤ 0.2) is a convex combination of a
  cell and its 4 neighbours; halo copy, averaging (coarser receiver),
  replication (finer receiver) and the zero-flux walls are convex too. So a
  substep cannot increase the max-norm difference of two runs; injected
  perturbations are identical in both runs and cancel.
* Per substep only the block's edge cells see a face neighbour (weight r,
  corners 2r): B_b ← B_b + 2r · max(0, B_nbr − B_b) + δ_b.
* Local rounding of an FP32 block, from the kernel's operation order, unit
  roundoff u = 2⁻²⁴, inputs bounded by M_b: δ_b ≤ (1 + 34 r) u M_b. That is
  17 u M for the four-term Laplacian sum, 8 u M each for rounding r and for
  the product, u M for the update, and r u M for the FP32 ghosts. M_b is the
  max |T| at the step start over the 5 × 5 blocks around b; by the max
  principle that bounds everything the two substeps can read. FP64 blocks
  contribute 2 (1 + 34 r) u₆₄ M_b (both runs round). Every FP32 conversion
  (entering FP32, resize, perturbation event) adds u M_b once.
* Refinement uses conservative linear prolongation with minmod slopes in x
  and y (offsets ±1/4; minmod is 1-Lipschitz):
  B_b ← 1.5 B_b + 0.5 max(B_b, B_nbr). Averaging on coarsening and on the
  final sampling cannot grow it.
* End-to-end bound = max_b B_b.

**Implementation:** `--bound`: one Allreduce (MAX) per step of a table with,
per block, FP32 during the solve, r of the solve resolution, refined this
step, conversions, and max |field|; every rank updates the replicated per-block
bounds identically. `METRIC_BOUND_ABS`, `METRIC_BOUND_REL` (bound / max |ref|,
the same normalisation as `METRIC_FINAL_LINF_ERR`), `METRIC_BOUND_HOLDS`, and
`METRIC_BOUND_VALID` (heat, no coarse blocks, r ≤ 1/4). `METRIC_AMR_HASH`
checks that a run had the reference's AMR history. `--bound-limit L`: once
the bound reaches L/2 (relative to the initial max), every FP32 block returns
to FP64 and no new approximation starts. Later refinements can still scale
the bound (up to 1.5× each), so the guard limits the rounding the run adds,
not the end-to-end bound. Navier–Stokes: the same bookkeeping, printed as an
accounting figure only (nonlinear, not max-norm non-expansive); evidence is
empirical.

**WSL (8 ranks, 120 steps, 2 seeds; AMR hash equal to the reference in every
run):**

| | measured max-norm error | bound | ratio |
|---|---|---|---|
| heat, forced FP32 | 2.6e-7–4.1e-7 | 9.6e-4–1.1e-3 | ~3,000× |
| heat, full SL-HLB | 4.2e-8–9.7e-8 | 2.0e-5–1.1e-3 | |

* The bound held in every run.
* Of the looseness, about 1.1e-4 is worst-case rounding accumulation (234
  substeps × 7.8 u, every error assumed to line up); the rest, about 10×, is
  refinement amplification.
* An earlier version used the global max M and full neighbour spreading: the
  bound was 0.3–0.8, valid but useless.
* Guard L = 1e-4 trips at step 49: measured error 4.1e-8 against 2.0e-7
  without the guard, but the final bound is 7.1e-4, because refinements after
  the trip scale it.
* Navier, forced FP32: measured 4.4e-7, accounting 4.4e-2.

**Cluster results (2026-11-02, `phase3_results_20261102_124954`, fast
network, 120 steps, seeds 1001/1002/1004/1005):** heat bound **valid and
holding in 24 of 24 runs**, AMR history equal to the reference in 48 of 48
runs (heat and Navier).

| heat | measured max-norm error | bound | bound / measured |
|---|---|---|---|
| 8/node, forced FP32 | 3.1e-6 | 9.6e-4 | 312× |
| 8/node, full SL-HLB | 2.6e-6 | 3.8e-4 | 152× |
| 16/node, forced FP32 | 3.7e-6 | 2.6e-4 | 70× |
| 16/node, full SL-HLB | 2.6e-6 | 1.4e-4 | 51× |

The bound is much tighter on the cluster (51–312×) than in WSL (~3,000×):
with 24–48 ranks the measured error is ~10× larger (3e-6), while the bound
is similar or smaller.
* **Guard (1e-4):** trips at step 33 (8/node) and 53–55 (16/node); measured
  error 4.3e-7 / 1.4e-6, i.e. 7× / 2.7× lower; the final bound is 6.8e-4 /
  1.7e-4, scaled by later refinements, as expected.
* **Navier:** measured 3.8e-8–3.8e-7 (no guarantee; accounting figure
  3.5e-3–2.9e-2).
* **Overhead of `--bound`:** against the same variants without it (phase 2,
  120 steps), forced FP32 is 16 % slower for heat at 8/node (0.664 vs
  0.571 s), 8 % at 16/node and 3 % for Navier. Heat's kernel is cheap, so
  the extra max |T| pass over all cells and the per-step Allreduce cost about
  as much as a kernel sweep. The guard runs end up slower than the baseline
  (0.86× / 0.98×): after the trip there is nothing left to approximate, but
  the bookkeeping continues.
**Overhead cut (author: "cut overhead first"):** M_b now comes from the AMR
indicator pass of the previous step, in the same sweep
(`solver_indicator_max`), times 1 + 4u for FP32 rounding. The max principle,
averaging and minmod prolongation create no new extrema. A full pass is made
only where that value is missing: the first step, a perturbed block, coarse
blocks (no indicator), and new blocks; the value travels with migrations. With
SL-HLB the bound table rides on the block-table Allreduce (SUM; every entry has
one owner), so no extra collective. WSL, heat forced FP32, 3 trials: bound
6.1e-4–1.1e-3, valid and holding; wall time with `--bound` 1.36–1.53 s vs
1.43–1.69 s without (within noise); baseline + `--bound` (separate reduce)
7e-12 against a measured 0. `phase3_check.sh` gains `apxonly-nobound` to
measure the overhead on the cluster.
**Cluster rerun (2026-11-04, `phase3_results_20261104_105806`, 120 steps,
4 seeds, package deployed with `push_to_cluster.ps1` over Tailscale):** heat
bound valid and holding in 24/24 runs again, AMR history equal in 64/64;
bound / measured 44–510× (forced FP32: 9.7e-4 vs 3.1e-6 at 8/node, 2.6e-4 vs
3.7e-6 at 16/node). Overhead of `--bound`, same runs with and without it:

| | without | with | overhead |
|---|---|---|---|
| heat 8/node | 0.562 ± 0.008 s | 0.581 ± 0.007 s | +3.4 % (was 16 %) |
| heat 16/node | 0.980 ± 0.045 s | 0.995 ± 0.030 s | +1.6 % (was 8 %) |
| Navier 8/node | 2.348 ± 0.064 s | 2.501 ± 0.057 s | +6.5 % |
| Navier 16/node | 4.206 ± 0.258 s | 4.453 ± 0.576 s | +5.9 % |

For Navier `solver_indicator_max` scans all 3 fields with a per-cell
FP32/FP64 test, which does not vectorise; since the bound is only an
accounting figure for Navier, leave `--bound` off there (or split the loop by
type, as `solver_indicator` does, if it is ever needed).

### D-064 · 2026-11-02 · 🟡 Auto picks the knob by measured step time (knob epochs)
**Author's decision:** measure each knob's effect on the real step time
instead of block time (block-level ratios disagree with wall time, D-063).
**Decision:** with `--approx-kind auto` the run after warm-up is cut into
epochs of 8 steps (= the perturbation interval, one event per epoch). Every
epoch uses one knob for all approximated blocks: FP32, or coarse wherever the
block's budget allows (probe error ≤ room after the FP32 reserve), the rest
FP32; at an epoch change each rank converts its approximated blocks
(`convert_to_knob`: coarse → FP32 demotion, FP32 → coarse where it fits).
Score of an epoch: mean of rank 0's measured step time / full-resolution-
equivalent cell updates (fused allgather, identical on all ranks), first 2
steps of the epoch left out. Epochs 0–3 alternate FP32 / coarse; then the knob
with the lower mean score, the other one every 3rd epoch. Within an epoch the
hot rank's item (FP32 on a full block; in a coarse epoch also coarse or FP32 →
coarse) is the one with the largest saving by the fixed effective ratios,
which only rank one rank's blocks against each other. Measured block ratios,
probes, reserve and demotion stay (ratios as metrics only). Metrics:
KNOB_EPOCHS_*, KNOB_SCORE_* (ns per equivalent cell), KNOB_LAST,
KNOB_CONVERSIONS.
**WSL (8 ranks, forced approximation, 60 steps, 2 seeds):** 4 FP32 + 3 coarse
epochs; heat picks FP32 (score 1.25–1.38 vs 1.29–1.79; coarse heat is slower on
the laptop), Navier scores within noise (6.3 vs 6.6). In a 60-step run four of
seven epochs are exploration; the cluster check should use 120 steps.
Navier with budget 1e-4: end-to-end L2 1.1e-4 and 4.5e-3 -- converting several
blocks at once in one epoch change can exceed what the per-block budget
suggests: the budget bounds each block's accumulated per-step error, not the
end-to-end error (phase 3).
**Cluster results (2026-11-02, `phase2_results_20261102_122248`, 120 steps,
4 seeds), forced approximation, speed-up / mean end-to-end L2:**

| | coarse | FP32 | auto | auto b 1e-3 | auto b 1e-4 |
|---|---|---|---|---|---|
| heat 8/node | **1.51×** / 7.4e-3 | 1.31× / 4.4e-7 | 1.25× / 3.7e-3 | 1.24× / 3.2e-3 | 1.23× / 3.0e-4 |
| heat 16/node | **1.67×** / 6.2e-4 | 1.37× / 1.0e-6 | 1.31× / 2.0e-4 | 1.33× / 1.6e-4 | 1.28× / 2.0e-4 |
| Navier 8/node | 1.02× / 2.2e-4 | **1.40×** / 7.7e-8 | 1.23× / 3.0e-3 | 1.11× / 9.8e-4 | 1.15× / 2.2e-3 |
| Navier 16/node | 0.67× / 1.4e-4 | **0.94×** / 1.1e-8 | 0.87× / 3.4e-4 | 0.84× / 3.0e-4 | 0.94× / 1.1e-4 |

Full engine: auto 1.09× / 0.90× / 1.15× / 1.04× against FP32 1.19× / 0.90× /
1.22× / 1.11× (heat 8, heat 16, Navier 8, Navier 16).
* Knob choice: heat picks coarse (right) in 23 of 24 forced runs; Navier picks
  FP32 (right) at 16/node and with budgets 1e-3 / 1e-4, but coarse (wrong) in
  all 4 runs with budget 1e-2 at 8/node: the epoch scores differ by only
  1–8 % there, within the epoch-to-epoch spread.
* Even with the right knob auto is slower than that knob alone, and for heat
  slower than FP32 alone: switching costs more than it gains. Heat 8/node:
  148 block conversions per run (each a resize plus a full-resolution first
  step); shadow time 0.71 s, as much as coarse-only (0.65 s), for a smaller
  compute saving (1.12 s vs 0.90 s coarse-only, 1.31 s FP32-only). The four
  exploration epochs and a re-check every third epoch keep blocks moving.
* The budget does not bound the end-to-end error: Navier 8/node b 1e-4 gives
  2.2e-3 (max 2.9e-3), heat 8/node b 1e-2 gives 3.7e-3.
**Conclusion:** across four rounds (D-062–D-064) no variant of dynamic knob
choice beat the best single knob on this cluster; the obstacles are the cost
of switching a block between knobs, noisy step-time scores at epoch scale and
the memory-bound kernels (D-061). FP32 alone is the robust knob: 1.31–1.40×
forced (P-cores) at 1e-8–1e-6 error, never worse than coarse for Navier.
Author's call: keep FP32 as the default knob and go to phase 3, or try a
one-time choice (explore, then fix the knob for the rest of the run, no
re-checks).

### D-063 · 2026-11-02 · 🟡 Auto: measured cost ratios and coarse probes
**Decision (author: "add both"), fixes the two input problems of D-062:**
* **Measured effective ratios:** every approximated block-step gives a sample
  (kernel time + shadow/probe time) / FP64 full cost before approximating
  (`Block.cost_full`, rescaled on AMR, carried on migration); per-kind means
  over all ranks (fused allgather, 4 more doubles, EXT 21) replace the
  constants 0.50 / 0.61 once a kind has 8 samples. Upgrade saving = full cost
  × (r32 − rc); a knob that is not cheaper is not a candidate.
* **Coarse probe on FP32 blocks:** with each FP64 shadow step of an FP32 block
  (first step, then every 16) the same FP64 state is restricted to n/2
  (interior 2×2 averages, face ghosts pairwise averages) and stepped once;
  its error against the FP64 reference (same measure as the coarse shadow
  error) becomes the block's `err_probe` and a coarse sample for the global
  mean. Upgrades use the block's own probed error, so no prior is needed and
  the budget decides per block.
**WSL (8 ranks, forced approximation, auto, 2 seeds):** 4–48 probes per run;
upgrades go to blocks whose probed coarse error fits the room. Navier
end-to-end error now follows the budget: 1e-2 → 4.4e-4 / 5.5e-4, 1e-3 →
2.2e-4 / 2.3e-4, 1e-4 → 1.1e-4 / 1.8e-4 (before: 1e-3 and 1e-4 = FP32 only).
Heat 1e-2 → 3.0e-4 / 3.3e-4, 1e-3 → 2.6e-4 / 3.5e-4, 1e-4 → 1.7e-4 / 5.1e-4
(not monotone). Measured ratios are noisy on the laptop (FP32 0.52–1.1,
coarse 0.37–1.24) and miss costs outside the block (halo resampling between
resolutions, resizing): for heat they rate coarse cheaper than FP32 while
coarse runs are slower in wall time here (0.55 s vs 0.47 s).
**Cluster run (2026-11-02, `phase2_results_20261102_113722`, 4 seeds),
speed-up / end-to-end L2, forced approximation:**
heat 8/node coarse 1.56× / 3.5e-3, FP32 1.17× / 2.5e-7, auto 1.21× / 3.8e-4
(b 1e-3: 1.17× / 2.9e-4, b 1e-4: 1.19× / 4.0e-4); heat 16/node coarse 1.61×,
FP32 1.29×, auto 1.32× / 1.8e-4; Navier 8/node coarse 1.05×, FP32 1.38× /
2.2e-8, auto 1.11× / 3.3e-3 (b 1e-3: 1.11× / 2.6e-4, b 1e-4: 1.20× / 1.7e-4);
Navier 16/node coarse 0.89×, FP32 1.09×, auto 1.01× / 5.3e-4. Full engine:
auto 1.08–1.15× (8/node), 0.90× / 1.08× (16/node), errors 1e-8–8e-5. The
budget sweep now differs from FP32-only and the Navier error falls with the
budget (3.3e-3 → 2.6e-4 → 1.7e-4), but auto is still not faster than the
best single knob.
**Per-rank timers explain why:** (1) a Navier block upgraded to coarse
spends its whole budget in ~8 steps (~1.3e-3 per step) and the budget rule
then returns it to FP64 for the rest of the run, so it loses FP32's saving
too; (2) the measured saving omits the AMR indicator, which coarse blocks skip
and FP32 blocks do not (heat, 8/node, summed over ranks: compute + AMR 0.47 s
coarse vs 1.01 s FP32, while the block-level ratios rated them about equal).
**Fix 2 (D-063b):** coarsening may only spend the budget beyond an FP32 reserve
(expected FP32 error × steps left); a coarse block whose next step would eat
into the reserve, or that hits the hard error limit, goes back to FP32, not to
FP64 (`demote_to_fp32`, probe cleared). The AMR indicator is timed per block;
its time enters the full cost and the effective-ratio samples. WSL: 2–12
demotions per run; errors within the budget.
**Cluster run 3 (2026-11-02, `phase2_results_20261102_120036`, fix 2, 4 seeds),
forced approximation, speed-up / end-to-end L2:** heat 8/node coarse 1.55× /
3.3e-3, FP32 1.16× / 2.5e-7, auto 1.22× / 2.7e-4 (b 1e-3 1.23× / 3.5e-4, b 1e-4
1.19× / 3.0e-4); heat 16/node coarse 1.61×, FP32 1.28×, auto 1.31× / 1.8e-4;
Navier 8/node coarse 1.04×, FP32 1.37× / 2.2e-8, auto 1.24× / 3.3e-3 (b 1e-3
1.07× / 2.6e-4, b 1e-4 1.12× / 1.0e-4); Navier 16/node coarse 0.87×, FP32
1.11×, auto 1.13× / 6.1e-4 (b 1e-3 1.05×, b 1e-4 1.06×). Full engine 1.07–1.18×
(8/node), 0.89× heat / 1.07× Navier (16/node). Demotions now occur (Navier up
to 13.5 per run) and heat upgrades rose (928 coarse block-steps), but auto is
still not faster than the best single knob. With small budgets Navier auto
even drops FP32 (1–2 FP32 blocks against 7 for FP32-only): the measured FP32
ratio there is 1.09–1.10 (> 1: no saving), although FP32-only runs are 1.37×
faster in wall time. The measured block-level ratios (kernel + shadow/probe +
AMR time / full cost) do not track wall time on these nodes: heat coarse
measures 0.40–0.44 against FP32 0.66–0.88 yet only part of coarsening's wall
gain is taken; Navier FP32 measures 0.90–1.10 while it is the fastest knob.
Same root cause as D-061: kernel time per cell depends on how many ranks
compute at once (memory bandwidth), so a block's measured time is not its
cost to the step.
**Status:** the allocator rule, probes, reserve and demotion work as designed
and the Navier error follows the budget (3.3e-3 → 2.6e-4 → 1.0e-4); the time
side is not solved. Open (author's call): measure each knob's effect on the
real step time (run- or epoch-level comparison) instead of block time, or
keep FP32 as the default knob and go on to phase 3.

### D-062 · 2026-11-02 · 🟡 Phase 2: one error budget, ratio greedy over both knobs
**Author's decision:** move on to phase 2; the engine work of D-061 is parked
(memory-bandwidth-aware load model still to do).
**Decision:** `--approx-kind auto`. When SL-HLB approximates, the hot rank
takes, among its blocks that may still spend error (not banned, accumulated
error below the budget), the item with the largest predicted saving per unit
of expected per-step error:
* FP32 on a full block: saving c (1 − r32'), error e32
* coarse on a full block: saving c (1 − rc'), error ec
* upgrade FP32 → coarse: saving c/r32 · (r32' − rc'), error ec − e32

c is the measured cost. r' are effective ratios that include the error checks:
rc' = 0.25 + 1/4 (a full shadow step every 4 steps) = 0.50, and
r32' = 0.55 + 1/16 = 0.61. The expected errors e are the mean shadow errors of
each kind over all ranks so far (fused allgather, 5 more doubles; priors
1e-7 for FP32 and half the error limit for coarse). This is the greedy rule of
the fractional knapsack: FP32 goes on every block before any block is
coarsened. The replicated plan valuation predicts the saving with FP32's ratio
while the hot rank has a free block, else the upgrade's (free-block count per
rank in the allgather). New metrics: approximations and block-steps per kind,
upgrades, mean error per kind.
**WSL (8 ranks, 60 steps, 3 trials; trial 3 has a clean grid, no
approximation):** full SL-HLB with auto = FP32 (1–5 FP32 blocks, no upgrade),
end-to-end error 1.3e-9–9.5e-9 against 1.5e-5–3.2e-4 for coarse; Navier
0.97–1.11 s (FP32 0.84–1.01 s, coarse 1.03–1.12 s, baseline 1.53 s). Under
the forced ablation (`apxonly`) auto keeps upgrading once every block is FP32
and spends the budget: heat error 1.2e-4–1.8e-4, Navier 6.5e-4–7.4e-4,
between FP32 and coarse. Before the error checks were counted in the saving,
the upgrades were chosen more often (Navier error up to 8.7e-3).
An item is eligible only if one step of its expected error fits in the
block's remaining budget (budget − accumulated error); without this, smaller
budgets still allowed upgrades whose first coarse step alone exceeded them
(Navier, budget 1e-4: end-to-end error 1.1e-3). With it, WSL Navier
approximation-only: budget 1e-2 → 4–6 upgrades, error 7.4e-4 / 8.7e-3; budget
1e-3 and 1e-4 → FP32 only, error 7.9e-8 (a coarse Navier step costs ~1.5e-3).
**Cluster results (2026-11-02, `phase2_results_20261102_112009`, fast network,
4 seeds), speed-up over FP64 baseline / end-to-end L2 error:**

| | coarse | FP32 | auto | auto b=1e-3 | auto b=1e-4 |
|---|---|---|---|---|---|
| full, heat 8 | 1.21× / 1.7e-4 | 1.20× / 8.9e-8 | 1.16× / 7.4e-8 | | |
| full, heat 16 | 0.89× / 1.7e-5 | 0.91× / 1.8e-7 | 0.90× / 4.8e-8 | | |
| full, Navier 8 | 1.06× / 1.8e-4 | 1.10× / 1.1e-8 | 1.07× / 6.3e-9 | | |
| full, Navier 16 | 1.03× / 3.2e-4 | 1.11× / 7.9e-9 | 1.08× / 6.4e-5 | | |
| forced, heat 8 | 1.55× / 3.7e-3 | 1.20× / 2.6e-7 | 1.22× / 1.1e-4 | 1.20× / 2.5e-7 | 1.21× / 2.5e-7 |
| forced, heat 16 | 1.63× / 5.3e-4 | 1.33× / 6.4e-7 | 1.35× / 9.6e-5 | 1.32× / 6.4e-7 | 1.33× / 6.1e-7 |
| forced, Navier 8 | 1.04× / 4.3e-4 | 1.44× / 2.2e-8 | 1.25× / 1.5e-2 | 1.42× / 2.2e-8 | 1.44× / 2.2e-8 |
| forced, Navier 16 | 0.87× / 3.4e-4 | 1.14× / 2.0e-8 | 1.06× / 4.5e-4 | 1.15× / 2.0e-8 | 1.12× / 2.0e-8 |

* Full engine: auto keeps FP32's accuracy (except one upgrade in Navier 16)
  but is not faster than FP32; the engine approximates 1–4 blocks per run.
  Heat at 16 per node loses with every knob (0.89–0.91×): the parked engine
  problem (D-061).
* Forced, heat: auto spends 1/30 of coarsening's error for +2 % over FP32
  (11 upgrades, 506 coarse block-steps vs 1734 for coarse-only); measured
  coarse is much faster than FP32 here (1.55× vs 1.20×), the fixed effective
  ratios (coarse 0.50, FP32 0.61) understate it, so upgrades look worth little.
* Forced, Navier: auto's upgrades make it slower and much less accurate than
  FP32 (1.25× / 1.5e-2 vs 1.44× / 2.2e-8): coarse Navier is slower than FP32 on
  the cluster, which the fixed ratios do not know.
* Budget sweep: b = 1e-3 and 1e-4 give exactly FP32-only for both workloads,
  heat included (coarse heat error is only ~1e-5 per step): with no coarse
  sample yet the prior (half the error limit, 1e-2) does not fit the room, so
  coarse is never tried and never measured.
**Conclusion:** the allocator's rule is right but its inputs are not: it
needs (1) measured cost ratios per kind (time actually saved, incl. shadow
cost) and (2) a measured coarse error before coarsening is first spent.
Proposed: online per-kind cost ratios from cost before / after each
approximation, and a coarse probe in the FP64 shadow step of FP32 blocks (one
coarse step from the same state every 16 steps) so every upgrade candidate
has a measured coarse error.

### D-061 · 2026-11-02 · 🟡 Engine fix: plans valued with the real block, core speed and halo cost
**Problem (phase 1 cluster run, D-060):** at 16 ranks per node SL-HLB made up
to 75 migrations per run (262 MB over the 88 MB/s network in the worst run),
total halo time rose from 26 s to 46 s (Navier) and 4 s to 18 s (heat), wall
time varied 1.05–2.93 s, and heat ran slower than without balancing. The plan
valuation assumed (1) every move carries the rank's average block, while the
source then moved its costliest one; (2) a block costs the same on every
core, wrong with E-cores 2.8–3.7× slower (D-059); (3) a move costs only its
transfer, while a block placed away from its neighbours' node adds off-node
halo traffic every step (one Navier face of 128 cells ≈ 0.12 ms per step over
the network, as much as the block's compute); (4) moves between nodes run in
parallel, while they share each node's link.
**Decision (default; `--plan-model legacy` = before):**
* Block table: one `MPI_Allreduce` per step (SL-HLB and hybrid-ai) gives every
  rank each block's measured cost (negative = locked) and size; with the
  replicated owner table every rank values the same plans.
* Each rank reports its time per cell (measured load / cell updates, FP32
  blocks weighted 0.55), i.e. the measured speed of its core.
* For every move of a candidate plan (greedy, diffusion, best single move) the
  valuation picks the block of the source that lowers max(load source, load
  destination) most, with its cost scaled by destination / source time per
  cell and the off-node halo change of both sides and of the neighbours'
  ranks; a move no block improves is dropped. Execution moves exactly that
  block (block id in the plan message).
* Move cost: per-rank transfer time as before, and at least the bytes each
  node sends or receives over its link / bandwidth.
* Test hook: `SLHLB_EMULATE_SLOW=k` makes the upper half of each node's ranks
  k× slower (busy wait after each kernel pass), for testing without E-cores.
  Never set on the cluster.
**WSL (one node, 8 ranks, upper 4 emulated 3.5× slower, 3 trials):** baseline
heat 1.03–1.06 s, Navier 3.57–3.74 s; new valuation heat 0.63–0.65 s
(5–14 moves), Navier 1.60–1.93 s (0–1 moves); legacy heat 0.58–0.65 s (12–28
moves), Navier 1.52–1.65 s (1–10 moves). On one node moves are cheap and
there is no off-node halo, so this only checks that the speed-aware valuation
still balances; the network terms need the cluster.
**Cluster run 1 (2026-11-02, `engine_results_20261102_102231`, fast network,
5 trials, 60 steps), wall s mean ± 95 % CI (speed-up over baseline):**

| | baseline | diffusion | migonly legacy | migonly blocks | full legacy | full blocks |
|---|---|---|---|---|---|---|
| heat 8/node | 0.310 | 0.469 ± 0.138 | 0.277 ± 0.006 (1.12×) | 0.292 ± 0.006 (1.06×) | 0.258 ± 0.020 (1.20×) | 0.269 ± 0.037 (1.15×) |
| heat 16/node | 0.619 | 0.590 ± 0.004 | 0.574 ± 0.243 (1.08×) | 0.640 ± 0.010 (0.97×) | 0.728 ± 0.165 (0.85×) | 0.641 ± 0.039 (0.97×) |
| Navier 8/node | 1.525 | 1.320 ± 0.055 | 1.120 ± 0.098 (1.36×) | 1.447 ± 0.023 (1.05×) | 1.376 ± 0.503 (1.11×) | 1.415 ± 0.021 (1.08×) |
| Navier 16/node | 1.968 | 1.924 ± 0.050 | 1.540 ± 0.431 (1.28×) | 1.877 ± 0.023 (1.05×) | 2.659 ± 0.837 (0.74×) | 1.843 ± 0.089 (1.07×) |

The block valuation removed the bad runs (CI 0.006–0.09 s against up to
0.84 s; never below 0.965× the baseline; halo time back to the baseline's)
but moved almost nothing (0.4–9 moves per run) and lost legacy's gains (its
best Navier 16/node run: 91 moves, 1.08 s = 1.8×). Cause: at 16 per node the
24 E-core ranks are equally overloaded; the plan gain is the drop of the
maximum rank load, which hot→cold plans of up to 16 single moves cannot lower,
so every candidate correctly predicts ≈ 0 gain. (Every SL-HLB variant also
measures 30–45 % more kernel time than the baseline with the same cell
updates and RAPL power; not explained yet.)
**Fix 2:** with the block model the GREEDY candidate is a speed-aware greedy
plan (`speed_greedy_plan`): repeatedly the most loaded rank's (block,
destination) that lowers max(source, destination) most, with the block cost
scaled by destination / source time per cell, the off-node halo change and the
transfer time spread over the horizon, until the most loaded rank cannot
improve; up to 64 moves (`MAX_PLAN_SL`; baselines keep 16). `value_plan`
keeps the planner's block. WSL, 16 ranks with 8 emulated 3.5× slower,
migration only, 2 trials: Navier 3.65 / 4.54 s (legacy 6.68 / 5.99 s,
baseline 13.0 s); heat 2.23 / 2.43 s (legacy 2.51 / 1.79 s, baseline 2.56 s;
oversubscribed laptop, noisy).
**Cluster run 2 (2026-11-02, `engine_results_20261102_103922`, fast network,
5 trials):** fix 2 did not help. Migration-only with the block model:
heat 8/node 1.06× (22.6 moves), heat 16/node **0.88×** (4.8), Navier 8/node
1.03× (0.2), Navier 16/node 1.03× (0.2); full SL-HLB with the block model
1.18× / 0.89× / 1.08× / ≈1.03×. Legacy again erratic (0.68–1.23×, CI up to
0.61 s). Navier at 16 per node: 14 moves during warm-up, then none, no gated
decisions: the model sees balanced loads while the wall time stays at the
baseline's.
**Diagnosis:**
* Compute is a small part of the step: Navier 16/node ≈ 33 ms per step, of
  which kernels ≈ 7.6 ms and halo ≈ 12 ms per rank.
* Kernel time per cell depends on how many ranks compute at once. After the
  warm-up moves the same cell updates take 50–70 % more kernel time, also at 8
  per node (identical cores) and in WSL (one node: 200 M cell updates, 24–38
  ns/cell in the baseline vs 35–60 ns/cell balanced). Benchmark, WSL: Navier
  n = 512 FP64 4.2 → 12.3 ns/cell from 1 to 8 copies at once (heat 1.0 → 1.4),
  n = 128 hardly changes (fits in cache). The refined blocks are memory-bound:
  balancing makes more ranks stream at once, so each gets a smaller share of
  the node's bandwidth. A per-rank load model (sum of independently measured
  block costs) cannot predict that; this is why the block model, which trusts
  it, finds no gain, and why legacy's gains are hit and miss.
* The AMR indicator (not in the load) costs up to 30 % of compute on ranks
  with many refined cells (WSL per-rank timers).
* `ns_per_cell` per rank mixes core speed with block size (large blocks are
  cheaper per cell), so time per cell is a noisy speed signal.
**Added for diagnosis:** per-rank step-phase timers and a per-rank table at the
end of every run (`RANKTAB`: solve, amr, gather, control, decide, exec, compute,
comm, cells, blocks, ns per cell, node); `contention_check.sh` (benchmark at 1,
2, 4, 8, 16 copies per node, n = 128/256/512, P vs E).
**Open:** a node-bandwidth-aware load model (rank time = max(own compute,
its share of the node's memory traffic / node bandwidth)), calibrated with
`contention_check.sh`; pending the cluster contention data.

### D-060 · 2026-11-02 · 🟡 Phase 1: FP32 as an approximation knob; vectorised build
**Decision:** a second approximation kind, `--approx-kind fp32` (default
`coarse` = unchanged). The approximation action then keeps the block's cells
and computes it in single precision. The decision engine is the same for both
kinds, only the predicted cost ratio differs (coarse 0.25, FP32 0.55 from the
phase 0 i9-12900 P-core measurement), so the two kinds can be compared
one-to-one; spending one budget across both is phase 2.
**Implementation:**
* `Block.f32`: FP32 working copy (same layout as `f`). The kernels read and
  write `f32`; `f` keeps the FP64 data the halo exchange uses: before a pass
  that reads ghosts they are copied into `f32`, after the write-back the
  block's outer ring goes back into `f`. So the halo exchange, the physical
  boundary conditions and migration are unchanged (FP32 blocks travel as FP64
  and stay FP32 on the receiver, header field 9). `block_sync64/32` around
  the perturbation event and before the final diagnostics.
* Kernels written once per precision (`DEFINE_KERNELS` in `solvers.c`) with
  `restrict` pointers and `omp simd` (residual sum as a SIMD reduction).
* Error: an FP64 shadow step from the block's state at the same resolution,
  `||R64 - R32|| / ||R64||` with the usual floor; FP32 blocks are sampled on
  their first step and every 16 steps (coarse: every 4), because their error is
  ~4e-8 and steady and a sample costs a full FP64 step. Budget, limit and
  revert rules are the same as for coarse blocks.
* FP32 blocks keep AMR (indicator on `f32`); coarse blocks still keep their
  level. With AMR frozen the FP32 runs had a 1e-3 end-to-end error: blocks
  that should have refined stayed at their level for the long time FP32
  blocks remain approximated (their budget is never spent).
* Build: `-O3 -march=native -fopenmp-simd` (was `-O2`) for every balancer.
  Same compiler on all nodes, ISO C mode, so no FMA contraction: old and new
  FP64 builds give **bit-identical** final fields (heat and Navier, WSL); the
  heat and Ghia validations are unchanged.
**WSL results (8 ranks, 60 steps, default domain; laptop timing is noisy,
compute time is the reliable column):** approximation-only, FP32 vs coarse:
heat compute 1.28 s vs 1.40 s (FP64 baseline 1.49 s), Navier 2.08 s vs
2.74 s (baseline 3.01 s); per-step error 3.9e-8 vs 1.4e-5 (heat) and 3.1e-8 vs
1.2e-3 (Navier); end-to-end error against the FP64 baseline 3.6e-8 vs 4.7e-4
(heat) and 7.9e-8 vs 3.4e-4 (Navier). The new FP64 build itself is ~1.15×
faster in the simulator (less than the 1.9× of the n = 128 benchmark: AMR
blocks of 256² do not fit in cache, and halo and bookkeeping are unchanged).
SL-HLB's own engine (`proposed`) approximates rarely in these short runs
(carbon gate: no new approximation on a clean grid; α weighting), so its two
kinds differ little here.
**Cluster results (2026-11-02, `phase1_results_20261102_095726`, fast network
65 µs / 79–90 MB/s, 3 nodes, 5 trials, 60 steps):**
* Trial 3 (seed 1003) had a clean grid for all 57 timed steps, so no
  approximation started (D-048 carbon gate, also under `apxonly`); those runs
  equal the baseline. Knob comparison over the 4 other trials (95 % CI),
  approximation only, wall-time speed-up over FP64 / end-to-end L2 error:

  | | coarse | FP32 |
  |---|---|---|
  | heat, 8/node | 1.67× (0.187 ± 0.014 s) / 3.6e-3 | 1.30× (0.240 ± 0.004 s) / 2.6e-7 |
  | heat, 16/node | 1.77× (0.348 ± 0.040 s) / 3.3e-4 | 1.43× (0.430 ± 0.032 s) / 6.5e-7 |
  | Navier, 8/node | 1.06× (1.428 ± 0.061 s) / 4.2e-4 | **1.46×** (1.037 ± 0.049 s) / 2.2e-8 |
  | Navier, 16/node | 0.91× (2.126 ± 0.088 s) / 3.3e-4 | **1.18×** (1.641 ± 0.148 s) / 2.0e-8 |

  FP32's end-to-end error is 3–4 orders below coarsening everywhere. For
  Navier FP32 is also faster (coarse Navier blocks hit the error budget after a
  few steps, per-step error 1.3e-3, and return to full resolution); for heat
  coarsening is faster at 10^3–10^4× the error. Neither knob dominates: a
  per-block choice by saving per unit error (phase 2) is justified by data.
* SL-HLB's engine (`proposed-*`) approximated rarely (0–6 per run) and
  migrated a lot at 16 per node (up to 75 moves): wall time varies 1.05–2.93 s
  between trials (Navier) and is slower than the baseline for heat at 16 per
  node (0.87× coarse, 0.68× FP32). Its two kinds cannot be told apart in
  these runs: the difference is migration noise, not the knob.
* At 16 per node every variant is slower than the FP64 baseline at 8 per
  node (heat best 0.348 s vs 0.312 s; Navier 1.641 s vs 1.513 s): equal work
  on E-cores (D-059) costs more than the extra cores give. Motivates phase 5
  (core-type-aware work split) and a speed-aware migration cost model.

### D-059 · 2026-11-01 · 🟡 New direction: fidelity as a resource; phase 0 checks
**Author's decision (2026-10-30):** the hybrid-AI engine leaves the main paper.
New paper: error-budgeted, carbon-elastic load balancing on heterogeneous
commodity clusters. Core: per-block precision as a balancing knob, one error
budget spent online across knobs (ratio greedy), a guaranteed end-to-end error
bound; evaluation: carbon-elastic fidelity, P/E-core-aware placement, both
network regimes; halo compression optional. Literature check: speed-aware
balancing (Charm++) and asynchrony-tolerant stale halos are published, so they
are not claimed. The D-058 selector stays in the code.
**Phase 0, check 1 (WSL, `scripts/bench_precision.c`: the simulator's stencils
in FP64 and FP32 plus the coarsening knob, error as the shadow step):**
FP32 error after 10 steps 5e-8 (heat and Navier, n = 128–512), coarsening
1.9e-5–3.4e-3. With `-O2` (the simulator's flags) FP32 gains only 0.8–1.27×:
gcc keeps the loops scalar or versioned for aliasing. With `-O3 -march=native`
and `restrict` pointers: FP64 Navier itself 7.9 → 4.2 ns/cell (1.9×), FP32
1.9–2.4× faster than FP64 for both workloads (saves 34–58 % of the block
step; coarsening saves ~78 % at 300–60 000× the error). Check 1 passes in WSL;
to be confirmed on the i9-12900 nodes.
**Consequence for phase 1:** compile the simulator with `-O3 -march=native`
and `restrict` kernels for every balancer (a fair, faster baseline), and give
FP32 blocks FP32 storage during compute (FP64 storage with FP32 arithmetic
would keep the memory traffic).
**Phase 0, check 2 (cluster, `phase0_check.sh`):** the benchmark on every core
at 8 and 16 copies per node (each copy reports P/E core type from
`/sys/devices/cpu_core|cpu_atom/cpus`), and the simulator without balancing on
a fixed domain at 8 and 16 ranks per node. Go if E/P speed ratio ≤ 0.8.
**Cluster results (2026-11-02, `phase0_results_20261102_092800`, fast network,
3 trials, all 3 nodes; n = 128 only, see the bug below):**
* Check 1, i9-12900: FP32 1.81–1.83× faster than FP64 for heat, 1.87–1.89×
  for Navier (median over all copies; saves 45–47 % of the block step;
  coarsening saves 73–74 %). On E-cores FP32 helps more: 1.9× heat, 2.45×
  Navier. Error after 10 steps: FP32 5.1e-8 / 5.8e-8, coarsening 3.1e-4 /
  3.4e-3 (6 000–57 000× larger). **Go: precision knob.**
* Check 2a: FP64 ns per cell, P-core 0.39 heat / 2.0 Navier, E-core 1.09 /
  7.4 (16 per node; P speed unchanged from 8 per node). E/P speed ratio
  **0.35 heat, 0.27 Navier**: an E-core is 2.8–3.7× slower; even in FP32 an
  E-core (3.2 ns Navier) is slower than a P-core in FP64. **Go: core-type-aware
  placement.**
* Check 2b: simulator baseline, 12×12 blocks, 60 steps: 16 per node is slower
  than 8 per node (heat 0.92×, Navier 0.78×): with equal blocks per rank every
  step waits for the E-cores. Runs are short (0.1–0.7 s, CPU utilisation
  11–36 %), so this shows the bottleneck, not the attainable gain. Upper bound
  for compute with speed-proportional work: 1 + E/P = 1.27–1.35× of 8 per node.
* Both workers report hostname `ritadmin`; the per-host breakdown can tell
  master from workers only.
**Bugs found and fixed:** `phase0_check.sh` truncated `bench.csv` before
reading its header back (empty header line; `phase0_summary.py` now fills the
known header in for such archives); `bench_precision` ran only the first size
on hybrid CPUs because `core_type()` uses `strtok` inside the size loop (core
type now read once before the loop).

### D-058 · 2026-10-29 · 🟡 SL-HLB-RL = strategy selection across repeated runs
**Author's request:** option (b) of D-057 — learned selection of which strategy
to follow, with the analytic engine as one arm — plus the move-time fix.
**Tried first (WSL), rejected:** window-level selection (UCB1 over 10-step
windows within a run). Every arm scored alike (12-rank Navier, 3 contexts:
means within ±8 %) and selector runs were slower than plain SL-HLB
(2.49–2.83 s vs 2.28 s): an arm switched in mid-run is credited with the
balance its predecessor left — the same credit problem as D-056's bandit,
one level up.
**Applied:** `src/select.{h,c}`, default `--learner select` (`model`, `ac`
kept). Arms: SL-HLB, migration-only SL-HLB, approximation-only SL-HLB,
diffusion, greedy, no balancing. One arm per run; reward = full-resolution-
equivalent cell updates per second after warm-up (coarse blocks counted at
full resolution, so approximation cannot score by doing less work; gathered
as `equiv`, EXT 11). Statistics per job context (workload, ranks, blocks per
side, network class fast/slow at 30 MB/s) in `ai_models/select_state.txt`;
unvisited arms first (SL-HLB, migration only, approximation only, none,
diffusion, greedy), then the arm with the best mean, every run updating its
mean. Safe exploration: a non-best arm whose running throughput falls below
0.7 × the best mean after 10 steps records that partial reward and hands the
rest of the run to the best arm. Every rank runs the selector on the same
gathered data; no extra per-step communication with fused collectives.
**Training runs:** before the measured hybrid-ai trials of a configuration the
drivers (`run_workload1_experiments.py`, `compare_baselines.py`,
`run_paper_experiments.py` via `mpi_launch.train_selector`) run untimed
training runs on seeds 2000+k until the context holds `SLHLB_SELECT_TRAIN`
runs (default 6, one per arm), logged to `results/select_training.csv`. The
measured trials are therefore "after 6 runs of the same job"; the paper must
say so and show the training curve.
**Move-time fix:** `migrate_block` times a move from the end of the two-phase
handshake (sender after `READY`, receiver after the header), not including the
wait for the partner. `comm_time` is unchanged (total).
**Check (WSL, 12-rank Navier, 100 steps, same seed):** references baseline
3.19 s, SL-HLB 2.63 s, diffusion 2.55 s, migration-only 2.67 s,
approximation-only 3.89 s. Ten selection runs: six exploration runs
(approximation-only aborted after 10 steps, 3.57 s), then migration only in
runs 7–10 (2.37, 2.37, 2.67, 2.50 s). Heat 6 ranks via the driver: arms
within 3 % of each other, selection alternates among the near-equal ones.
**Not verified:** cluster, both regimes.

### D-057 · 2026-10-29 · ❓ Per-cycle choice is myopic; options for the next step
**Measured (D-056 runs, analysis/CLUSTER_RUN_2026-10-29.md):** analytic SL-HLB
best fixed strategy overall (1.113×, worst 0.89×) but significantly behind pure
migration for Navier on the fast network (3 cells); the calibrated learner
1.041× (actor-critic 0.766×), 2.12× at fast Navier 6 ranks. In every losing
cell a pure strategy (migration only, approximation only, diffusion) beats the
per-cycle mixture: migration's benefit lasts, approximation's ends with its
budget, but both are valued over the same 10-step horizon; diffusion's small
moves each fail the gate. Learned move cost is above the 3× clip, partly a
timing bias (the timer includes waiting for the partner before the handshake).
Options: (a) asymmetric horizons (migration: remaining persistence of the
imbalance; approximation: steps until its budget is spent) and a corrected
move-time measurement; (b) learning which strategy to follow over windows and
across repeated runs of the same job (online algorithm selection with the
analytic engine as one arm), which removes the per-cycle credit problem.

### D-056 · 2026-10-29 · 🟡 SL-HLB-RL = online-learned calibration of the cost model
**Author's request:** replace the actor-critic with a learned outcome model.
**Tried first (WSL), rejected:** a residual contextual bandit (LinUCB) on the
end-to-end step-time reward. It learned to do nothing (100 % "no action" by
the 7th run, Navier back to baseline speed): decisions every cycle have
overlapping 5-step outcome windows, so "no action" collected the credit of
earlier moves while each move paid its own cost — a credit-assignment
failure of the one-step bandit setting, not a tuning problem.
**Applied:** `src/calib.{h,c}`. The plan evaluator's two predictions are
measured right after each action and attributed to it alone: move cost (the
critical-path move time of that step, carried in the fused allgather as
`mig_time`) and gain (drop of the maximum rank load 3 steps later, used only
if no other action ran in between). Per target — gain of greedy, diffusion,
single move, approximation; move cost — a ridge regression (λ = 10, exact
Sherman–Morrison updates) on the 7-feature state learns measured / predicted
(prior 1). SL-HLB-RL decides with the corrected predictions through the same
`choose_proposed()` (UCB 0.2 on the gain ratios), so it starts as the
analytic engine and diverges only on evidence. State persists over a campaign
(`ai_models/calib_state.txt`, reset by the suite); `results/calib_log.csv`
logs every sample. Metrics `METRIC_CALIB_SAMPLES`, `METRIC_CALIB_RATIO_*`,
`METRIC_LEARNER`. `--learner ac` keeps the actor-critic (ablation `rl-ac`;
`rl-model` is the default).
**WSL (8-run campaign):** learned move cost 2.3–2.7× the probe prediction
(handshake, allocation, resizing not in the probe); realised gains 0.2–0.9 of
predicted. Speed at parity with analytic SL-HLB (Navier 2.66 vs 2.55 s, heat
0.96 vs 0.99 s; single runs).

### D-055 · 2026-10-28 · ✅ Dominance reached by the analytic engine; RL is the open item
**Measured (D-054 code, both regimes, analysis/CLUSTER_RUN_2026-10-28c.md):**
SL-HLB is never significantly slower than the best single strategy picked per
configuration (20/20; 8 significantly faster); over all 20 configurations it is
the only fixed strategy faster than no balancing (geometric mean 1.094×, worst
0.85×; diffusion 0.684× / 0.16×, greedy 0.259× / 0.03×); final error ≤ 1.4 × 10⁻³.
SL-HLB-RL learns (reward −12 → −2.6 fast, −40 → −1.6 slow) but its actor-critic
policy collapses (entropy → 0.00) on data dominated by "no action"; 0.766×
geometric mean. Open: replace policy-gradient learning by a sample-efficient
learner (to be decided with the author).

---

## Infrastructure

### D-001 · 2026-10-22 · ✅ Bare-metal cluster is the only target
WSL2-specific behaviour is removed or made opt-in: the 300 µs per-migration
"vSwitch" sleep now needs `SLHLB_EMULATE_VSWITCH=1` (it used to be on unless
`SLHLB_CLUSTER_MODE` was set, and `test_cluster_network.sh` never forwarded
that variable to remote ranks, so workers slept on every migration);
`--oversubscribe` is used only when no hostfile is given.

### D-002 · 2026-10-22 · 🟡 Measured network model instead of WSL2 constants
`VSWITCH_LAT = 0.8 ms`, `BW_WSL2 = 625 MB/s` and the hand-written latency
matrix (rank 3 "15× away") are replaced by a start-up MPI ping-pong (rank 0 ↔
first rank on another node: 8 B latency, 73 KB bandwidth) and a node-aware
matrix (1.0 across nodes, intra/inter ratio within a node). The cost model now
reflects the real link. `METRIC_NET_*` record the measured values. First
cluster measurement (2026-10-22): ~300 µs latency, ~10.4 MB/s, i.e. the
router's 100 Mbit/s ports, not gigabit. The old WSL2 constants overstated
bandwidth 60×.

### D-003 · 2026-10-22 · ✅ Two-phase migration handshake (deadlock fix)
Old protocol: src sent header + payload; dest received only if it had a free
slot, src sent only if it had a block. Either mismatch left one side blocked
forever once the payload (73–295 KB) exceeded the TCP eager limit, which is
the normal case on the cluster. New `migrate_block()`: dest→src READY flag,
then header-or-sentinel, then payload. Every path posts the message the peer
waits for. Migrations are counted by the sender on success
(`METRIC_MIGRATIONS` was rank 0's count of *decisions*, including cancelled ones).

### D-004 · 2026-10-22 · 🟡 Greedy and diffusion baselines actually run
They were dead code: the dispatcher returned "no move" for both, so they were
identical to `baseline` (verified: 0 migrations, 0 bytes). Wiring them in as-is
would have been worse: each file redefined `PerfState` with a different field
layout (memory corruption), and diffusion's loop let balanced ranks leave
early while others stayed in `MPI_Barrier`/`MPI_Allreduce` (deadlock). Both
are now pure planners (`balancers.h`) that rank 0 runs; moves execute through
the D-003 handshake. Greedy also re-used stale pressures every round (planned
the same move ten times); it now updates its copy after each move.

### D-005 · 2026-10-22 · 🟡 Zoltan path fixed
* A rank with zero blocks returned before the collective `Zoltan_LB_Partition`
  → every other rank hung. Zero-object ranks now participate.
* Only rank 0's own exports were considered, and then a *different* (Hilbert)
  block was sent. Now each rank nominates its heaviest export; `MPI_MAXLOC`
  picks the cluster-wide winner, and exactly that block moves.
* `Zoltan_Create`/`Destroy` (collective communicator dup) ran every step; now
  once per run. Arrays are freed with `Zoltan_LB_Free_Part`. Per-step stderr
  logging on every rank removed.

### D-013 · 2026-10-22 · ✅ MPI transport pinned, one source of truth
`cluster_env.sh` (shell) and `scripts/mpi_launch.py` (Python) build every
mpirun command: `--mca pml ob1 --mca btl tcp,vader,self`, `btl/oob_tcp_if_include
<subnet>`, `plm_rsh_no_tree_spawn 1`, `--wdir`, `-x` for `SLHLB_*`.
Reason: Ubuntu's Open MPI prefers UCX, which ignores `btl_tcp_if_include`;
subnet pinning works whatever the NIC is called; the subnet `172.1.46.0/24` was
hard-coded in six places. Timeouts now SIGTERM `mpirun` first so remote ranks
die with it.

### D-014 · 2026-10-22 · ✅ Hostfile slots: 24 → 20 (wrong) → 24 (corrected)
First changed to 20 based on `results/system_info.txt`, which turned out to
describe an older single machine (`ailab`, i9-10900X, 20 threads), not the
cluster. `lscpu` on all three cluster nodes: **i9-12900, 8 P + 8 E cores,
24 threads**, so the original `slots=24` was right and is restored (72 slots).
`slots=16` gives one rank per physical core. The hybrid P/E design means
per-rank speed really differs within a node (see ARCHITECTURE §1).
Node 2's IP: README said `.154`, the hostfile `.155`; the author set
`172.1.46.66`, which later changed to `.107` mid-run (see D-025). Both workers share the hostname `ritadmin`; the
author chose to keep it (MPI addresses nodes by IP).

### D-015 · 2026-10-22 · ✅ Build: rpath, C++17, header dependencies
`ai_engine.cpp` is compiled with `g++ -std=c++17` (it was compiled with
`-std=c11`). The binary carries `-Wl,-rpath` to ONNX Runtime, so remote ranks
do not depend on `LD_LIBRARY_PATH` being forwarded. Headers are dependencies.

### D-016 · 2026-10-22 · ✅ `make clean` keeps results
`make clean` deleted `results/*.csv|json`, and `cluster_node_setup.sh` runs
`make clean`, so re-running setup on the master wiped experiment data. Result
deletion is now the explicit `make clean-results`.

### D-017 · 2026-10-22 · ✅ Python only on the master; CPU-only PyTorch
Workers never run Python (rank 0 and the trainer live on the master), so setup
skips the venv there (`--full` overrides). PyTorch comes from the CPU wheel
index (the default index pulls multi-GB CUDA builds).

### D-018 · 2026-10-22 · ✅ Windows-safe packaging and node consistency
`package_cluster.py` (replaces `package_for_baremetal.py`) writes only
`slhlb_cluster_package.tar.gz`, normalises text to LF, sets 0755 on scripts
and embeds `PACKAGE_MANIFEST.txt`. Several sources had CRLF endings.
`test_cluster_network.sh` and the suite compare a source fingerprint and the
Open MPI version on every node and refuse to run on a mismatch, because each node
compiles its own binary and a stale node otherwise goes unnoticed.

### D-019 · 2026-10-22 · ✅ RAPL permission persists across reboots
Since CVE-2020-8694, `energy_uj` is root-only; the old `chmod` was lost on
reboot. A `systemd-tmpfiles` rule re-applies it. RAPL deltas now handle
counter wrap-around (`max_energy_range_uj`).

## Model / algorithm (these change numbers)

### D-006 · 2026-10-22 · 🟡 Feedback optimiser uses per-cycle ΔT
`tune_alpha()` received `now − wall_start` (cumulative, monotonically
increasing), so ΔT > 0 on every step and α could only rise until the L2 guard
or `alpha_max` stopped it. It now compares the duration of the current cycle
with the previous one, as the paper describes.

### D-008 · 2026-10-22 · 🟡 Carbon accounting
* Charged cumulative energy every step (quadratic over-count). Now the per-step
  increment.
* Only `proposed`/`hybrid-ai` were charged at all; every baseline reported
  0 g CO₂. All balancers are now charged; only the *policy* is SL-HLB specific.

### D-009 · 2026-10-22 · 🟡 RL state uses the imbalance ratio
The RL "load" feature was the raw pressure (~10⁴), normalised by `/2.5` and
clipped at 0.9. Every logged sample had `s_load = 0.900000`: the policy never
saw load. It now receives hot/mean pressure. The `(hot==1) ? 2 : 1` factor
belonged to the fake WSL2 topology and was removed.

### D-010 · 2026-10-22 · 🟡 Seeded, independent trials
`rand()` was never seeded, so every trial replayed the same RL action
sequence and the "10 trials" were not independent. `--seed` (drivers pass
1000+trial) or `SLHLB_SEED`; per-rank streams; `METRIC_SEED` is recorded.

### D-011 · 2026-10-22 · ✅ Online learning race conditions
* A new trainer was spawned every 20 steps even if the previous one was still
  running → concurrent writers of the weights/ONNX. Now `flock -n` (one at a time)
  and `nice -n 19` (it shares the master with MPI ranks).
* All 60 ranks rebuilt an ONNX Runtime session every 5 steps; only rank 0 uses
  it. Now rank 0 only, and only when `rl_agent.onnx`'s mtime changes.
* Weights, ONNX and the experience buffer are written to temp files and
  `os.replace`d. The ONNX is saved self-contained: the live model referenced
  `rl_agent_temp.onnx.data`, which the next export overwrote in place.
* Log appends (`>>`) instead of keeping only the last cycle.

### D-012 · 2026-10-22 · ✅ Honest AI labelling
In the default ONNX build, the PINN gate is a damping + max-value heuristic
and the GNN picker returned block 0 unconditionally. The GNN stand-in now
picks the highest-predicted-load block (🟡 small behaviour change), and the
engine prints that both are heuristics. The paper should not describe the
ONNX build as running a neural PINN/GNN.

---

## Open decisions (❓ need the author's call)

### D-007 · 2026-10-22 · 🟡 Imbalance is workload-driven (heat and Navier–Stokes)
**Decision (author, 2026-10-22): option 1.** `gv()` now applies a zero-flux
(Neumann) boundary, and the default speed model is `uniform`. `legacy` remains
available only to reproduce pre-2026-10-22 runs.

**Result (WSL harness, 4 ranks, 25 steps, seed 7):**
* *Heat:* rank pressures start at 41 472 / 6 912 / 41 472 / 6 912 (hot blocks
  on ranks 0 and size/2) and shift as injected hotspots refine blocks. Every
  balancer now acts: greedy 14, diffusion 7, Zoltan 9 steady-state
  migrations; proposed 93 approximations. Wall time: baseline 6.96 s vs
  proposed 4.51 s, diffusion 4.95 s, Zoltan 4.80 s, hybrid-ai 5.08 s,
  greedy 5.92 s. Caveat: `inject_hotspot` hits one block on *every* rank every
  8 steps, so by about step 24 every block reaches 192² and the imbalance is gone.
  Runs longer than ~25 steps spend their tail balanced. **Fixed 2026-10-22:**
  `--hotspots rotate` (default) injects on one rank per interval, cycling
  through ranks (and nodes), so imbalance keeps appearing; `--hotspots all`
  restores the legacy behaviour; `METRIC_HOTSPOTS` records it.
* *Navier–Stokes, first attempt:* the boundary change alone did nothing.
  Every block was still 192² from step 0, because the solver pins each block's
  lid row to u = 1 (data 1000) next to an interior of ~10, so the whole-block
  range test fired everywhere.
* *Navier–Stokes, fix (author, 2026-10-22):* `navier_should_refine()` tests
  the velocity range of the interior only, skipping a rim of N/8 cells where
  the lid and wall layers live, against `NAVIER_REFINE_THRESHOLD = 0.01`.
  Calibrated with the real solver over 150 sub-steps: uniform blocks
  ≤ 0.0030 (48²) / 0.0015 (96²); hot blocks and hotspots ≥ 0.027 (worst case:
  96² hotspot at sub-step 150). Range, not neighbour difference, so the test is
  unchanged by refinement. Result (4 ranks, 25 steps): pressures now follow
  the same trajectory as heat; wall time baseline 35.0 s vs Zoltan 25.0 s,
  diffusion 25.6 s, greedy 30.2 s, hybrid-ai 30.5 s, proposed 34.9 s (see D-024).

**Original finding.** With the old boundary condition (`gv()` returns 0 outside a
block) and `REFINE_THRESHOLD = 0.08`, *every* block (even uniform 10.0 ones)
refines to 192² within two steps. All ranks then carry identical load
(observed: 110 592 on every rank). In the WSL2 build the **only** imbalance
came from `my_speed = 2.0` on rank 1, a fictitious "fast VM". On identical
bare-metal nodes that is not real: greedy/diffusion moved blocks toward rank 1
and real wall time *increased* (WSL test harness, 4 ranks, 20 steps: baseline
7.5 s vs greedy 10.2 s / diffusion 9.8 s), because rank 1 is not actually faster.

**Options considered:**
1. *Make imbalance physical (recommended).* Use a zero-flux boundary so uniform
   blocks don't refine. Imbalance then comes from hot blocks, injected
   hotspots and AMR, which is the paper's actual story. Run with `uniform`.
2. Keep `legacy` and state in the paper that heterogeneity is emulated.
3. `measured` speeds: real, but the nodes are identical, so it mostly
   measures noise and master-node contention.

### D-020 · 2026-10-22 · 🟡 Time-based cost model; proposed now migrates (fixed)
**Fix (author: "complete all proposed changes", 2026-10-22):** `hybrid_decision()`
uses a measured, time-based model by default (`--cost-model measured`):
* inputs refreshed every step on rank 0: measured seconds per unit of
  predicted load (global compute time / global load, one `MPI_Allreduce` of 2
  doubles, paid only by `proposed`), block counts per rank, the relative
  cost of an approximate block (heat 7/(7+3·100); Navier from the 100/α budget);
* migrate→t benefit = critical-path gain × t_load × 10-step horizon; cost =
  latency + 8·block/bandwidth (measured), × carbon scale;
* approximation benefit = `(1 − 1/α)` × its critical-path gain × t_load × horizon,
  the same error-budget term as the paper's original `C_err`;
* migrate if its net benefit is positive and beats approximation, else
  approximate. The unconditional "approximate at ≥ 6 ranks" shortcut no longer
  applies in this mode.
A first version weighted approximation by α instead of `(1 − 1/α)`; it still never
migrated, because without a precision price approximation looked free.
`--cost-model legacy` restores the old engine exactly (checked: 0 migrations).
**Result (WSL harness, 30 steps, seed 7):** proposed vs baseline: heat 4 ranks
4.47 → 2.01 s (2.2×), 8 ranks 6.37 → 4.24 s (1.5×); Navier 4 ranks 25.0 →
11.9 s (2.1×), 8 ranks 26.6 → 18.0 s (1.5×); 15–16 migrations and 52–80
approximations per run; Navier divergence 0.0275 → 0.0238 (lower). WSL moves
blocks almost for free; on the 100 Mbit/s cluster each 192² block costs
~28 ms, so the real mix must come from the cluster run.

**Original finding:**
**Confirmed on hardware (2026-10-22):** proposed made 0 migrations in all 36
of its cluster runs.

`E_saved = load_delta × 1e-12 J` (load in cells², not FLOPs) vs migration cost
`bytes × dist × 8e-7 J/B` (~0.01–0.06 J per block). The saving is about 6 orders
of magnitude smaller, so `hybrid_decision()` always picks approximation. The
engine therefore never exercises its migrate path. 8e-7 J/byte is also ~20×
higher than a GigE NIC's energy per byte. Recalibrating (FLOPs per cell ×
steps horizon, NIC energy from RAPL or datasheet) changes the paper's core
results, so it was **not** changed.

### D-021 · 2026-10-22 · 🟡 Fixed sub-steps per cycle (fixed)
**Fix:** `STEPS_PER_CYCLE = 2` at every rank count; `--substeps N` overrides,
`--substeps adaptive` restores the legacy 3/2/1 heuristic.
`METRIC_SUBSTEPS` records the value. Work per rank per step is now
independent of the rank count, so cross-rank-count comparisons are valid.
Runs at < 8 ranks do 2/3 of the old work per step, and runs at ≥ 12 ranks do 2×.

**Original finding:**
Sub-steps per cycle drop from 3 → 2 → 1 at 8 and 12 ranks (a WSL2
oversubscription workaround). Work per rank therefore changes with the rank count, so
"speedup vs ranks" is not strong scaling. Balancer-vs-balancer comparisons at
a fixed rank count are fine. `--substeps N` pins it; recommended for scaling plots.
**Confirmed on hardware (2026-10-22):** baseline Navier takes 33 s at 6 ranks
but 11.6 s at 12 ranks, only because sub-steps drop from 3 to 1.

### D-022 · 2026-10-22 · ✅ Superseded by D-025
`172.1.46.0/24` turned out to be the college network's own addressing (the
D-Link only switches; its DHCP is disabled), not a LAN set up by us. MPI now
uses a private `192.168.250.0/24` subnet instead (D-025).

### D-025 · 2026-10-22 · 🟡 Node IPs are not stable → private static cluster subnet
Node 2 has had four addresses (`.154`, `.155`, `.66`, `.107`). On 2026-10-22
it changed from `.66` to `.107` *during* `run_cluster_suite.sh`. Every run
then failed in about 3 s with exit 255 (`ssh: … No route to host`, "ORTE was
unable to reliably start one or more daemons"). The suite's pre-flight
check caught it on the next start. `cluster_hosts` is updated to `.107`.

It changed again to `.116` later the same day (fifth address).

**Cloned-image hypothesis ruled out (2026-10-22):** the two workers have
different `/etc/machine-id`s (`5967…032c` vs `d5c0…e1`), so the router is
not confusing them. Node 2 is simply losing and re-acquiring its DHCP lease;
its NetworkManager log (`journalctl -u NetworkManager | grep -i dhcp`) would
show why (short lease, link drops, NIC power saving). Node 2 also has
libvirt (`192.168.122.1`) and Docker (`172.17.0.1`) interfaces; subnet
pinning keeps MPI off them.

**Real cause (author, 2026-10-22):** the D-Link's DHCP is disabled; it is a
plain switch whose LAN 1 connects to the college network. The `172.1.46.x`
addresses come from the **college DHCP server**, which serves the whole lab
and reassigns freely. Picking a static `172.1.46.x` address ourselves could
collide with another lab PC, and the D-Link cannot reserve addresses.

**Decision:** each node gets a second, static address on its NIC in a
private subnet that only the cluster uses: master `192.168.250.1`, workers
`.2` and `.3` (`nmcli connection modify … +ipv4.addresses`, method stays
`auto`; steps in README). The college address keeps working for internet.
All nodes share the D-Link switch (one Ethernet segment), so they reach each
other directly on the private subnet. `cluster_hosts` lists the private
addresses; `cluster_env.sh` / `mpi_launch.py` derive the MPI subnet from line 1
(`192.168.250.0/24`), so no code change was needed.
Alternative if the lab allows it: ask college IT for MAC-based DHCP
reservations.

**Follow-up: MPI cannot use a second address (2026-10-22).** With
`btl/oob_tcp_if_include 192.168.250.0/24`, the 6-rank smoke test hung:
"inbound MPI TCP connection … from an IP address that is unexpected … Source
IP 192.168.250.2, Known IPs of peer: 172.1.46.116". Open MPI 4.1 records
only the **first** IPv4 address of each card (the college DHCP one), while
the kernel used the private address as the source. **Fix:** pin MPI by
**card name** (`MPI_IF`, auto-detected as the card carrying the cluster
subnet; override `SLHLB_MPI_IF`), in `cluster_env.sh` and
`scripts/mpi_launch.py`. `test_cluster_network.sh` now checks that every
node's cluster address is on a card with that name.
Result: `cluster_hosts`, SSH and the job launch use the stable private
addresses; MPI's rank-to-rank traffic uses whatever address each card has
*when the job starts*. A college IP change between jobs is harmless; one
during a job fails that job only (logged as FAIL, next trial proceeds).
**Second follow-up: card-name pinning also hung (2026-10-22).** Same error
with `if_include eno1`. Which address Open MPI sees first on a card depends
on the order the addresses were added, and that differed between nodes
(worker 1's college IP changed after the private one was added). One node
advertised `172.1.46.x`, another `192.168.250.x`; connecting to a private
address made Linux use the private source, which the peer then rejected.
Pinning `eno1` cannot help, because both addresses are on `eno1`.
**Final decision:** the private address gets its **own virtual card**
(`cl0`, NetworkManager macvlan on `eno1`, bridge mode) and is removed from
`eno1`. Every card now has exactly one address, so all nodes advertise
`192.168.250.x` and MPI runs entirely on the stable private subnet. The
`MPI_IF` auto-detection picks `cl0` with no code change.
`test_cluster_network.sh` now fails early if the cluster card on any node has
more than one IPv4 address. Setup steps: README "Fixed cluster addresses".

**Also fixed:** the runners printed only the last stderr line, which for
Open MPI is always the `-----` border, so the cause was invisible. They now
print the real error lines (`stderr_summary()` in `scripts/mpi_launch.py`),
and `python3 scripts/mpi_launch.py RANKS [args]` runs one diagnostic trial.

### D-026 · 2026-10-22 · ✅ Report measured energy and carbon (fixed)
**Fix:** the simulator prints `METRIC_CARBON_GRAMS_RAPL` (RAPL J × mean grid
intensity over measured steps / 3.6e6) and `METRIC_CARBON_INTENSITY_MEAN`.
`analyze_baselines.py` reports and plots RAPL energy (falling back to the
modelled value only when RAPL is absent, and labelling which one it used).
`analyze_workload1.py` gained a "Measured Energy" table with RAPL carbon.
Checked on the 2026-10-22 cluster results: proposed heat −13.4 % average RAPL
energy, matching the hand analysis. Also fixed: the bar-chart spacing in
`analyze_baselines.py` assumed 3 balancers, so groups overlapped with 5.
The modelled `TOTAL_ENERGY`/`CARBON_GRAMS` remain for bookkeeping only.

**Original finding:**
First cluster run (`analysis/CLUSTER_RUN_2026-10-22.md`): on heat at 3
ranks, greedy uses *less* measured energy than baseline (RAPL 685 J vs
762 J) but its modelled `CARBON_GRAMS` is ~290× higher (244 µg vs 0.85 µg).
The modelled migration cost (`E_BYTE_MIGRATE = 8e-7 J/byte`, D-020) dominates
`TOTAL_ENERGY` and carbon for every balancer that moves data. **Recommendation:**
the paper should use RAPL energy (`REAL_RAPL_ENERGY_JOULES`, measured on all
3 packages) as the energy result, and derive carbon from it, until the model is
recalibrated.

### D-027 · 2026-10-22 · 🟡 α controls approximation depth and the migrate/approximate choice (fixed)
**Update:** with D-020's `(1 − 1/α)` weight, α also changes decisions where the
trade-off is close. WSL, Navier, 4 ranks, locked α: α ≤ 1.5 → 15 migrations / 52
approximations; α ≥ 2 → 11 / 58, divergence 0.02373 → 0.02400. On heat the
migrations are so profitable that α up to 3.5 does not tip them (16 / 80 at
every α).
Phase 4 (proposed, Navier, locked α ∈ {1.0, 1.1, 1.2, 1.5, 2.0} at 3/12/24
ranks) gave identical approximation counts, energy and divergence for every
α. Three causes: approximation did no work in Navier (D-024, fixed), migration
is never chosen (D-020, open), and **`--lock-alpha` did not lock**: the carbon
governor reset `alpha_max` every step and forced α up to 1.5 in carbon-thrift
steps, and the feedback loop then moved α. Fixed: `PerfState.alpha_locked`
stops both governors from touching α.
**Result (WSL harness, proposed, Navier, 4 ranks, locked α, `ALPHA_FINAL` =
requested):** α 1.0 → 3.5 gives wall 26.5 → 24.3 s, approximate-solve energy
0.00127 → 0.00040 (−69 %), divergence 0.03790 → 0.03824 (+0.9 %); monotonic
in between. The sweep now measures a real cost/precision trade-off. Still
open: the *number* of approximations is the same for every α (93), because α
does not change which decision is made (D-020).

### D-028 · 2026-10-22 · ✅ Observation: Zoltan is network-bound by its collectives; interval option added
**Added:** `--zoltan-interval K` (repartition every K steps; default 1 keeps
the original behaviour, `METRIC_ZOLTAN_INTERVAL` records it). WSL check, heat,
8 ranks: K=5 → 4.21 s vs 4.47 s at K=1, 5 vs 19 migrations.

Zoltan was the slowest balancer in every configuration (down to 0.34×, up to
+196 % RAPL energy) while moving only 2–5 MB per run (< 0.5 s at 10 MB/s).
The cost is the collective `Zoltan_LB_Partition` every step over ~300 µs
links, growing with rank count. This is a legitimate result for the paper
(global repartitioning on slow Ethernet), not a bug. Reducing the call
frequency (e.g. every k steps) would be the fair tuning if a reviewer asks.

### D-024 · 2026-10-22 · 🟡 Navier approximation now saves real work (fixed)
**Fix (author's choice, 2026-10-22):** the approximate Navier step caps the
pressure-Poisson SOR solve, which is ~99 % of a step's cost (the 48/96/192
blocks have odd N−1, so the solver never uses multigrid and runs up to 500
SOR iterations to 1e-8). Approximate budget = `NAVIER_APPROX_ITERS / α` =
100/α iterations (floor 20), tolerance 1e-6. `Workload1Config` gained
`pressure_iters`/`pressure_tol` (0 = old defaults, so the solver tests are
unchanged) and `Workload1State.last_pressure_iters`.
Measured on the real solver (90 sub-steps, hot block): 100 iterations is
4.2× (48²) / 5.0× (96²) cheaper per step; divergence rises smoothly as the
budget shrinks (96²: 0.0394 → 0.0408 at 25 iterations); the flow stays stable.
The Navier FLOP/energy model now counts ~7 FLOP/cell per pressure iteration
actually performed (was a fixed 24/cell), and approximate steps are charged
to the approx bucket. 🟡 Navier `TOTAL_FLOPS`/modelled energy are therefore not
comparable with earlier runs.
**Result (WSL harness, 25 steps, seed 7):** proposed vs baseline on Navier
36.0 s → 24.7 s (1.46×) at 4 ranks, 25.3 s → 17.9 s (1.41×) at 8 ranks;
divergence +0.4 %. Heat unchanged (baseline 6.4 s, proposed 4.3 s).

**Before the fix, confirmed on hardware (2026-10-22):** proposed ≈ baseline on Navier at every
rank count (0.98–1.01×, apart from two high-variance points), while it is
the best balancer on heat.

`solve_navier()` only uses the approximation flag to pick a counter
(`blocks_math_approx` vs `blocks_full`); the full Navier step runs either way.
So `proposed` (which approximates instead of migrating) cannot beat baseline
on Navier wall time (observed 34.9 s vs 35.0 s), while it does on heat, where
approximation skips the correction kernel. Either give Navier a cheaper
approximate path (e.g. fewer pressure-Poisson V-cycles) or state in the paper
that the Navier phase measures migration-based balancing only.

### D-023 · 2026-10-22 · 🟡 RL learns from PINN outcomes (fixed)
**Fix:** rank 0 reports cluster-wide cumulative PINN attempts/rejections to the
engine every step (`ai_report_outcome`); each experience row gains
`pinn_att,pinn_rej` (the outcome that followed the decision). Reward for PINN
= 5 × (1 − 2 × rejection rate): +5 if all accepted, −5 if all rejected, 0 if
no attempt; 9-column legacy rows keep +5. The trainer now runs 10 epochs per
trigger (lr 3e-4, was 1 step at 1e-5) of one-step actor-critic with
advantage = normalised reward − critic value (was the raw reward). The
rolling buffer keeps the outcome columns.
**Check (Windows, synthetic log: PINN 80 % of choices, 90 % rejected):** PINN
reward −4.0 vs migrate +5; over 3 triggers P(PINN) 0.969 → 0.942, P(migrate)
0.029 → 0.053; exported ONNX self-contained. WSL hybrid-ai run: all 29 rows have
11 columns; Navier PINN attempts 52, rejections 52. Learning is gradual by
design; "PPO" in the class name is historical (it is not PPO).

**Original finding:**
**Confirmed on hardware (2026-10-22):** hybrid-ai picks PINN in ~29 of 30
decisions (phase 3: 55 PINN, 3 migrate, 0 math-approx) even though the gate
rejected 50 of 95 PINN attempts; Navier PINN acceptance is 0 %. The online
trainer reinforces PINN because PINN always earns +5.

The reward gives PINN +5 regardless of whether the confidence gate rejected
it, and the "PPO" trainer is a single-step policy-gradient update on
normalised immediate rewards (no clipping, no GAE). Fine as a prototype; the
paper should describe it accurately or the trainer should be upgraded.
