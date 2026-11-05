# AGENT_SESSION_LOG — Review and Fix Sessions

Newest first. Each entry: goal, what was found, what changed, how it was
verified, what is still open. Decision rationale lives in DECISION_LOG.md
(IDs D-xxx).

---

## Session 46 · 2026-11-04 · Extensions: advdiff, general bound, certified operation (D-072–D-075)

**Goal (author):** sharpen the novelty and add scale without more machines.
**Done:**
* `--workload advdiff`, validated to first order (D-072).
* Bound table generalised to monotone schemes; heat γ 1 + 35r; per-face
  received q16 error, 12× tighter (D-073).
* `--tolerance ε` with late spending of the error budget (D-074).
* `phase9_campaign.sh` and `scripts/phase9_tables.py` (D-075).

All tested in WSL:
* heat and Navier unchanged bit for bit;
* bound valid and holds in every run;
* campaign dry run.

**Then:**
* Cluster runs of phase 9 (x1–x4, val), then x3b without q16 (D-076).
* Paper revised from the data (7 pages).
* Bibliography verified online; related work widened (climate and PDE codes).
* AMReX 26.10 baseline (D-077), kernel buffer swap (D-078), all three
  campaigns re-run, data replaced, AMReX subsection added (D-079; 8 pages,
  page 8 references only).
* Navier–Stokes error growth and estimate, phase 10 (D-080).
* 48² domain and 1200-step runs, x5/x6 (D-081). Results:
  * E-cores still do not pay at 48 blocks per rank;
  * the speed-ups hold over long runs;
  * the paper is still 8 pages.
* Charm++ baseline (D-082), communication-aware balancers (D-083). The
  16-per-node gap traced to per-step collectives (D-084).
* Decisions every 8 steps (D-085). Bound by neighbour exchange, with one
  final reduction for plain bound runs (D-086). Both are bit-identical
  in WSL.
* Everything re-run on the D-086 binary and data swapped; the old data is
  in `paper/data/pre_d085/` (D-087). Paper text revised; 9 pages.
* Mistakes found and fixed along the way:
  * the first re-run reused old references (fixed by
    `fresh_results_dir`);
  * the Charm++ campaign forced K = 1 (fixed in `charm_campaign.sh`).

**Not done:**
* Venue.
* Acknowledgements.

---

## Session 45 · 2026-11-04 · Phase 8: paper draft (D-071)

**Goal (author):** start phase 8, the paper.
**Done:**
* Copied the phase 0 benchmark and the anomaly evidence into
  `paper/data/`.
* `scripts/make_fidelity_figures.py`: 4 figures, 3 tables, about 70
  number macros, paired statistics as in `phase7_tables.py`.
* `paper/fidelity_paper.tex`, a full draft (5 pages), compiled and checked
  page by page: facts against the code, figure legend and axis fixed,
  table widths fixed.

**Update:** venue IEEE conference, 6 pages. Added the system figure, the
detailed proof step, the overheads table, and a "Which Knob When" section;
exactly 6 pages.

**Not done:**
* Reference verification (entries marked VERIFY).
* Authors, acknowledgements.

---

## Session 44 · 2026-11-04 · Phase 7 campaign (D-070)

**Goal (author):** plan and build the phase 7 campaigns.
**Done:** `phase7_campaign.sh` (E1–E4, validation; per regime, appendable),
`scripts/phase7_tables.py` (paired statistics, CSV + LaTeX tables),
`METRIC_CALIBRATION_S`; D-070.
**Verified (WSL):** dry run of all experiments with 2 seeds and 20 steps.
**Cluster:** 394 runs, none failed. Full system 1.33–1.88× faster, 0.51–0.68×
energy at 2–5e-6, in every setting; diffusion collapses on the slow
network; bound 30/30; carbon −38–44 % (FP32), −29 % (elastic); strong scaling
16 vs 8 per node no gain on the 12 × 12 domain. Data and tables in
`paper/data/phase7/`.

---

## Session 43 · 2026-11-04 · Anomaly: denormals (D-069)

**Goal (author):** debug the q16 + FP64 Navier 16/node slowdown first.
**Done:** diagnosis switches (`SLHLB_FTZ`, `SLHLB_HALO_NOSNAP`,
`SLHLB_DENORM_SAMPLE` with per-block table), `anomaly_check.sh`; after the
cluster run: FTZ + DAZ default, FTZ term in the heat bound; D-069.
**Result:** denormals are the cause (q16 + FTZ 3.98 s = off + FTZ 4.00 s vs q16
5.86 s); E-core rank 29 311 → 70 ns/cell with FTZ; FTZ −24 % kernel time for
FP64 Navier; snap irrelevant.
**Verified (WSL):** heat error and bound unchanged with FTZ; validations
unchanged.

---

## Session 42 · 2026-11-04 · Phase 6: halo compression (D-068)

**Goal (author):** do phase 6 before the campaigns.
**Done:** `--halo-compress fp32|q16` for messages between nodes (encode,
byte receive, decode), compressed-ghost term in the heat bound, metrics,
`SLHLB_HALO_ALL` test hook, `phase6_check.sh` (per regime),
`scripts/phase6_summary.py`; D-068, README.
**Verified (WSL, all messages compressed):** bytes ½ / ¼; heat end-to-end
9.3e-10 / 1.9e-6, bound valid and holding.
**Not verified:** cluster (time in fast and slow regime).
**Cluster:** slow regime best + q16 1.31–2.23× (FP32 blocks alone 1.00–1.22×
there); fast regime compression ~1.00×; bound 60/60. Open: q16 + FP64 Navier
16/node 0.62× (two E-core ranks 2× slower per cell, same work; cause unknown;
zero snap and denormal metric added).

---

## Session 41 · 2026-11-04 · Phase 5: speed placement (D-067)

**Goal (author):** start phase 5.
**Done:** start-up kernel calibration on every rank (concurrent, contention
included); speed-weighted Hilbert partition `domain_create_blocks_w`;
`--placement speed`; `phase5_check.sh`, `scripts/phase5_summary.py`; D-067,
README.
**Verified (WSL, emulated slow ranks):** weights find the slow ranks; heat
1.00 → 0.58 s and Navier 3.45 → 2.18 s without balancing.
**Cluster:** weak-scaling throughput: Navier 16/node speed 1.35× (even 1.14×),
speed + FP32 2.31× of 8/node FP64 at −61 % energy per cell; heat 16/node
still below 8/node; 8/node speed −7–9 % → fallback to even when slowest ≥
0.5× fastest; summary on throughput.

---

## Session 40 · 2026-11-04 · Phase 4: carbon-elastic fidelity (D-066)

**Goal (author):** start phase 4.
**Done:** `--carbon-fidelity` (global knob per carbon band, applied at each
step start), per-band energy metrics, table re-sync after size changes,
`phase4_check.sh`, `scripts/phase4_summary.py` (paired ratios to fp64 per
seed); D-066, README.
**Verified (WSL):** all 6 policies run; heat bound valid for fp64/fp32 mixes;
fp64-clean/fp32-otherwise 0.91 s vs fp64 1.13 s at 4.9e-7; static coarse is a
lower-resolution run (AMR frozen; error 4.5e-2 heat, 0.40 Navier).
**Cluster:** FP32 always −33–46 % carbon at 1–4e-6; fp64-clean/fp32-otherwise
−22–29 %, carbon saving > energy saving in 11/12 cases; bound valid 100 %;
coarse mixes dominated. Logged in D-066.

---

## Session 39 · 2026-11-02 · Phase 3: error bound (D-065)

**Goal (author):** FP32 as default knob, start phase 3.
**Done:** default `--approx-kind fp32`; `--bound` online max-norm bound for
heat (convex FTCS, FP32 rounding (1 + 34r) u M per substep, edge-cell
spreading, refinement 1.5x + 0.5x neighbour, conversions); per-block 5x5
window max; AMR hash; `--bound-limit` guard; `phase3_check.sh`,
`scripts/phase3_summary.py`; D-065, README.
**Verified (WSL):** bound valid and holding in every heat run; about 3,000×
above the measured error (rounding worst case and refinement); AMR hash
matches the reference; the guard trips, but refinements still scale the bound.
**Cluster:** heat bound valid and holding 24/24, AMR match 48/48; bound 51–312×
above measured (3e-6); guard trips at step 33–55 and lowers error 3–7×;
`--bound` costs 3–16 % (extra max pass). Navier measured ≤ 3.8e-7.
**Overhead cut:** block max from the AMR indicator sweep, bound table on the
block-table Allreduce; WSL overhead within noise, bound unchanged and holding.
**Cluster rerun (2026-11-04, deployed over Tailscale):** bound valid and holding
24/24 (heat); overhead now +3.4 % / +1.6 % heat, +6.5 % / +5.9 % Navier
(scalar 3-field max loop; leave `--bound` off for Navier).

---

## Session 38 · 2026-11-02 · Knob epochs (D-064)

**Goal (author):** measure step time to choose the knob.
**Done:** knob epochs of 8 steps scored by rank 0's step time per equivalent
cell; alternate 4 epochs then best with a re-check every 3rd; block
conversion at epoch changes; knob-aware item choice; metrics; D-064, README.
**Verified (WSL):** epochs, scores and conversions work; heat picks FP32 (as
the laptop's wall times say); Navier within noise; one budget-1e-4 run ended
at 4.5e-3 end-to-end (per-block budget is not an end-to-end bound).
**Not verified:** cluster (`phase2_check.sh 4 120`).
**Cluster (120 steps):** heat picks coarse, Navier mostly FP32 (wrong at
budget 1e-2, 8/node), but auto is slower than the chosen knob alone (148
conversions per heat run); FP32 alone is the robust knob. Logged in D-064.

---

## Session 37 · 2026-11-02 · Phase 2 run 3 (D-063)

**Goal (author):** analyse `phase2_results_20261102_120036.tar.gz`.
**Result:** auto still not faster than the best single knob (heat forced 1.22×
/ 1.31× vs coarse 1.55× / 1.61×; Navier forced 1.24× vs FP32 1.37× at 8/node);
Navier error follows the budget; measured block ratios disagree with wall time
(Navier FP32 measures ≥ 1.0 while fastest). Logged in D-063.
**Open:** step-time-based knob comparison, or FP32 default and phase 3.

---

## Session 36 · 2026-11-02 · Network deploy

**Goal (author):** update the package on master and workers over the network
instead of copying it by hand each time.
**Done:** `deploy_cluster.sh` (master: unpack, scp + unpack on every worker at
the same path, `make all` on all nodes in parallel or `--setup`, source
fingerprint check; unpacks with fresh file times so make always rebuilds; runs
from a temp copy because it replaces itself); `push_to_cluster.ps1` (Windows:
package, scp to the master, bootstrap-unpack `deploy_cluster.sh`, run it;
remembers the master address); package entry; README section; `.gitignore`.
**Verified (WSL):** master path end to end (unpack, build, fingerprint, forced
rebuild on redeploy, temp copy removed, errors for non-master / bad package);
worker path with local ssh/scp stand-ins (copy, unpack, build, fingerprint);
PowerShell script parses.
**Not verified:** real SSH between the nodes and from the laptop to the master.

---

## Session 35 · 2026-11-02 · Auto inputs measured (D-063)

**Goal (author):** add measured cost ratios and the coarse probe.
**Done:** per-kind effective ratios from (kernel + shadow) / full cost;
coarse probe in FP32 shadow steps, per-block `err_probe`; allocator uses
both; metrics EFF_RATIO_*, COARSE_PROBES; DECISION_LOG D-063.
**Verified (WSL):** probes run; Navier error follows the budget
(4.4e-4 → 2.2e-4 → 1.1e-4); ratios noisy, miss halo/resize costs.
**Cluster:** auto still not faster than the best single knob; budget sweep now
works for Navier. Cause: upgraded blocks lose FP32 after their budget, AMR
indicator missing from the saving. **Fix 2:** FP32 reserve and demotion to
FP32; AMR time per block in the ratios.
**Not verified:** fix 2 on the cluster.

---

## Session 34 · 2026-11-02 · Phase 2: unified budget (D-062)

**Goal (author):** move on to phase 2 (engine fix parked, kept in memory).
**Done:** `--approx-kind auto` (ratio greedy over FP32, coarse and FP32 →
coarse with effective ratios incl. shadow cost and measured per-kind errors);
per-kind metrics; `phase2_check.sh` with an error-budget sweep; summary order.
**Verified (WSL):** full engine with auto = FP32 choice (error ~1e-9–1e-8);
forced ablation spends the budget between FP32 and coarse.
**Cluster:** full engine auto = FP32 accuracy, not faster; forced heat auto
1.22×/1.35× vs FP32 1.20×/1.33× vs coarse 1.55×/1.63×; forced Navier auto worse
than FP32 (1.25× / 1.5e-2); budgets 1e-3/1e-4 never try coarse (prior).
**Next (proposed):** measured per-kind cost ratios; coarse probe on FP32 blocks.

---

## Session 33 · 2026-11-02 · Engine fix (D-061)

**Goal (author):** fix SL-HLB's engine before phase 2.
**Diagnosis:** phase 1 logs: up to 75 moves and 262 MB migrated per run at 16
per node, halo time ×1.8–4.3; the valuation used average blocks, uniform core
speed, no halo cost and no shared links.
**Done:** block table (one Allreduce), per-rank time per cell, block-level
valuation with destination speed, off-node halo change and per-node link
bytes; the valued block is the one moved; `--plan-model legacy`;
`SLHLB_EMULATE_SLOW` test hook; `engine_check.sh`; summary shows comm and
migrations; DECISION_LOG D-061, README, AGENTS.
**Verified (WSL, one node, emulated slow ranks):** new valuation balances as
well as legacy with fewer moves; all balancers run; `engine_check.sh` runs.
**Not verified:** cluster (the network terms only act between nodes).
**Cluster run 1:** stable (CI ≤ 0.09 s) but almost no moves; legacy faster on
average with bad outliers. Cause: many equally slow E-core ranks, max-load
gain ≈ 0 for small plans. **Fix 2:** speed-aware greedy plan up to 64 moves;
WSL (8 of 16 ranks emulated slow) Navier 3.7–4.5 s vs legacy 6.0–6.7 s.
**Cluster run 2:** fix 2 no better (block model 0.88–1.18×, almost no moves).
**Diagnosis:** memory-bandwidth contention: balanced ranks compute at once and
each runs 50–70 % slower per cell (WSL benchmark Navier 512²: 4.2 → 12.3 ns/cell
from 1 to 8 copies); compute ≈ 1/4 of the step. Added RANKTAB per-rank timers
and `contention_check.sh`. **Next:** cluster contention data, then a
node-bandwidth-aware load model.

---

## Session 32 · 2026-11-02 · Phase 1 cluster results (D-060)

**Goal (author):** analyse `phase1_results_20261102_095726.tar.gz`.
**Result:** approximation only, 4 trials with approximations: FP32 1.46× / 1.18×
(Navier 8 / 16 per node) vs coarse 1.06× / 0.91×; heat coarse faster (1.67× /
1.77× vs 1.30× / 1.43×) at 10^3–10^4× the error; FP32 end-to-end error 2e-8–7e-7.
Trial 3 had a clean grid throughout (carbon gate, no approximation). SL-HLB's
own engine: rare approximations, many migrations at 16 per node, high variance.
**Not verified:** slow network regime.

---

## Session 31 · 2026-11-02 · Phase 1: FP32 knob (D-060)

**Goal (author):** start phase 1 (precision knob in the simulator).
**Done:** `--approx-kind coarse|fp32`; FP32 working copy per block with FP64
halo data; kernels per precision with restrict + omp simd; FP64 same-resolution
shadow error; FP32 blocks keep AMR; FP32 shadow every 16 steps; build `-O3
-march=native -fopenmp-simd`; `phase1_check.sh`, `scripts/phase1_summary.py`,
package entry; DECISION_LOG D-060; README, AGENTS.
**Verified (WSL):** old and new FP64 builds bit-identical (final fields, heat
and Navier); heat/Ghia validation unchanged; FP32 approximation-only: compute
−14 % (heat) / −31 % (Navier) vs FP64, end-to-end error 4e-8 / 8e-8 (coarse:
5e-4 / 3e-4); `phase1_check.sh` runs end to end on one node.
**Not verified:** cluster (P/E cores, timing).

---

## Session 30 · 2026-11-02 · Phase 0 cluster results (D-059)

**Goal (author):** analyse `phase0_results_20261102_092800.tar.gz`.
**Result:** both checks pass. FP32 1.8–1.9× faster on P-cores, 1.9–2.45× on
E-cores, error 5e-8 against 3e-4–3e-3 for coarsening; E/P speed ratio 0.27–0.35;
the unbalanced simulator is slower at 16 than 8 ranks per node (0.78–0.92×).
**Fixed:** empty `bench.csv` header in `phase0_check.sh` (summary tolerates old
archives); `bench_precision` size loop broken by `strtok` in `core_type()`.
**Not verified:** sizes 256/512 on the cluster (bug above); the fix itself on a
hybrid CPU (WSL has no `/sys/devices/cpu_core`).

---

## Session 29 · 2026-11-01 · New direction, phase 0 (D-059)

**Goal (author):** start phase 0 of the "fidelity as a resource" plan.
**Done:** `scripts/bench_precision.c` (FP32 / FP64 / coarsening on the
simulator's stencils, core type per copy), `phase0_check.sh` (cluster: 8 and
16 copies per node, simulator at 8 and 16 ranks per node, archive),
`scripts/phase0_summary.py`, Makefile target, package entry; DECISION_LOG D-059.
**Verified (WSL):** FP32 error 5e-8; 1.9–2.4× faster with -O3 -march=native and
restrict (only 0.8–1.27× at -O2); restrict also makes FP64 Navier 1.9× faster;
package builds, script syntax and summary checked locally.
**Not verified:** cluster (P/E speed ratio, FP32 on i9-12900).

---

## Session 28 · 2026-10-29 · Strategy selection (D-058)

**Goal (author):** learned selection of which strategy to follow over runs of
the same job, analytic engine as one arm; move-time measurement fix.
**Done:** window-level UCB1 prototype tested and rejected (mid-run switching
mis-credits arms). `src/select.{h,c}`: run-level selection over 6 arms per job
context with safe abort, default `--learner select`; `equiv` in the gather
(EXT 11); move timer after the handshake; training runs in the three drivers
(`SLHLB_SELECT_TRAIN`, default 6, `results/select_training.csv`); suite resets
`select_state.txt`; ablation variant `rl-select`. DECISION_LOG D-058; README,
AGENTS, ARCHITECTURE.
**Verified (WSL):** clean build; 12-rank Navier converges to migration only
after 6 exploration runs (2.37–2.67 s vs SL-HLB 2.63 s); abort cuts a bad arm
after 10 steps; driver training + trials run end to end.
**Not verified:** cluster, both regimes.

---

## Session 27 · 2026-10-29 · D-056 runs analysed

**Goal (author):** analyse `…233246` (fast) and `…015910` (slow).
**Done:** analysis/CLUSTER_RUN_2026-10-29.md, DECISION_LOG D-057. No code changed.
**Main results:** SL-HLB best fixed strategy (1.113×) but 3 significant losses
to pure migration (fast Navier); calibrated learner 1.041× (actor-critic
0.766×); in every losing cell a pure strategy wins (myopic per-cycle choice);
learned move cost above the 3× clip (partly a timing bias).

---

## Session 26 · 2026-10-29 · SL-HLB-RL learner replaced (D-056)

**Goal (author):** replace the actor-critic with a learned outcome model.
**Done:** residual LinUCB bandit implemented and tested (WSL, 8-run campaign):
rejected — learned "no action" through overlapping outcome windows. Replaced
by `src/calib.{h,c}`: online ridge regression of measured / predicted move
cost and gain per strategy, attributable per action; SL-HLB-RL decides with
the corrected cost model. `--learner ac` kept. Move time gathered per step
(`mig_time`, EXT 10). Makefile, suite reset, ablation variants `rl-model`,
`rl-ac`; DECISION_LOG D-056; README, AGENTS.
**Verified (WSL):** clean build; both learners and the legacy communication
path run; calibration learns cost ×2.3–2.7, gains 0.2–0.9; speed at parity
with analytic SL-HLB.
**Not verified:** cluster, both regimes.

---

## Session 25 · 2026-10-28 · D-054 runs: dominance check

**Goal (author):** analyse `…193722` (fast) and `…215827` (slow, tc).
**Done:** analysis/CLUSTER_RUN_2026-10-28c.md; D-055. No code changed.
**Main results:** analytic SL-HLB 20/20 not worse than the per-configuration best
single strategy, 8 better; the only fixed strategy above no balancing over
both regimes (1.094× geometric mean, worst 0.85×). RL still weak (collapse).

---

## Session 24 · 2026-10-28 · Two-regime dominance test, D-054

**Goal (author):** analyse the fast (`…130738`) and tc-throttled slow
(`…152308`) runs of the D-053 code.

**Done:** dominance test against the best single strategy
(analysis/CLUSTER_RUN_2026-10-28b.md); WSL traces found the cause of the
two SL-HLB losses (noise gate vs persistent imbalance) and of the RL collapse
(one-step reward, overwritten experience, no guidance); D-054 implemented and
tested in WSL; package rebuilt.

**Main results:** SL-HLB 18/20 not worse than the best single strategy (8
significantly better), 0 losses on the slow network; SL-HLB-RL 0 wins.

---

## Session 23 · 2026-10-28 · Strategy-selecting hybrid (D-053)

**Goal (author):** the hybrid must not lose to its own parts; make SL-HLB
choose per cycle between full migration plans, approximation and no action
with the measured cost model, extend SL-HLB-RL to the same action set, test
in WSL, package for a cluster run. The author extended the deadline by a
month and asked for a robust, novel hybrid that dominates.

**Changed:** `src/slhlb_sim.c` (plan evaluator, strategy choice, block-level
noise, RL state, strategy metrics, verbose plan trace), `src/domain.h`
(`cost_var`), `src/ai_engine.{h,cpp}` (7 → 5), `ai_models/rl_agent.py`,
`init_policy.py` (regenerated neutral policy), `scripts/online_trainer.py`,
`plot_hybrid_ai_deep_dive.py`, `network_regime.sh` (new), `package_cluster.py`;
DECISION_LOG D-053; README, AGENTS.

**Found on the way:** the D-049 noise gate blocked almost every plan (load
variance inflated by our own moves); replaced by block-level timing noise.

**Verified (WSL):** clean build; all balancers run; strategy choices traced;
migration-only physics unchanged; trainer round trip with the new format.
**Not verified:** cluster behaviour in either network regime.

---

## Session 22 · 2026-10-28 · Final run analysis, architecture freeze, paper

**Goal (author):** analyse the run on the new network
(`cluster_results_20261028_114130.tar.gz`), assess where the project stands,
define the end goal and proceed towards it (submission date close).

**Done:** `analysis/CLUSTER_RUN_2026-10-28.md`; DECISION_LOG D-051 (network
change), D-052 (freeze + paper); `paper/` with data copies,
`scripts/make_paper_figures.py` (6 vector figures, 3 tables, number macros;
palette validated, hatching for print/CVD), `paper/slhlb_paper.tex`
(compiled, 6 pages, no LaTeX warnings). A review pass corrected three claims
that overstated the data (fast-network comparison with migration baselines,
RL "fastest in several configurations", conclusion counts).

**Main results:** 1005/1005 runs OK; fast network makes migration
competitive for Navier; error budget gives a monotonic trade-off; D-050
+5–23 % same-run; strong scaling to 24 ranks; RL converges; carbon budget
shifts approximation as designed, CO₂ mixed.

---

## Session 21 · 2026-10-24 · Communication: aggregation, overlap, fused collectives

**Goal (author):** implement overlapped halo exchange, per-rank message
aggregation and one combined collective per step; measure on WSL before the
next cluster run. Context: the author wants the best architecture and does
not need to keep features of the first paper.

**Changed:** `src/domain.{h,c}` (aggregated split exchange
`domain_exchange_begin/_progress/_end`, table sync with a piggy-backed flag,
halo message counter; legacy per-face exchange removed, reproduced by
`--aggregate 0`); `src/solvers.{h,c}` (`*_update_part` interior/ring
kernels, scratch buffers); `src/slhlb_sim.c` (overlapped `solve_substep`,
fused allgather, replicated decisions, switches, metrics);
`run_paper_experiments.py` (ablation `legacycomm`, `baseline-legacycomm`);
DECISION_LOG D-050; README, ARCHITECTURE, FLOW.

**Verified (WSL):** clean builds, no warnings; 48/48 bit-identical final
fields vs legacy mode; all balancers finish with replicated decisions,
migration-only physics identical; Ghia/heat validation unchanged; halo
messages −45 %; wall time within ±5 % (shared memory and TCP loopback); first
overlap version without `MPI_Testall` was 2–8 % slower (fixed).
**Not verified:** the gain on the 300 µs cluster network (needs the run;
the ablation's comm A/B covers it). `tc netem` latency emulation was not
possible (needs sudo in WSL).

---

## Session 20 · 2026-10-24 · Carbon-aware accuracy budget, noise gate, 6-rank ablation

**Goal (author):** implement D-048 and D-049 and add a 6-rank ablation point.

**Changed:** `src/slhlb_sim.c` (new governor: clean-grid hold, carbon-scaled
start threshold, fixed restore cap, no permanent ban, α window; `oldcarbon`
ablation; load EMA + noise gate; spread trace windows; new metrics);
`run_paper_experiments.py` (variants `oldcarbon`, `nogate`; `hyst3` dropped);
`analyze_paper.py` (CO₂, coarse block-steps per carbon band, gated columns);
`run_cluster_suite.sh` (ablation at 2, 4, 16 ranks/node); DECISION_LOG D-048,
D-049 applied; README, FLOW, AGENTS.

**Iterations (WSL):** first version with a permanent ban moved approximation
*out* of dirty periods (budgets spent while clean); dynamic eligibility then
caused coarse/fine churn (11 vs 3 restores); fixed restore cap fixed it. Found
that trials shared one trace window (offset = seed mod length).

**Verified (WSL):** clean builds; Ghia unchanged; 6 balancers × 2 workloads
exit 0, migration-only physics identical; noise gate 84 → 3 migrations; carbon
modes over 5 windows as in D-048; ablation driver 11 variants.
**Not verified:** CO₂ and timings (cluster only).

---

## Session 19 · 2026-10-24 · Analysis of the budget / pinned / 5-trial run

**Goal (author):** analyse `cluster_results_20261023_224152.tar.gz`.

**Done:** `analysis/CLUSTER_RUN_2026-10-23e.md` (ladder with 95 % CIs,
best-config baselines, strong scaling, ablation, carbon); DECISION_LOG
measured effect of D-046/D-047, new D-048 (carbon governor) and D-049
(migration into a loss on homogeneous cores). No code changed.

**Main results:** 815/815 runs OK; final Navier error ≤ 7.8 × 10⁻⁴ everywhere;
proposed significantly faster at 3, 6, 48 ranks and slower at 24; migration
baselines below 1× in their best configuration; strong scaling peaks at 6
ranks; the carbon governor raises emissions.

---

## Session 18 · 2026-10-23 · Error budget, best-config baselines, pinned timing

**Goal (author):** accumulated-error budget (D-046), hysteresis back to 1
with best-config baselines (D-043), pinned timing with at most 16 ranks per
node (D-047), larger strong-scaling domain.

**Changed:** `src/domain.h` (`err_acc`, `MAX_LOCAL_BLOCKS` 96),
`src/slhlb_sim.c` (`--error-budget`, budget restore, `err_acc` migrates,
hysteresis default 1, new metrics); `scripts/mpi_launch.py` (`--bind-to
core`, `split_label`); both ladder drivers (labels → hysteresis);
`run_paper_experiments.py` (strong domain 12 × 12 × 256², lmax 1; ablation
`hyst3` and budget variants); `analyze_paper.py` (labels from metadata,
best-configuration table); `cluster_env.sh` (`--bind-to core`);
`run_cluster_suite.sh` (16 ranks/node cap, `*-h3` ladder balancers, strong
domain); DECISION_LOG D-043/D-046/D-047 applied; README, FLOW, AGENTS.

**Verified (WSL):** clean rebuild; budget sweep with forced approximation
(Navier final L2 1.1 × 10⁻¹ → 1.6 × 10⁻⁴ as the budget shrinks, time 1.97 → 3.65 s);
both ladder drivers with all 9 labels; strong mode at 3/6 ranks (new
domain 3.3× more cell updates, similar halo bytes); ablation 10 variants ×
2 workloads; best-configuration table rendered; references cleaned.
**Not verified:** `--bind-to core` placement on the cluster (WSL accepts the
flag); timings.

---

## Session 17 · 2026-10-23 · Analysis of the paper-experiment run

**Goal (author):** analyse `cluster_results_20261023_165156.tar.gz`.

**Done:** `analysis/CLUSTER_RUN_2026-10-23d.md`; reproduced the hysteresis
overshoot in WSL (greedy 77 → 160 moves; fixed threshold and cooldown variants
probed in a scratch copy, nothing changed in the project); DECISION_LOG D-043
re-opened, D-046 and D-047 added. No code changed.

**Main results:** 447/447 runs OK; no error spikes (D-041); migration-only
balancers exactly 0 final error (D-044); final Navier error up to 10 % from
time spent coarse while per-step errors stay ~10⁻⁴; approximation, not
migration, gives the gains; hysteresis made greedy/diffusion worse; no strong
scaling past 6 ranks for the 9 × 9 domain; RL not converging; cv up to 69 %.

---

## Session 16 · 2026-10-23 · Paper experiments

**Goal (author):** end-to-end accuracy vs a full-resolution run, a
strong-scaling phase, ablation variants, and hysteresis for the migration
balancers, before the next run.

**Changed:** `src/slhlb_sim.c` (`--hysteresis`, `--ablation`, `--ref-out/--ref-in`,
`final_fields()`, new metrics); `scripts/mpi_launch.py` (reference helpers,
`run_one`); `run_workload1_experiments.py`, `compare_baselines.py` (baseline
first, references); new `scripts/run_paper_experiments.py` (strong / ablation)
and `scripts/analyze_paper.py` (tables + two figures);
`run_cluster_suite.sh` phases 5–6, paper analysis, `results/ref` cleanup;
DECISION_LOG D-042 (applied), D-043, D-044, D-045; README, FLOW, AGENTS.

**Verified (WSL):** clean build; migration-only balancers give exactly 0
final error vs baseline; all six balancers through both ladder drivers with
references; strong mode 3/6/12 ranks × 2 workloads; ablation 9 variants × 2
workloads; `analyze_paper.py` writes the report and both figures (checked
visually); suite `bash -n` clean; reference files removed after use.
**Not verified:** on the cluster; RAPL energy columns (no RAPL in WSL).

---

## Session 15 · 2026-10-23 · Third cluster run (100 steps), event fix

**Goal (author):** analyse `cluster_results_20261023_134813.tar.gz`; explain
why time grows with rank count; assess novelty for a research paper.

**Done:** analysis in `analysis/CLUSTER_RUN_2026-10-23c.md`. Found and fixed the
remaining error spikes (D-041: event not applied to the saved fine copy),
verified in WSL. Recorded D-042 (weak vs strong scaling).

**Main results:** 231/231 runs OK; intra-node bandwidth 10.7 GB/s measured;
proposed now migrates within nodes but over-migrates at 24 ranks; hybrid-ai
best at 24–72 ranks (1.02–1.59×, mostly same-node moves); online RL reward not
converging; weak-scaling throughput falls with rank count.

**Open:** D-037 hysteresis, D-042 strong-scaling phase, RL convergence,
paper-level additions (see the reply of this session).

---

## Session 14 · 2026-10-23 · D-040 intra-node bandwidth

**Goal (author):** measure intra-node bandwidth and use it for same-node moves
in proposed before the next run.

**Changed:** `src/slhlb_sim.c`: `init_topology()` measures `g_intra_bw` on the
first same-node rank pair; `proposed_decision()` uses it when source and
target share a node; topology line and `METRIC_NET_INTRA_BANDWIDTH_MBPS`.
DECISION_LOG D-040 applied; AGENTS.

**Verified (WSL):** clean build; Ghia unchanged; heat/navier × baseline/
proposed/hybrid-ai at 8 ranks exit 0; intra bandwidth 3.3–7.8 GB/s.
**Not verified:** the multi-node probe path (needs the cluster).

---

## Session 13 · 2026-10-23 · D-038 error measurement, D-039 hybrid-ai target

**Goal (author):** investigate and fix the first-step error measurement, and
make hybrid-ai's migrate target placement-aware, before the next run.

**Investigation:** added `SLHLB_SHADOW_DEBUG` (three shadow variants per
sample). Found: injection prolongation overstates the error (~30× on first
steps); spikes come from blocks with no signal (norm ~10⁻²⁰); restored and
refined blocks were filled by injection.

**Changed:** `src/domain.{h,c}` (`prolong_field`, conservative linear in
`block_resize`, `fine0` in Block), `src/solvers.{h,c}` (`block_make_shadow`
modes, error floor, `solver_set_error_scale`), `src/slhlb_sim.c` (fine data
saved at coarsening, shadow mode selection, debug output, error scale at init,
hybrid-ai same-node target, `METRIC_ACTION_MIGRATIONS_LOCAL`); DECISION_LOG
D-038 (applied), D-039, D-040 (open); AGENTS, README.

**Verified (WSL):** clean build; Ghia and heat validation unchanged; 8-rank
heat/navier × 6 balancers exit 0, physics identical for migration-only
balancers, heat conservation unchanged; Navier max error ≤ 2.2 × 10⁻² (was up
to 0.94); hybrid-ai picks same-node targets (all local on one machine).
**Not verified:** the cross-node fallback of the hybrid-ai target (needs the
cluster).

---

## Session 12 · 2026-10-23 · Analysis of the second cluster run

**Goal (author):** analyse `cluster_results_20261023_115049.tar.gz` (first
run with D-035 placement and the D-036 error limit).

**Done:** compared all 216 benchmark rows and the α sweep with the 10:35
run; wrote `analysis/CLUSTER_RUN_2026-10-23b.md`; added D-038 and the measured
effect of D-035/D-036 to DECISION_LOG. No code changed.

**Main results:** 231/231 runs OK; validation identical; placement made the
baseline 1.4–5.3× faster and cut the suite from about 60 to about 35 min;
proposed fastest in 8 of 12 configurations (never migrates); the error limit
is enforced (reverts = over-limit samples), but first-step sampling shows that
the earlier error statistics were biased low; hybrid-ai fell further behind
(its cross-node migrations); diffusion gained the most from placement.

**Open:** D-037 (longer runs), D-038 (first-step error), hybrid-ai migrate
target aware of placement.

---

## Session 11 · 2026-10-23 · Contiguous placement and hard error limit

**Goal (author):** implement D-035 (contiguous rank placement) and D-036 (hard
error limit) before the next run.

**Changed:** `scripts/mpi_launch.py` (`map_by()`), `cluster_env.sh`
(`map_args`, `--map-by node` removed from `MPI_ARGS`), `run_cluster_suite.sh`,
`test_cluster_network.sh` (all mpirun calls); `src/domain.h` (per-block
`err_measured`, `err_last`, `approx_ban_until`), `src/slhlb_sim.c` (first-step
shadow for new approximations, revert + 16-step ban above the limit, refused
approximations not counted, three new metrics); docs (DECISION_LOG,
ARCHITECTURE §3, AGENTS, README).

**Verified (WSL, package built and extracted under $HOME):** clean build;
heat/navier × baseline/proposed/hybrid-ai at 6 ranks exit 0; Navier 12 ranks
with limits 0.001 / 0.005: reverts = over-limit samples in every run;
`map_by` gives ppr:1/2/4/6/8/16/24 for 3/6/12/16/24/48/72 ranks; Open MPI
accepts `-n` below ppr × nodes (truncates); all shell scripts pass `bash -n`.
**Not verified:** multi-node placement (needs the cluster); the effect on wall
time.

---

## Session 10 · 2026-10-23 · Analysis of the first v6 cluster run

**Goal (author):** analyse `cluster_results_20261023_103536.tar.gz`; ignore the
515 s trial at 10:04 (router switched off).

**Done:** summarised all 231 runs (outlier excluded: Navier greedy 72 ranks
trial 2), computed cross-node face shares for both rank placements, wrote
`analysis/CLUSTER_RUN_2026-10-23.md`, filled docs/VALIDATION.md §4, added
D-035–D-037. No code changed.

**Main results:** Phase 0 on the cluster matches WSL exactly; 0 failures;
proposed is fastest in 11 of 12 configurations (Navier 1.50–1.90× and
31–48 % less RAPL energy at 3–12 ranks) but only by approximating; the runs
are communication-bound (97–99.8 %) mainly because of round-robin placement;
migration-based balancers lose everywhere; the error limit is exceeded at
12 ranks; hybrid-ai learned to stop migrating (reward −25.8 → ≈ −1).

**Open:** D-035 placement, D-036 hard error limit, D-037 hysteresis / longer
runs; author to decide before the next run.

---

## Session 9 · 2026-10-22 · v6: replace every simulated component with measured ones

**Goal (author):** "implement everything missing from calling it actually
real before the next major run". Author's choices: artificial-compressibility
Navier–Stokes, approximation = one AMR level coarser, drop PINN, real carbon
data (UK National Grid ESO trace, source approved before download).

**Audit before the change:** real were timing, network and migrations; RAPL
covered packages only; synthetic were the heat kernel, the L2 error formula,
the sine carbon signal, PINN/GNN, the RL pre-training, the geometry; load was
predicted; there was no inter-block coupling; Navier–Stokes was a scaffold.

**New code:** `src/domain.{h,c}` (blocks, Hilbert partition, halo exchange,
AMR resize), `src/solvers.{h,c}` (heat, artificial-compressibility NS,
indicators, events, shadow error), `src/energy.{h,c}` (RAPL domains, carbon
trace); `src/slhlb_sim.c` rewritten (v6 main loop, measured-load decision
engine, migration of multi-field blocks, `--validate ghia|heat`);
`src/ai_engine.{h,cpp}` RL-only; Zoltan wrapper on real coordinates/weights;
`ai_models/init_policy.py`; `scripts/online_trainer.py` (measured reward);
`scripts/plot_hybrid_ai_deep_dive.py` rewritten; `analyze_workload1.py`
cleaned; `run_cluster_suite.sh` Phase 0 validation + neutral policy reset;
`data/carbon_trace_uk.csv`; docs/VALIDATION.md; Makefile targets.

**Verified (WSL, Open MPI 4.1.6):**
* Ghia: u RMS 0.0017, v RMS 0.0042 (128², 4 ranks); heat L2 5.7 × 10⁻⁴.
* Identical results on 1/2/4/8 ranks (halo exchange exact).
* Balancer matrix heat/navier × 4/8 ranks × 6 balancers: 24/24 exit 0; physics
  diagnostics identical for all migration-only balancers; heat conservation
  error ≤ 1.3 × 10⁻⁴ including AMR and approximation.
* Package end to end: build, validations, all three drivers through
  mpi_launch, hybrid-ai 60 steps with online-learning triggers, every
  analysis script, deep-dive report shows only computed values.
* Online trainer (Windows PyTorch) on the real experience log: measured
  rewards, policy moves away from neutral.

**Not verified:** anything needing the cluster: 100 Mbit/s network
behaviour, RAPL/psys domains, run time per suite at 72 ranks.

**Next:** redeploy to all nodes (sources changed), setup, health check, suite
(Phase 0 validates on the cluster).

---

## Session 8 · 2026-10-22 · All open items completed before the next cluster run

**Goal (author):** finish every proposed change before the next major run.

**Changes (all in DECISION_LOG):**
* D-020: measured time-based migrate-vs-approximate engine with `(1 − 1/α)`
  precision price; `--cost-model legacy` keeps the old engine.
* D-021: fixed 2 sub-steps per cycle (`--substeps N|adaptive`).
* D-007 caveat: rotating hotspot injection (`--hotspots rotate|all`).
* D-028: `--zoltan-interval K` (default 1).
* D-023: PINN outcomes logged with each RL decision; outcome-aware reward;
  trainer uses advantage, 10 epochs per trigger.
* D-026: `METRIC_CARBON_GRAMS_RAPL`; analysis scripts report RAPL energy;
  bar-chart overlap fixed.
* Every run now records its settings (`METRIC_SUBSTEPS`, `_COST_MODEL`,
  `_HOTSPOTS`, `_ZOLTAN_INTERVAL`).

**Verified:** WSL matrix (heat + Navier × 4/8 ranks × 6 balancers + legacy
flags + Zoltan interval): 26/26 runs exit 0. Proposed now migrates and
approximates (heat 2.2×/1.5×, Navier 2.1×/1.5× vs baseline at 4/8 ranks).
Trainer on a synthetic rejected-PINN log moves the policy away from PINN.
Analysis scripts run cleanly on the real 2026-10-22 cluster results.

**Not verified:** anything that depends on the 100 Mbit/s network or RAPL
(both only exist on the cluster).

**Next:** redeploy to all nodes, rerun setup (sources changed), health check,
then the full suite. Earlier results are not comparable (🟡 items).

---

## Session 7 · 2026-10-22 · D-024: real Navier approximation; α lock fixed

**Goal (author):** give Navier a genuinely cheaper approximate path so
`proposed` and the α sweep become meaningful.

**Diagnosis:** the pressure-Poisson SOR solve is ~99 % of a Navier step (up
to 500 iterations; multigrid never applies to the 48/96/192 blocks). A probe
on the real solver measured cost vs accuracy per iteration budget.

**Changes:** `src/workload1_solver.{h,c}`: `pressure_iters`/`pressure_tol`
budget (0 = old behaviour) and `last_pressure_iters`; `src/slhlb_sim.c`:
approximate Navier steps use 100/α SOR iterations (floor 20), FLOP/energy
model counts actual pressure iterations, approx steps charged to the approx
bucket; `--lock-alpha` now truly locks α (carbon governor and feedback loop
no longer move it, `PerfState.alpha_locked`).

**Verified (WSL harness):** proposed on Navier 1.46× (4 ranks) / 1.41× (8 ranks)
faster than baseline, divergence +0.4 %; heat unchanged; locked-α sweep
monotonic (α 1.0 → 3.5: −8 % wall time, −69 % approximate-solve energy,
+0.9 % divergence). Details in DECISION_LOG D-024, D-027.

**Next:** sources changed, so redeploy to all three nodes and rerun
`cluster_node_setup.sh` (rebuild) before the next suite run.

---

## Session 6 · 2026-10-22 · First complete cluster run analysed

**Input:** `cluster_results_20261022_154427.tar.gz` (`run_cluster_suite.sh 3 30`,
after moving the cluster addresses to the `cl0` macvlan cards).

**Outcome:** 231/231 runs succeeded across phases 1, 2 and 4; phase 3 ran the
online-learning loop end to end (4 triggers, 4 trainer runs, 4 reloads, no
overlap). RAPL read on all 3 nodes in every run. Network ~280 µs / ~10 MB/s.

**Findings** (full tables: `analysis/CLUSTER_RUN_2026-10-22.md`):
proposed is the best balancer on heat (1.21–1.29×, 17–22 % less RAPL energy
at 3/6/12/48 ranks); greedy is best on Navier (1.15–1.22×); Zoltan is the
worst everywhere (D-028); hybrid-ai degenerates to "always PINN" (D-023);
the α sweep is flat (D-027); modelled carbon contradicts RAPL (D-026);
D-020, D-021 and D-024 confirmed on hardware.

**Fix:** `METRIC_AVG_CPU_UTIL` (printed as `69.80%`) was stored as text, so
CPU utilisation was missing from every result; both parsers now strip `%`.

**Doc corrections:** ARCHITECTURE RAM (15 GiB per node, measured).

---

## Session 5 · 2026-10-22 · First suite attempt: node 2 changed IP

**What happened:** `run_cluster_suite.sh 3 30` failed every run in ~3 s
with exit 255. The runner logs showed only `-----` (the last line of Open
MPI's error box). A one-trial diagnostic showed the cause: node 2 had
moved from `.66` to `.107` (DHCP), so `ssh … No route to host`.

**Changes:** `cluster_hosts` node 2 → `172.1.46.107` (+ note on fixed IPs);
`stderr_summary()` and a one-trial diagnostic `__main__` in
`scripts/mpi_launch.py`; all three runners print the real error lines;
ARCHITECTURE/DECISION_LOG updated (D-025). No results were produced by
the failed attempt.

**Follow-up:** node 2 then moved again to `.116`. The workers' machine-ids
differ, so the cloned-image theory is ruled out; node 2 just keeps
re-acquiring its DHCP lease.

**Also added:** `run_cluster_suite.sh` and `test_cluster_network.sh` copy
all their output (stdout + stderr) to `results/logs/<name>_<timestamp>.log`
via `tee`, so a failed run can be shared as one file.

**Root cause found:** the D-Link's DHCP is disabled; it only switches, and
the `172.1.46.x` addresses come from the college DHCP server. Decision
(D-025): a private static cluster subnet `192.168.250.0/24` as a second
address on each NIC. `cluster_hosts` now lists `192.168.250.1/.2/.3`;
README has a "Fixed cluster addresses" section with the `nmcli` steps;
ARCHITECTURE network diagram redrawn (college uplink → D-Link LAN 1,
master LAN 2, workers LAN 3/4).

**Then:** with `192.168.250.1–3` added, SSH and steps 1–4 of the health
check passed, but the 6-rank smoke test hung: Open MPI only sees a card's
first (college) address and rejected connections arriving from the private
one. Fix: MPI pinned by card name (`MPI_IF`, auto-detected) in
`cluster_env.sh` and `scripts/mpi_launch.py`; health check verifies card
names match across nodes (D-025 follow-up). Verified in WSL: detection and
override agree between shell and Python. The two-address case itself could
not be reproduced there (no sudo in WSL); it needs the rerun on the cluster.

**Then:** card-name pinning (`eno1`) hung the same way. Nodes disagreed on
which of `eno1`'s two addresses Open MPI saw first (order depends on when
each was added). Final fix: the private address moves to its own macvlan
card `cl0` (README steps updated). The health check now fails early if the
cluster card has more than one IPv4 address. Checked in WSL: detection
reports 2 / 1 / 0 addresses correctly for the three cases.

**Open:** author creates `cl0` on all three nodes, reruns
`test_cluster_network.sh`, then the suite.

---

## Session 4 · 2026-10-22 · First run on the real cluster (health check)

**Run by the author on the master:** `cluster_node_setup.sh` (all nodes),
`setup_cluster_ssh.sh`, `test_cluster_network.sh`. All 5 health checks
passed: Open MPI 4.1.2 and source fingerprint `f2e009fb41031c8d` identical on
all three nodes, RAPL readable, Zoltan moved blocks across the Ethernet link
with no hang (3 steady-state + 3 warm-up migrations, 6 ranks, 8 steps).

**Facts learned and fixed in the docs:**
* Network is 100 Mbit/s (old router): ~300 µs latency, ~10.4 MB/s.
* CPUs are i9-12900 (8P+8E, 24 threads), not i9-10900X: `cluster_hosts`
  restored to `slots=24` (D-014 corrected); capacity 72 slots.
* Both workers are named `ritadmin`; kept by the author's choice.
* Master has Docker/minikube interfaces; subnet pinning keeps MPI off them.

**Next:** author runs `./run_cluster_suite.sh 3 30`.

---

## Session 3 · 2026-10-22 · Navier–Stokes refinement criterion

**Goal:** give the Navier phase real load imbalance (open item from Session 2).

**Diagnosis:** the lid-driven-cavity solver pins each block's top row to
u = 1 (data 1000) next to an interior of ~10, so the heat refinement test
fired on every Navier block at step 0.

**Changes:** `navier_should_refine()` + `NAVIER_REFINE_THRESHOLD = 0.01` in
`src/slhlb_sim.c` (interior velocity range, rim N/8); `should_refine()` now
takes the workload. Threshold calibrated with a standalone probe on the real
solver (uniform/hot/hotspot blocks, 48² and 96², 150 sub-steps).

**Verified (WSL harness, 4 and 8 ranks, heat + navier, 6 balancers, 24 runs):**
all exit 0; heat results unchanged; Navier pressures now vary over time and
every balancer acts (numbers in DECISION_LOG D-007).

**Open:** D-024 (approximation saves no work in Navier); hotspot saturation
by about step 24 (D-007 caveat).

---

## Session 2 · 2026-10-22 · D-007 option 1 (workload-driven imbalance)

**Goal:** apply the author's choice for D-007: a zero-flux boundary and the
`uniform` speed model.

**Changes:** `gv()` in `src/slhlb_sim.c` mirrors the edge cell instead of
returning 0; default `--speed-model` is `uniform` (`legacy` kept for
reproduction only); README, ARCHITECTURE, `run_cluster_suite.sh` updated.
ARCHITECTURE updated for the author's new node-2 IP (`172.1.46.66`).

**Verified (WSL harness, 4 and 8 ranks, heat + navier, 6 balancers, 24 runs):**
all exit 0. The heat workload now has real, time-varying imbalance and every
balancer acts (details and numbers in DECISION_LOG D-007). Navier–Stokes
still refines every block to 192² at step 0, so it has no imbalance;
recorded as open in D-007.

**Open:** Navier refinement criterion (D-007); hotspot injection saturates
all blocks by about step 24 (D-007 caveat). Earlier cluster results are not
comparable with runs after this change.

---

## Session 1 · 2026-10-22 · WSL2 → bare-metal cluster review

**Goal:** full analysis of the codebase for the 3-node bare-metal cluster;
fix bugs, network, race and synchronisation issues; write the five project
docs; remove leftovers from the WSL2 version.

### 1. Verdict on the starting state

| Area | State found | Severity |
|---|---|---|
| Baseline comparison | `diffusion` and `greedy` were no-ops (= `baseline`); no balancer moved a single byte at 4 ranks | Critical: invalidates comparisons |
| Migration protocol | Could deadlock (full receiver / empty sender) once payload > TCP eager limit | Critical on real network |
| Zoltan | Zero-block rank skips collective → hang; only rank 0's exports used; wrong block sent; context rebuilt every step | High |
| Network model | WSL2 vSwitch constants + fake latency matrix; remote ranks slept 300 µs per migration (env var not forwarded) | High |
| Imbalance source | Only the fake "rank 1 = 2× faster"; every block refines to 192² in 2 steps | Research-level (D-007) |
| Feedback optimiser | ΔT computed from a cumulative clock → always "regression" | High (changes results) |
| Carbon metric | Quadratic over-count; baselines reported 0 g | High (changes results) |
| RL | Load feature saturated (`s_load = 0.9` in every sample); unseeded RNG; every rank reloaded ONNX every 5 steps; concurrent trainers; non-atomic model writes | High |
| Cluster scripts | Subnet hard-coded ×6; UCX could bypass NIC pinning; `slots=24` on 20-thread CPUs; `make clean` in setup wiped results; CRLF sources | Medium |
| Working | Build, basic MPI collectives, Navier–Stokes solver, analysis/plot scripts, SSH/firewall setup flow | — |

### 2. Changes applied

* **Simulator** (`src/slhlb_sim.c`): measured topology (D-002), handshake
  migration (D-003), unified move plan for all balancers (D-004), Zoltan fixes
  (D-005), per-cycle ΔT (D-006), `--speed-model` (D-007), carbon (D-008), RL
  state (D-009), seeding (D-010), rank-0-only RL and mtime reload (D-011),
  RAPL wrap (D-019), `METRIC_MIGRATIONS_WARMUP`, `METRIC_SEED`, `METRIC_NODES`,
  `METRIC_NET_*`, `SLHLB_VERBOSE` gate, auto-create `results/`.
* **Balancers:** `src/balancers.h` (new), `greedy_balancer.c`,
  `diffusion_balancer.c` rewritten as pure planners.
* **Zoltan:** `src/zoltan_wrapper.c` collective-safe, proper frees.
* **AI engine:** `src/ai_engine.cpp`: honours model path, mtime reload,
  single ORT env, honest heuristic labelling, GNN stand-in picks the heaviest block (D-012).
* **Online trainer:** `scripts/online_trainer.py`: absolute paths, atomic
  writes, self-contained ONNX. `ai_models/rl_agent.onnx` converted to a
  self-contained file (weights verified identical).
* **Launch:** `scripts/mpi_launch.py` (new) used by all three Python runners;
  `cluster_env.sh` (new) used by all shell scripts (D-013).
* **Scripts:** `cluster_node_setup.sh`, `setup_cluster_ssh.sh`,
  `test_cluster_network.sh`, `run_cluster_suite.sh` (now takes `[PHASES]`),
  `watch_cluster.sh` (per-node load) rewritten; `cluster_hosts` slots → 20.
* **Build:** `Makefile`: C++17, rpath, header deps, safe `clean` (D-015/16).
* **Packaging:** `package_cluster.py` (new; replaces `package_for_baremetal.py`).
* **Docs:** README.md (rewritten), ARCHITECTURE.md, FLOW.md, AGENTS.md,
  DECISION_LOG.md, this file.

### 3. Clean-up

Moved to `D:\MSRIT\Sem 7\mca_project_legacy_backup_2026-10-22\` (recoverable):
old top-level WSL2 project (Makefile, `slhlb_sim.c`, `run_experiments.py`,
`validate_accuracy.py`, `plot_results.py`, roadmap/analysis/changelog docs,
`slhlb_framework.zip`); superseded READMEs and guides; single-node scripts
(`baremetal_setup.sh`, `run_baremetal_suite.sh`, `run_cluster_phases_3_4.sh`,
`package_for_baremetal.py`); WSL2 pipeline scripts (`run_experiments.py`,
`run_paper_pipeline.py`, `finalize_phase1.py`, `generate_plots.py`,
`analysis/plot_results.py`); `docs/zoltan_setup.md`; May plots; duplicate root-level
models and result JSON/CSVs; result tarballs; the old external-data ONNX files.

Deleted (re-downloadable or regenerated): `venv/` (5.6 GB WSL Linux venv),
`libtorch/` + zip (unused: build uses ONNX), ONNX Runtime 1.16.3, the unpacked
1.18.0 directory (the `.tgz` ships and setup extracts it), compiled binaries,
`__pycache__`, old package archives, an empty `{src,scripts,…}` directory
left by a failed brace expansion, empty `mca_project/results/`.

Kept: `paper/`, `PP_IEEE_444.pdf`, `4-1_1705.pptx`, `results/` (latest runs),
`results_archive/` (both 2026-10-12 single-node bare-metal runs).
Project size: ~6.9 GB → 8.5 MB.

### 4. Verification (WSL Ubuntu, Open MPI 4.1.6, 16 logical CPUs, single machine)

WSL was used **only** as a compile-and-run harness. Cross-node behaviour
(real TCP, eager limits, measured GigE numbers) still has to be confirmed
with `./test_cluster_network.sh` on the cluster.

* Original code, 4 ranks × 6 balancers: 0 migrations / 0 bytes for every
  balancer; `diffusion` = `greedy` = `baseline`.
* Fixed code, 2/8/12 ranks × heat/navier × 6 balancers (36 runs, 25 steps,
  90–300 s timeout each): all exit 0, no hangs. Zoltan: up to 10 steady-state
  migrations (2.9 MB) per run; hybrid-ai: 2–3; greedy/diffusion migrate during
  warm-up (now visible as `METRIC_MIGRATIONS_WARMUP`).
* Online trainer run against real `experience.csv`: produces a self-contained
  ONNX that the C++ engine loads; `flock` trigger path and log appends work
  without blocking the simulation.
* Package built on Windows and extracted in WSL: no CRLF, 0755 scripts, all
  `bash -n` clean, `cluster_env.sh` parses the real hostfile (3 nodes, 60
  slots, 172.1.46.0/24), build OK, binary resolves `libonnxruntime` through
  rpath with no `LD_LIBRARY_PATH`, the Python runner drives mpirun through
  `mpi_launch.py` with a hostfile (seeds 1000/1001 recorded per trial).
* `make clean` leaves `results/` intact; rank 0 creates `results/` if missing.

### 5. Open items for the author

1. **D-007:** choose the imbalance source. Decided in Session 2: zero-flux + `uniform`.
2. **D-020:** energy-model units mean `proposed` never migrates.
3. **D-021:** use `--substeps` for scaling plots.
4. **D-014:** confirm node 2's IP. Resolved: author set `172.1.46.66`.
5. **D-022:** consider moving the LAN to a private subnet.
6. Re-run the full suite on the cluster: earlier numbers are not comparable
   (🟡 items in DECISION_LOG).
7. Not reviewed in depth this session: `workload1_solver.c` numerics,
   analysis/plot scripts beyond their file inputs.
