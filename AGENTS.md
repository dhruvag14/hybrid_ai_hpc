# AGENTS — Daemons, Background Services and Autonomous Components

Two kinds of "agent" exist in this system: **OS-level processes** that run on
the cluster, and **decision-making components** inside the simulator.

## 1. Processes on the cluster

| Process | Node(s) | Started by | Lifetime | Notes |
|---|---|---|---|---|
| `sshd` | all | systemd (`cluster_node_setup.sh` enables it) | permanent | Needed on workers for `mpirun` launch; master → workers only |
| `ufw` rules | all | `cluster_node_setup.sh` | permanent | Allow all traffic from cluster IPs + 22/tcp |
| systemd-tmpfiles rule `slhlb-rapl.conf` | all | `cluster_node_setup.sh` | applied at each boot | Makes RAPL `energy_uj` world-readable |
| `mpirun` (HNP) | master | experiment drivers / scripts | one per trial | Launches `orted` over SSH, routes stdout |
| `orted` | workers | `mpirun` via SSH | one per trial | Forks the node's ranks; exits with the job |
| `slhlb_sim` ranks | all | `orted` / `mpirun` | one trial | Rank 0 on master (decision engine, I/O) |
| `online_trainer.py` | master | rank 0 `system()` every 20 steps (hybrid-ai) | seconds | `flock -n results/.online_trainer.lock`: max one at a time; `nice -n 19`; appends to `results/online_trainer.log` |
| Experiment drivers (`run_workload1_experiments.py`, `compare_baselines.py`, `sweep_workload1_alpha.py`) | master | `run_cluster_suite.sh` | one phase | Launch through `scripts/mpi_launch.py`; on timeout SIGTERM → 15 s → SIGKILL so remote ranks are torn down |
| `run_cluster_suite.sh` | master | user (inside `tmux`) | hours | Orchestrates phases 1–4, archives results |
| `watch_cluster.sh` | master | user | until Ctrl+C | Read-only: pings, per-node load via SSH, tails telemetry |

There are **no permanent cluster daemons** of our own: nothing listens on a
port between runs except `sshd`.

### Failure behaviour

* A worker dies mid-run → Open MPI aborts the whole job → driver records
  `FAIL`, moves on to the next trial.
* A trial exceeds its timeout (600 s) → driver terminates `mpirun`
  gracefully, so no orphaned ranks keep the workers busy (they would skew every
  later measurement).
* Trainer still running when the next trigger fires → the new trigger exits
  immediately (lock held). Phase 3 waits on the lock before reading the log.

## 2. Decision-making components inside `slhlb_sim`

All inputs below are measured on the cluster (DECISION_LOG D-029–D-034).

| Component | Code | Runs on | Inputs → Output |
|---|---|---|---|
| **SL-HLB decision engine** ("proposed") | `evaluate_plans()`, `value_plan()`, `choose_proposed()` | every rank (same inputs) | per-rank compute seconds and time per cell (core speed), the block table (every block's measured cost and size, one Allreduce per step; each move valued with the block that would move, its cost on the destination core, the off-node halo change and per-node link bytes, D-061), timing noise, block counts and bytes, measured latency and bandwidth (inter-/intra-node), α, carbon intensity → greedy plan, diffusion plan or single move (whichever has the largest predicted net over 10 steps), approximation, or no action; every action must predict a gain above K σ of the measured timing noise (D-053) |
| **Feedback optimiser** | `tune_alpha()` | every rank (rank 0's α is used) | Δ(cycle time), measured approximation error vs `--error-limit` → α |
| **Carbon-aware accuracy budget** | `apply_carbon_policy()` + main loop | every rank | real grid intensity (`data/carbon_trace_uk.csv`) vs the trace's quartiles → clean: no new approximations; otherwise a block may start approximating while its accumulated error < budget × (0.5 … 2); α window (D-048; old α-cap governor = `--ablation oldcarbon`) |
| **Noise gate** | `proposed_decision()` | rank 0 | EMA mean/variance of every rank's measured load → a move must save > K σ of the load difference (D-049) |
| **SL-HLB-RL strategy selection** (hybrid-ai, default) | `select.c` | all ranks, same data | measured full-resolution-equivalent throughput of earlier runs of the same job (workload, ranks, domain, network class) → which strategy this run follows: SL-HLB, migration only, approximation only, diffusion, greedy, none; untried arms first, then best mean; a failing arm hands over to the best after 10 steps (D-058) |
| **SL-HLB-RL learned model** (hybrid-ai `--learner model`) | `calib.c` + `choose_proposed()` | rank 0 | measured move time and load drop after each action → ridge-regressed ratios measured / predicted per strategy (gain) and for move cost, on the 7-feature state → decisions with the corrected cost model (D-056) |
| **RL policy agent** (hybrid-ai `--learner ac`) | `ai_get_action()` (ONNX Runtime) | rank 0 | [imbalance, block transfer time, error / limit, resolution, predicted net of greedy / diffusion / approximation] → greedy plan / diffusion plan / single move (same node first, D-039) / approximate / no action (D-053) |
| **Online learner** | `scripts/online_trainer.py` | master, background | experience.csv (state, action, next state, step time before/after, measured error) → reward = 10 × relative step-time reduction − 2.5 × error/limit → 10 epochs of one-step actor-critic → `rl_agent.onnx` (hot-reloaded). Starts from the neutral policy (`init_policy.py`) each campaign. Not PPO despite the class name |
| **AMR controller** | main loop + `solver_indicator()` | every rank | measured gradient jumps → refine / coarsen each block |
| **Approximation & shadow error** | `block_apply_resolution()`, `block_make_shadow()` | every rank | approximated block computed in FP32 (default since D-065), or one level coarser with `--approx-kind coarse` (FP32, D-060: FP64 shadow at the same resolution on the first step and every 16 steps, AMR continues); a full-resolution shadow step measures the error on its first step (from the block's saved fine data) and every 4 steps (from a conservative linear prolongation), relative to the block's norm with a 1 % floor (D-038); error above `--error-limit` → block reverted to full resolution and banned from approximation for 16 steps (D-036); accumulated error above `--error-budget` → block back to full resolution for the rest of the run (D-046); with `--bound` every rank also keeps the guaranteed max-norm error bound of the FP32 blocks (heat, D-065) |
| **Hysteresis gate** | main loop | every rank | common imbalance test held for `--hysteresis` cycles (default 1 = off; `*-h3` ladder variants use 3) → greedy / diffusion / Zoltan / proposed's migrations may act (D-043) |
| **Greedy planner** | `greedy_plan()` | rank 0 | measured loads, block counts → up to 10 hot→cold moves |
| **Diffusion planner** | `diffusion_plan()` | rank 0 | measured loads, block counts → ring-neighbour moves (Cybenko) |
| **Zoltan RCB** | `zoltan_partition_from_arrays()` | all ranks (collective) | real block centres + measured costs → heaviest export |

There is no PINN or GNN component; both were removed on 2026-10-22 because
they were heuristic stand-ins (D-033).
