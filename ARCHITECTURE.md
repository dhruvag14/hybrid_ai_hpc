# ARCHITECTURE — SL-HLB on a 3-Node Bare-Metal Cluster

## 1. Physical cluster

| | Node 1 — **master** | Node 2 — worker | Node 3 — worker |
|---|---|---|---|
| Cluster IP (`cluster_hosts`, static, private) | 192.168.250.1 | 192.168.250.2 | 192.168.250.3 |
| College IP (DHCP, changes) | 172.1.46.120 (last seen) | 172.1.46.116 (last seen; has changed 5×) | 172.1.46.89 (last seen) |
| D-Link port | LAN 2 | LAN 3 or 4 | LAN 3 or 4 |
| Hostname | `master` | `ritadmin` | `ritadmin` (same name as node 2; MPI uses IPs, so harmless) |
| CPU | 12th Gen Intel Core i9-12900: 8 P-cores (2 threads each) + 8 E-cores (1 thread each) = 16 cores / 24 threads, 1 socket | same | same |
| Slots in hostfile | 24 | 24 | 24 |
| RAM | 15 GiB | 15 GiB | 15 GiB |
| OS | Ubuntu, Python 3.14 (conda base) on master | Ubuntu | Ubuntu |
| MPI | Open MPI 4.1.2 (apt) | 4.1.2 | 4.1.2 |
| Role | `mpirun`, MPI rank 0, decision engine, RL inference + online trainer, telemetry, results, analysis | MPI ranks only | MPI ranks only |

CPU, MPI and hostnames verified with `lscpu`, `test_cluster_network.sh` and
SSH on 2026-10-22. `run_cluster_suite.sh` records `lscpu`/`free` for every
node in `results/cluster_system_info.txt`. (`results/system_info.txt` is from
an older single machine, `ailab`, i9-10900X; it does not describe this cluster.)

**Total capacity:** 72 MPI slots (3 × 24 hardware threads), 48 physical cores.
For timing-critical runs consider `slots=16` (one rank per physical core).

**Heterogeneous cores.** P-cores are markedly faster than E-cores, and two
ranks sharing a P-core's two threads each run slower again. Ranks are not
pinned to core types, so per-rank speed genuinely differs *inside* a node. This
is real hardware heterogeneity, and the balancers see it directly because
load is measured per block in seconds. It is also a source of run-to-run
timing variance: use several trials.

### Network

```
                         College lab network (DHCP server: hands out 172.1.46.x)
                                         │
                                       LAN 1
            ┌──────── D-Link (DHCP disabled → plain 100 Mbit/s switch) ────────┐
            │  LAN 2                     LAN 3                     LAN 4        │
   ┌────────┴──────┐           ┌─────────┴─────┐           ┌─────────┴─────┐
   │ Node 1 MASTER │           │ Node 2 WORKER │           │ Node 3 WORKER │
   │cl0 .250.1     │◄─────────►│cl0 .250.2     │◄─────────►│cl0 .250.3     │  ← MPI (static, 192.168.250.x)
   │eno1 172.1.46.x│           │eno1 172.1.46.x│           │eno1 172.1.46.x│  ← college DHCP
   └───────────────┘           └───────────────┘           └───────────────┘
```

* **Two network cards per node on one cable.** `eno1` carries only the
  college DHCP address (`172.1.46.x`, internet; changes without warning, node
  2 changed five times in one day, once mid-run). `cl0`, a macvlan virtual
  card on top of `eno1`, carries only the static private address
  (`192.168.250.x`). `cluster_hosts`, SSH between nodes, the `mpirun` launch
  and all MPI traffic use `cl0`. A separate card is needed because Open MPI
  4.1 only sees each card's first address (DECISION_LOG D-025). Node-to-node
  traffic stays inside the D-Link switch.

* **100 Mbit/s Ethernet** (the router's ports are Fast Ethernet). Measured
  2026-10-22 by the simulator's start-up probe: **~300 µs** one-way MPI latency,
  **~10.4 MB/s** (≈ 83 Mbit/s) bandwidth; ping RTT 0.56–0.79 ms. Intra-node
  latency 0.7 µs. Moving one 192² block (295 KB) takes ~28 ms on the wire,
  which makes "approximate instead of migrate" more relevant than on gigabit.
  Every run re-measures (`[topology]` line, `METRIC_NET_LATENCY_US`,
  `METRIC_NET_BANDWIDTH_MBPS`).
* The master also has Docker (`172.17.0.1`) and minikube-style
  (`192.168.49.1`) interfaces, node 2 has libvirt (`192.168.122.1`) and
  Docker; subnet pinning keeps MPI off all of them.
* All MPI traffic is pinned with `btl_tcp_if_include` / `oob_tcp_if_include`
  to the card that carries the cluster subnet (auto-detected: `cl0`; override
  `SLHLB_MPI_IF` if card names differ between nodes).
  This keeps MPI off Docker, libvirt and minikube interfaces.
* Firewall: `cluster_node_setup.sh` allows all traffic from each cluster IP
  (Open MPI uses dynamic TCP ports) and SSH (22/tcp).

## 2. Software layers

```mermaid
flowchart TB
    subgraph Master["Node 1 (master)"]
        SUITE["run_cluster_suite.sh<br/>experiment drivers (Python)"]
        MPIRUN["mpirun (HNP)"]
        R0["rank 0<br/>decision engine + RL (ONNX)"]
        TR["online_trainer.py<br/>(background, flock, nice 19)"]
        RES[("results/ · ai_models/")]
        SUITE --> MPIRUN --> R0
        R0 -- experience.csv --> RES
        TR -- rl_agent.onnx (atomic) --> RES
        R0 -- hot-reload on mtime --> RES
        R0 -. "system() every 20 steps" .-> TR
    end
    subgraph W1["Node 2 (worker)"]
        O1["orted"] --> RW1["ranks 1,4,7,…"]
    end
    subgraph W2["Node 3 (worker)"]
        O2["orted"] --> RW2["ranks 2,5,8,…"]
    end
    MPIRUN -- "ssh (launch) + OOB TCP" --> O1
    MPIRUN -- "ssh (launch) + OOB TCP" --> O2
    R0 <-- "BTL tcp: collectives + block migration" --> RW1
    R0 <-- "BTL tcp" --> RW2
    RW1 <-- "BTL tcp" --> RW2
```

| Layer | Components |
|---|---|
| Orchestration | `run_cluster_suite.sh`, `scripts/run_workload1_experiments.py`, `compare_baselines.py`, `sweep_workload1_alpha.py`; all launch through `scripts/mpi_launch.py` / `cluster_env.sh` |
| MPI runtime | Open MPI 4.1, `pml ob1`, `btl tcp,vader,self` (vader = shared memory inside a node) |
| Simulator | `src/slhlb_sim.c` (main loop, decision engine, migration, validation modes), `domain.c` (blocks, Hilbert partition, halo exchange, AMR resize), `solvers.c` (heat, Navier–Stokes, indicators, shadow error), `energy.c` (RAPL, carbon trace), `greedy_balancer.c`, `diffusion_balancer.c` (pure planners), `zoltan_wrapper.c` (Zoltan RCB on block centres), `ai_engine.cpp` (ONNX Runtime) |
| AI | RL actor-critic policy (`ai_models/rl_agent.onnx`, neutral start from `init_policy.py`), online trainer (`scripts/online_trainer.py`). No PINN or GNN (removed, D-033) |
| Analysis | `scripts/analyze_*.py`, `plot_*.py` → `analysis/`, `results/figures/` |

## 3. Process placement

`--map-by ppr:K:node` with K = ⌈ranks / nodes⌉ (D-035) puts consecutive ranks
on the same node: ranks 0…K−1 on the master, K…2K−1 on worker 1, and so on.
The Hilbert partition gives consecutive ranks neighbouring chunks of the
domain, so most halo faces stay inside a node (shared memory): 14–37 % of
rank-to-rank faces cross nodes at 12–72 ranks, against 85–92 % with the
earlier round-robin `--map-by node`. Consequences:

* Rank 0 is always on the master (it must be: it writes `results/`, loads the
  RL model, launches the trainer).
* Ring neighbours (diffusion) are mostly on the same node; moves from the
  hot rank to a distant rank (greedy, SL-HLB, Zoltan) still cross the
  Ethernet link, and the decision engine prices that with the measured
  latency matrix.
* `MPI_COMM_TYPE_SHARED` splits ranks per node; node leaders read RAPL.

## 4. Master–worker responsibilities

| Concern | Where | Why |
|---|---|---|
| Balancing decision (all strategies except Zoltan) | rank 0 | one global decision, broadcast to all |
| Zoltan partition | all ranks (collective) | Zoltan RCB is a collective algorithm |
| Block migration | the two ranks involved | point-to-point handshake (`migrate_block`) |
| RL inference + experience log | rank 0 | only rank 0 decides; avoids 60 ORT sessions |
| Online training | master node, background process | needs PyTorch; workers have no Python env |
| Telemetry, METRIC_* output | rank 0 | collected with `MPI_Reduce` |
| RAPL energy | rank 0 of each node | one reader per CPU package |
| Package files | identical copy on every node at the same path | `--wdir` + relative paths, binary rpath |

## 5. Simulator model in brief

Everything reported is measured; DECISION_LOG D-029–D-034 explain each part.

* **Domain** (`src/domain.c`). The unit square is an M×M grid of blocks
  (M = ⌈√(3·ranks)⌉, so about 3 blocks per rank), assigned to ranks in
  contiguous Hilbert-curve chunks. Each block holds cell-centred fields at
  n×n (n = 128·2^level, level 0–2) plus one ghost layer. Every block's owner
  and resolution are replicated on all ranks (one `MPI_Allreduce` per step,
  which also carries the "approximation applied" flag; D-050).
* **Halo exchange.** Before every solver stage each block receives its four
  neighbours' edge cells: one non-blocking message per neighbour rank
  carrying all faces towards it (D-050), direct copies on the same rank,
  resampled between resolutions (averaged towards coarser, replicated
  towards finer). The exchange is split into begin/end: interior cells of
  every block are computed while the messages travel (with `MPI_Testall`
  between blocks to drive progress), the boundary ring afterwards. Walls: zero flux
  (heat); no-slip with the moving lid at u = 1 (Navier). Result: one coupled
  global solution, identical for any number of ranks (docs/VALIDATION.md).
* **Solvers** (`src/solvers.c`). Heat: explicit FTCS. Navier–Stokes: lid-driven
  cavity, Re = 100, artificial compressibility (velocity stage, halo exchange,
  pressure stage). Global Δt from the finest resolution present. Validated:
  Ghia et al. 1982 centre lines within 0.8 % of the lid speed; heat within
  5.7 × 10⁻⁴ of the exact solution.
* **AMR.** A block refines when the largest jump between neighbouring cells
  exceeds a threshold (heat 2.0, Navier 0.05 in velocity) and coarsens below
  1/8 of it. Perturbation events every 8 steps (a heat blob or a divergence-free
  vortex) at a fixed, decomposition-independent sequence of blocks keep
  creating new refinement. These events are the scenario input; nothing about
  the response is modelled.
* **Approximation** = computing a block one level coarser (¼ of the cells).
  Every 4 steps each approximated block also runs a full-resolution shadow step;
  the relative L2 difference is the **measured approximation error**
  (`METRIC_APPROX_ERROR_*`), which drives the α guard and the RL state.
* **Load** = each block's measured compute time per step (moving average);
  a rank's load is the sum. Heterogeneity (P/E cores, contention) is
  therefore real, not modelled.
* **SL-HLB "proposed"** (rank 0): if the most loaded rank exceeds the mean by
  the threshold, compare in seconds over a 10-step horizon: migrating its
  average block (gain on the critical path minus latency + bytes/bandwidth,
  ×1–2.5 on dirty-grid steps) vs approximating it (gain × (1 − 1/α)). The
  better one wins. α follows the cycle time and the measured-error guard and is
  capped by the carbon governor, whose thresholds are the real trace's quartiles.
* **hybrid-ai (SL-HLB-RL, D-058)**: strategy selection across repeated runs of
  the same job (`select.c`). Arms: SL-HLB, migration-only and
  approximation-only SL-HLB, diffusion, greedy, no balancing. Each run follows
  one arm; its reward is the measured full-resolution-equivalent cell updates
  per second. Per job context (workload, ranks, blocks per side, network
  class) untried arms run first, then the arm with the best mean; a failing
  arm hands over to the best one after 10 steps. The drivers run 6 untimed
  training runs per configuration before the measured trials. Older learners:
  `--learner model` (calibrated cost model, D-056), `--learner ac` (ONNX
  actor-critic).
* **Energy and carbon**: every node's leader rank reads all RAPL domains
  (package, DRAM, psys where present) every step. Carbon = Σ (measured energy
  of the step × grid intensity of the step) from `data/carbon_trace_uk.csv`
  (one trace half-hour per step, start offset from the seed). Not covered:
  NIC, switch, disks, PSU losses.

## 6. What lives where on disk (each node, same path)

| Path | Master | Workers |
|---|---|---|
| `scripts/slhlb_sim` | built locally | built locally (same sources; fingerprint checked) |
| `onnxruntime-linux-x64-1.18.0/` | extracted | extracted (binary needs the .so) |
| `venv/` | yes | no (unless `--full`) |
| `results/`, `ai_models/rl_agent.onnx` updates | written | unused |
