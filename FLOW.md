# FLOW — Execution and Communication

## 1. Deployment lifecycle

```mermaid
flowchart LR
    A["Windows dev box<br/>edit code"] --> B["python package_cluster.py<br/>LF endings, +x, manifest"]
    B --> C["slhlb_cluster_package.tar.gz"]
    C -->|scp / USB| N1["Node 1: tar -xzf"]
    C -->|scp / USB| N2["Node 2: tar -xzf"]
    C -->|scp / USB| N3["Node 3: tar -xzf"]
    N1 & N2 & N3 --> S["./cluster_node_setup.sh on each<br/>(apt, ufw, RAPL, ONNX, build)"]
    S --> K["master: ./setup_cluster_ssh.sh (once)"]
    K --> T["master: ./test_cluster_network.sh"]
    T -->|all 5 checks pass| R["master: ./run_cluster_suite.sh"]
    R --> Z["cluster_results_<ts>.tar.gz"]
    Z -->|scp / USB| A
```

Every update repeats **package → extract on all 3 → setup on all 3 → test**.
The test and the suite compare a source fingerprint across nodes and refuse to
run if any node is stale.

## 2. `test_cluster_network.sh` (master)

1. `ping` each node (RTT).
2. `ssh -o BatchMode=yes` each node (passwordless).
3. On each node: package at the same path, binary built, same `mpirun
   --version`, same source fingerprint; creates `results/`.
4. `mpirun -n <nodes> hostname` → one line per physical host.
5. `slhlb_sim` with `zoltan` and `hybrid-ai` at 2 ranks/node, printing the
   measured network and `METRIC_MIGRATIONS*`, i.e. real cross-node block
   transfers.

## 3. `run_cluster_suite.sh [TRIALS] [STEPS] [PHASES]` (master)

| Phase | Driver | What runs |
|---|---|---|
| pre-flight | shell | source fingerprint on every node; system info of all nodes |
| 1 | `run_workload1_experiments.py` | Navier–Stokes × 6 balancers × rank ladder × trials |
| 2 | `compare_baselines.py` | AMR heat × 6 balancers × rank ladder × trials |
| 3 | `mpirun` directly | hybrid-ai, 8 ranks/node, 100 steps, online RL active |
| 4 | `sweep_workload1_alpha.py` | proposed with locked α ∈ {1.0,1.1,1.2,1.5,2.0} |
| 5 | `run_paper_experiments.py --mode strong` | strong scaling: fixed 12 × 12 blocks of 256² cells (max level 1), baseline/proposed/hybrid-ai × rank ladder |
| 6 | `run_paper_experiments.py --mode ablation` | proposed with one component off, old carbon governor, no noise gate, error budgets 0.002/0.05/off, at 2, 4 and 16 ranks/node |
| end | analysis + plots | `analysis/*.md` incl. `PAPER_EXPERIMENTS.md` (`analyze_paper.py`), `results/figures/*`, archive |

Phases 1, 2, 5 and 6 run baseline first for every configuration; its final
fields (`results/ref/`, deleted afterwards) are the reference for the
end-to-end accuracy of the other runs (D-044).

Each trial is a separate `mpirun` with `--seed 1000+trial` so trials are
independent but reproducible. Rank ladder = 1, 2, 4, 8, 16 ranks per node
(3, 6, 12, 24, 48 on the default hostfile), ranks pinned with `--bind-to core`
(D-047). Phases 1–2 run greedy, diffusion and Zoltan with hysteresis 1 and 3
(`*-h3`) so each baseline is reported in its best configuration (D-043).

## 4. One `mpirun` job

```mermaid
sequenceDiagram
    participant H as mpirun (master)
    participant O as orted (each worker)
    participant R as ranks
    H->>O: ssh launch (no tree spawn)
    O->>R: fork ranks, cwd = --wdir
    Note over R: MPI_Init, split per node
    R->>R: init_topology: node ids (Allgather),<br/>ping-pong rank0↔remote (lat, bw), Bcast
    loop step = 0 .. N-1
        R->>R: perturbation event (owner of the scheduled block)
        loop 2 sub-steps
            R->>R: post halo exchange (one message per neighbour rank)
            R->>R: interior cells of every block (Testall between blocks), wait, boundary ring
            R->>R: Navier: same for the pressure stage with (u,v)
        end
        R->>R: AMR refine/coarsen; measured block times give the load
        R->>R: one Allgather(load, blocks, bytes, error sums, migrations, rank 0 cycle time)
        R->>R: node leaders: read RAPL, carbon += energy x trace intensity
        alt zoltan
            R->>R: Zoltan_LB_Partition (collective, every rank)
            R->>R: Allreduce MAXLOC(heaviest export) + Bcast dest
        else greedy / diffusion / proposed / hybrid-ai / baseline
            R->>R: every rank computes the same plan (hybrid-ai: rank 0 plans + Bcast)
        end
        R->>R: execute moves in list order via migrate_block(); approximate (coarsen) a block
        R->>R: Allreduce owner/resolution tables + "approximation applied" flag
    end
    R->>H: Reduce METRIC_* → rank 0 prints
    H-->>H: driver parses METRIC_ lines
```

Warm-up: steps 0–2 are excluded from timing and counters
(`METRIC_MIGRATIONS_WARMUP` reports the moves made during warm-up).

## 5. Block migration handshake (`migrate_block`)

Only the two named ranks participate; everyone else continues to the next
move in the list. Every exit path posts the message the peer is waiting for,
so the protocol cannot leave either side blocked.

```mermaid
sequenceDiagram
    participant S as src rank
    participant D as dest rank
    D->>S: READY (tag 98): 1 if a free slot exists, else 0
    alt READY = 0
        Note over S,D: both return, nothing else sent
    else block missing or locked
        S->>D: header = -1 sentinel (tag 99)
        Note over D: returns, no block
    else move
        S->>D: header {id, bx, by, level, approx, n, fields} (tag 99)
        S->>D: all fields incl. ghosts: fields x (n+2)^2 doubles
        S->>D: measured cost (moving average)
        Note over S: free block, migrations++
        Note over D: block active, locked for 3 steps
    end
```
After the moves, one `MPI_Allreduce` refreshes every rank's owner/resolution
table, so the next halo exchange reaches the block on its new rank.

Why it matters on the cluster: a block is 0.13–6.3 MB (heat 128²–512²,
Navier 3 fields), far above
the TCP eager limit, so `MPI_Send` blocks until the receive is posted. The old
one-shot protocol hung forever whenever the receiver had no free slot or the
sender had no block. On WSL2, shared memory hid this.

## 6. Online learning loop (hybrid-ai)

```mermaid
sequenceDiagram
    participant R0 as rank 0 (master)
    participant FS as master disk
    participant T as online_trainer.py
    loop every step
        R0->>R0: ai_report_outcome(measured cycle time, measured error / limit)
    end
    loop every decision
        R0->>FS: append (s, a, s', step time before/after, error) to results/experience.csv
    end
    R0->>T: every 20 steps: system("flock -n … nice -n 19 python3 … &")
    Note over T: skipped if a trainer already holds the lock
    T->>FS: read experience.csv, reward from measured outcomes, 10 epochs advantage actor-critic
    T->>FS: weights → .tmp → os.replace
    T->>FS: ONNX export → embed weights → os.replace(rl_agent.onnx)
    loop every 5 steps
        R0->>FS: stat(rl_agent.onnx); reload only if mtime changed
    end
```

## 7. Ports and traffic summary

| Traffic | From → To | Transport |
|---|---|---|
| Launch | master → workers | SSH 22/tcp |
| Runtime control (OOB) | orted ↔ mpirun | TCP, dynamic ports, cluster subnet |
| Collectives, migrations | rank ↔ rank | BTL tcp (cross-node), vader (same node) |
| Results | rank 0 → master disk | local file I/O only |
