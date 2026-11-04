# SL-HLB: Self-Learning Hybrid Load Balancing — Bare-Metal Cluster Edition

An MPI block-structured AMR solver and experiment suite for **SL-HLB**, a
load balancer that chooses between *migrating* a block to another rank and
*approximating* it (computing it one refinement level coarser), plus an RL
variant (hybrid-ai, ONNX) that learns online. It runs on a **3-node bare-metal
Ubuntu cluster**, and every reported metric is measured on that hardware:

* real PDEs on one global domain, coupled by halo exchange: the lid-driven
  cavity at Re = 100 (validated against Ghia et al. 1982) and the heat
  equation (validated against the exact solution); see [docs/VALIDATION.md](docs/VALIDATION.md);
* load = measured compute time per block; network latency/bandwidth measured
  at start-up; approximation error measured with full-resolution shadow steps;
* energy from Intel RAPL every step; carbon = measured energy × a real
  recorded grid-intensity trace ([data/carbon_trace_uk.csv](data/carbon_trace_uk.csv),
  National Grid ESO, CC BY 4.0).

The earlier versions (WSL2, and a synthetic "v5" with a dummy kernel, PINN
heuristics and a sine-wave carbon signal) are archived outside the project.

| Document | What it covers |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Cluster hardware, network, software layers, master/worker roles |
| [FLOW.md](FLOW.md) | Execution flow: deploy → setup → run, per-step MPI protocol |
| [AGENTS.md](AGENTS.md) | Every daemon/background process (MPI ranks, RL trainer, monitors) |
| [DECISION_LOG.md](DECISION_LOG.md) | Why the code is the way it is; open research decisions |
| [AGENT_SESSION_LOG.md](AGENT_SESSION_LOG.md) | Chronological log of review sessions and applied fixes |

---

## Quick start (the whole workflow)

On the **Windows dev machine**:
```bash
cd slhlb
python package_cluster.py          # -> slhlb_cluster_package.tar.gz
```

On **all 3 nodes** (same parent directory on each, e.g. `/home/<user>`):
```bash
tar -xzf slhlb_cluster_package.tar.gz
cd slhlb
./cluster_node_setup.sh            # master gets the Python env, workers don't
```

On the **master node** (line 1 of `cluster_hosts`):
```bash
./setup_cluster_ssh.sh             # once: passwordless SSH to every node
./test_cluster_network.sh          # must pass before benchmarking
tmux new -s slhlb
./run_cluster_suite.sh 5 100       # TRIALS STEPS [PHASES]; phases 0-6 (0 = validation)
./watch_cluster.sh                 # in a second tmux pane
./network_regime.sh slow           # optional: emulate the 100 Mbit/s switch on cl0 (sudo on each node)
./network_regime.sh fast           # ... and remove it again
```
Results land in `cluster_results_<timestamp>.tar.gz` on the master.

### Updating the cluster over the network (after the first install)

Once every node has run `cluster_node_setup.sh` and the master has
passwordless SSH to the workers (`setup_cluster_ssh.sh`), a new version goes
to all nodes with one command from the **Windows dev machine** (PowerShell,
in `slhlb`; uses Windows' built-in OpenSSH client):
```powershell
.\push_to_cluster.ps1 -Master <master's current address>   # first time
.\push_to_cluster.ps1                                        # later: same master
.\push_to_cluster.ps1 -Setup     # new system packages / ONNX: setup on every node (sudo)
```
It builds the package, copies it to the master and runs `deploy_cluster.sh`
there, which copies it to the workers, unpacks it over each node's `slhlb`
folder (`results/` stays), rebuilds on all nodes at once and checks that all
built the same sources. The address is the one the laptop reaches the master
by (`hostname -I` on the master); it is remembered in `.cluster_master`.
If the laptop cannot reach the master, copy the package to the master any way
you like and run on the master:
```bash
./deploy_cluster.sh ~/slhlb_cluster_package.tar.gz
```
To avoid typing the master's password on every push, copy the laptop's SSH
key to the master once (PowerShell; `ssh-keygen` first if you have no key):
```powershell
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh <user>@<master> "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"
```
`run_cluster_suite.sh` and `test_cluster_network.sh` also save everything
they print, errors included, to `results/logs/` (one file per run), so a
failure can be shared as a single file.

## Fixed cluster addresses (do once per node)

The nodes' `172.1.46.x` addresses come from the college DHCP server (the
D-Link is only a switch) and change without warning. The cluster therefore
uses a private subnet, `192.168.250.0/24`, on a **virtual network card**
(`cl0`, a macvlan on top of `eno1`) that carries only that one static address.
The college address on `eno1` keeps working for internet.

Why a separate card and not a second address on `eno1`: Open MPI 4.1 only
sees the *first* address of each card. With two addresses on `eno1`, some
nodes advertise the college address and others the private one, and MPI
rejects every connection ("unexpected IP address") and hangs. A card with a
single address avoids that, and MPI then runs entirely on the stable
private addresses (DECISION_LOG D-025).

| Node | Private address |
|---|---|
| master | `192.168.250.1` |
| worker 1 (`ritadmin`, the one that kept changing IP) | `192.168.250.2` |
| worker 2 (`ritadmin`) | `192.168.250.3` |

On **each node**, at its own keyboard (N = 1, 2 or 3):
```bash
ip -br addr | grep 172.1.46        # first column = device name, e.g. eno1
nmcli -t -f NAME,DEVICE connection show --active   # connection name for that device

# Only if you earlier added 192.168.250.N directly to eno1: remove it
sudo nmcli connection modify "<CONNECTION>" -ipv4.addresses 192.168.250.N/24
sudo nmcli device reapply eno1

# Virtual card cl0 with the static cluster address (persists across reboots)
sudo nmcli connection add type macvlan con-name slhlb-cluster ifname cl0 \
     macvlan.parent eno1 macvlan.mode bridge \
     ipv4.method manual ipv4.addresses 192.168.250.N/24 ipv6.method disabled
sudo nmcli connection up slhlb-cluster

ip -br addr show eno1   # only 172.1.46.x
ip -br addr show cl0    # only 192.168.250.N
```
Then, from the master:
```bash
ping -c 2 192.168.250.2 && ping -c 2 192.168.250.3
./setup_cluster_ssh.sh && ./test_cluster_network.sh
```
If `192.168.250.x` is already used anywhere on the lab network or on a node
(check `ip -br addr` and `ip route` on all three), pick another private /24
and change `cluster_hosts` to match.

## Configuration

Everything about the cluster lives in **`cluster_hosts`** (Open MPI hostfile
format, master first). Scripts derive node list, total slots and the MPI
subnet from it via `cluster_env.sh`.

| Variable | Default | Effect |
|---|---|---|
| `SLHLB_SUBNET` | `<head-ip>/24` | Cluster subnet (the private addresses in `cluster_hosts`) |
| `SLHLB_MPI_IF` | card holding the cluster subnet | Network card(s) MPI may use, e.g. `eno1` or `eno1,enp3s0` |
| `SLHLB_USER` | current user | SSH user on all nodes |
| `SLHLB_NET_IF` | `eno1` | NIC used only for `ping -I` diagnostics |
| `SLHLB_EVAL_GREEDY` | off | `1` = argmax RL policy instead of sampling |

Simulator flags:

| Flag | Default | Meaning |
|---|---|---|
| `--balancer` | `proposed` | `proposed`, `baseline`, `diffusion`, `greedy`, `zoltan`, `hybrid-ai` |
| `--workload` | `heat` | `heat`, `navier` (lid-driven cavity, Re = 100) or `advdiff` (advection–diffusion, first-order upwind, D-072) |
| `--steps N`, `--seed N` | 40, clock | run length; RNG seed (drivers pass 1000+trial; also selects the start of the carbon trace) |
| `--blocks-per-side M` | ⌈√(3·ranks)⌉ | block grid M×M (≈ 3 blocks per rank) |
| `--block-cells n` | 128 | cells per block side at level 0 |
| `--max-level L` | 2 | AMR levels (block side up to n·2^L) |
| `--substeps N` | 2 | solver steps per balancing cycle |
| `--alpha A`, `--lock-alpha` | 1.0 | starting α; `--lock-alpha` keeps it fixed |
| `--error-limit E` | 0.02 | hard limit on the measured approximation error (relative, per step): a block above it is reverted to full resolution (D-036) |
| env `SLHLB_SHADOW_DEBUG=1` | off | diagnostics only: build all three shadow variants per error sample and print `SHADOW_DEBUG` lines (slow; never for benchmarks, D-038) |
| `--zoltan-interval K` | 1 | Zoltan repartitions every K steps |
| `--hysteresis H` | 1 | migration balancers act only on an imbalance lasting H cycles; 1 = off (D-043); ladder labels `greedy-h3` etc. run H = 3 |
| `--overlap 0/1`, `--aggregate 0/1`, `--fused-collectives 0/1` | 1 | communication: interior compute during the halo exchange, one message per neighbour rank, 2 collectives per step instead of 7 (D-050) |
| `--learner select\|model\|ac` | select | SL-HLB-RL: strategy selection across repeated runs of the same job (D-058), online-learned calibration of the cost model (D-056), or the actor-critic policy |
| `--noise-gate K` | 2 | proposed moves a block only if the saving exceeds K standard deviations of the measured load difference (D-049); 0 = off |
| `--error-budget B` | 0.01 | accumulated measured error a block may spend while coarse, then it returns to full resolution for good (D-046); 0 = off |
| `--plan-model M` | blocks | how SL-HLB values a migration plan: `blocks` (the real block, destination core speed, off-node halo change, shared node links; D-061) or `legacy` (average block, before D-061) |
| `--halo-compress H` | off | halo messages between nodes as `fp32` (½ the bytes) or `q16` (16-bit steps per face, ~¼), error-bounded and included in the heat bound (D-068) |
| `--placement P` | even | initial blocks per rank: `even`, or `speed` (proportional to each rank's measured kernel speed at start-up; P + E cores, D-067) |
| `--carbon-fidelity C,M,D` | off | fidelity of the whole domain per carbon band (clean, mid, dirty), each `fp64`, `fp32` or `coarse` (D-066) |
| `--bound` / `--bound-limit L` | off | track the guaranteed max-norm error bound of FP32 blocks (heat and advdiff: monotone schemes, D-065, D-073); with a limit, FP32 stops once the bound reaches L/2 |
| `--tolerance E` / `--tolerance-headroom H` | off / 1 | certified operation (D-074): starts in FP64 and allows FP32 while the projected end bound stays below E × M0 (refinement amplification forecast from the run); reports whether E was met |
| env `SLHLB_BOUND_TRACE=1` | off | diagnostics: per-step bound and tolerance projection (`BOUND_TRACE`, `TOL_TRACE` lines) |
| `--approx-kind K` | fp32 | what the approximation action does: `coarse` (one level coarser), `fp32` (same cells in single precision, D-060) or `auto` (one error budget over both knobs; which knob is chosen by measured step time in 8-step epochs, D-062–D-064) |
| `--ablation X` | none | proposed with one component off: `migonly`, `apxonly`, `noguard`, `nocarbon` (D-045) |
| `--ref-out F` / `--ref-in F` | – | write / compare final fields for end-to-end accuracy (D-044) |
| `--carbon-trace F` | `data/carbon_trace_uk.csv` | real intensity trace (required; the run aborts without it) |
| `--validate ghia\|heat\|advdiff` | — | validation mode (see docs/VALIDATION.md); `advdiff` = advected, diffused Gaussian, first-order upwind (D-072) |

Metrics (`METRIC_*`, parsed by the drivers) are all measured: wall/compute/
communication time, halo and migration bytes, cell updates, migrations,
approximations and their measured error, RAPL energy per domain
(`REAL_RAPL_ENERGY_JOULES` = packages, `RAPL_DRAM_JOULES`, `RAPL_PSYS_JOULES`),
`CARBON_GRAMS_RAPL`, physics diagnostics (`WORKLOAD_DIVERGENCE`,
`HEAT_CONSERVATION_ERR`), plus the run settings.

## Layout

```
slhlb/
├── cluster_hosts            # THE cluster definition (edit IPs/slots here)
├── cluster_env.sh           # sourced by all scripts: nodes, subnet, MPI_ARGS
├── cluster_node_setup.sh    # per-node install/build (all nodes)
├── setup_cluster_ssh.sh     # master -> all nodes SSH keys
├── test_cluster_network.sh  # 5-step health check incl. real migrations
├── run_cluster_suite.sh     # validation + 6 experiment phases + archive
├── watch_cluster.sh         # live monitor (read-only)
├── package_cluster.py       # builds slhlb_cluster_package.tar.gz (LF, +x)
├── push_to_cluster.ps1      # Windows: package -> master -> deploy_cluster.sh
├── deploy_cluster.sh        # master: package to all nodes, rebuild, check
├── Makefile
├── src/                     # simulator: domain (blocks, halo exchange), solvers,
│                            #   energy/carbon, balancers, Zoltan, RL engine (ONNX)
├── ai_models/               # RL policy (ONNX + weights), init_policy.py
├── scripts/                 # experiment runners, analysis, plots, online trainer
├── data/                    # real carbon-intensity trace
├── analysis/                # generated reports
├── docs/                    # VALIDATION.md
├── results/                 # run outputs (master node)
└── results_archive/         # earlier single-node bare-metal runs (2026-10-12)
```

## Requirements

Ubuntu 22.04 on every node, identical Open MPI (4.1.x from apt), Trilinos
Zoltan, GCC; ONNX Runtime 1.18.0 ships in the package. Python 3.10+ with
PyTorch (CPU) is needed on the master only. `cluster_node_setup.sh` installs
all of it.
