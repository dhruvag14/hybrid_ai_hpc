"""
mpi_launch.py
=============
Single source of truth for how the experiment scripts launch slhlb_sim.

Every runner (run_workload1_experiments.py, compare_baselines.py,
sweep_workload1_alpha.py) builds its mpirun command here, so cluster
networking is configured in exactly one place:

  * The cluster subnet is derived from the first host in cluster_hosts
    (a.b.c.0/24), overridable with SLHLB_SUBNET; MPI is pinned to the network
    card carrying that subnet (SLHLB_MPI_IF overrides). Nothing is hard-coded.
  * pml ob1 + btl tcp,vader,self is forced. Ubuntu's Open MPI is built with
    UCX; if UCX is selected it ignores btl_tcp_if_include and may pick the
    wrong NIC.
  * Mirrors MPI_ARGS in cluster_env.sh; keep the two in sync.
  * --wdir pins the remote working directory, so relative paths
    (ai_models/, results/) resolve identically on every node.
  * SLHLB_* tuning variables and LD_LIBRARY_PATH are forwarded with -x.
  * On timeout mpirun gets SIGTERM first so it can tear down the remote
    ranks; a bare SIGKILL can leave orphaned ranks pinning worker cores and
    skewing every later trial.
"""

from __future__ import annotations

import ipaddress
import os
import signal
import subprocess
from pathlib import Path

SLHLB_DIR = Path(__file__).resolve().parent.parent
BINARY = SLHLB_DIR / "scripts" / "slhlb_sim"
ONNX_LIB = SLHLB_DIR / "onnxruntime-linux-x64-1.18.0" / "lib"

FORWARD_ENV = (
    "LD_LIBRARY_PATH",
    "SLHLB_SEED",
    "SLHLB_VERBOSE",
    "SLHLB_EVAL_GREEDY",
)


def read_hosts(hostfile: str | os.PathLike) -> list[str]:
    hosts = []
    for line in Path(hostfile).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            hosts.append(line.split()[0])
    return hosts


def cluster_subnet(hostfile: str | os.PathLike) -> str:
    override = os.environ.get("SLHLB_SUBNET")
    if override:
        return override
    hosts = read_hosts(hostfile)
    if not hosts:
        raise ValueError(f"no hosts in {hostfile}")
    return str(ipaddress.ip_network(f"{hosts[0]}/24", strict=False))


def mpi_interface(hostfile: str | os.PathLike) -> str:
    """Card(s) MPI may use; mirrors MPI_IF in cluster_env.sh.

    Open MPI 4.1 only sees the first IPv4 address of each card. Our cluster
    subnet is a second address on the card, so pinning by subnet makes ranks
    reject each other ("unexpected IP address") and hang. Pin by the name of
    the card that carries the cluster subnet instead.
    """
    override = os.environ.get("SLHLB_MPI_IF")
    if override:
        return override
    subnet = cluster_subnet(hostfile)
    try:
        out = subprocess.run(["ip", "-o", "-4", "addr", "show", "to", subnet],
                             capture_output=True, text=True, timeout=5).stdout
        names = [line.split()[1] for line in out.splitlines() if len(line.split()) > 1]
        if names:
            return names[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return subnet


def sim_env() -> dict:
    env = os.environ.copy()
    lib = str(ONNX_LIB)
    env["LD_LIBRARY_PATH"] = f"{lib}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else lib
    return env


def map_by(ranks: int, nodes: int) -> str:
    """Contiguous placement (D-035): ranks split into equal runs, one run per
    node, so Hilbert-adjacent ranks share a node. Rank 0 stays on the master."""
    nodes = max(1, nodes)
    return f"ppr:{max(1, -(-ranks // nodes))}:node"


def mpirun_cmd(ranks: int, sim_args: list[str], hostfile: str = "", interface: str = "auto",
               env: dict | None = None) -> list[str]:
    """Build the full mpirun command line for one simulator run.

    interface: "auto" restricts MPI to the card carrying the cluster subnet
    (see mpi_interface); anything else (e.g. "eno1" or a CIDR) is passed to
    *_if_include verbatim.
    """
    env = env if env is not None else sim_env()
    cmd = ["mpirun"]
    if hostfile and os.path.exists(hostfile):
        if_spec = mpi_interface(hostfile) if interface in ("", "auto") else interface
        cmd += [
            "--hostfile", str(hostfile),
            "--map-by", map_by(ranks, len(read_hosts(hostfile))),
            "--bind-to", "core",                    # pinned timing (D-047)
            "--mca", "pml", "ob1",
            "--mca", "btl", "tcp,vader,self",
            "--mca", "btl_tcp_if_include", if_spec,
            "--mca", "oob_tcp_if_include", if_spec,
            "--mca", "plm_rsh_no_tree_spawn", "1",  # only the head needs SSH keys
        ]
    else:
        # Single-machine development run: allow more ranks than cores.
        cmd += ["--oversubscribe"]
    cmd += ["--wdir", str(SLHLB_DIR)]
    for var in FORWARD_ENV:
        if env.get(var):
            cmd += ["-x", var]
    cmd += ["-n", str(ranks), str(BINARY)] + list(sim_args)
    return cmd


def run_sim(cmd: list[str], timeout: float, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run mpirun; on timeout terminate gracefully, then kill. Raises TimeoutExpired."""
    env = env if env is not None else sim_env()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


# ------------------------------------------------- end-to-end accuracy (D-044)
# The baseline run of each (workload, ranks, trial) writes its final fields;
# every other run of the same configuration compares against them. Seeds are
# per trial (1000 + trial), so the scenario is identical across balancers.
REF_DIR = SLHLB_DIR / "results" / "ref"


def split_label(label: str) -> tuple[str, list[str]]:
    """Balancer label -> (simulator balancer, extra arguments).

    "greedy-h3" runs greedy with --hysteresis 3, so each migration baseline can
    be measured in both configurations and reported in its best one (D-043).
    """
    base, sep, suffix = label.rpartition("-h")
    if sep and base and suffix.isdigit():
        return base, ["--hysteresis", suffix]
    return label, []


def ref_path(workload: str, ranks: int, trial: int, tag: str = "") -> Path:
    return REF_DIR / f"{tag}{workload}_{ranks}r_t{trial}.bin"


def ref_args(balancer: str, workload: str, ranks: int, trial: int, tag: str = "") -> list[str]:
    path = ref_path(workload, ranks, trial, tag)
    if balancer == "baseline":
        REF_DIR.mkdir(parents=True, exist_ok=True)
        return ["--ref-out", str(path)]
    return ["--ref-in", str(path)]


def baseline_first(balancers: list[str]) -> list[str]:
    """Baseline must run first: it writes the reference the others read."""
    return sorted(balancers, key=lambda b: b != "baseline")


def clear_refs(workload: str, ranks: int, tag: str = "") -> None:
    for f in REF_DIR.glob(f"{tag}{workload}_{ranks}r_t*.bin"):
        f.unlink(missing_ok=True)


def run_one(balancer: str, workload: str, ranks: int, trial: int, steps: int,
            hostfile: str = "", interface: str = "auto", extra: list[str] | tuple = (),
            tag: str = "", timeout: float = 600, label: str = "") -> tuple[dict | None, str]:
    """One simulator run with the reference arguments; returns (metrics, status)."""
    env = sim_env()
    args = ["--balancer", balancer, "--workload", workload, "--steps", str(steps),
            "--seed", str(1000 + trial)] + list(extra) + ref_args(label or balancer, workload, ranks, trial, tag)
    cmd = mpirun_cmd(ranks, args, hostfile, interface, env)
    try:
        result = run_sim(cmd, timeout, env)
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT"
    if result.returncode != 0:
        return None, f"FAIL (exit {result.returncode}) " + stderr_summary(result.stderr).replace("\n", " | ")
    m = parse_metrics(result.stdout)
    if not m:
        return None, "FAIL (no metrics)"
    return m, f"OK (t={m.get('wall_time', 0.0):.3f}s)"


# ------------------------------------------- strategy-selection training (D-058)
# hybrid-ai's default learner chooses a whole strategy per run from the
# measured throughput of earlier runs of the same job (ai_models/select_state.txt).
# Before the measured trials of a configuration, untimed training runs on other
# seeds (2000 + k) let it try each arm; they stop once the context holds
# SELECT_TRAIN runs. Every training run is logged to results/select_training.csv.
SELECT_TRAIN = int(os.environ.get("SLHLB_SELECT_TRAIN", "6"))


def uses_selection(balancer: str, extra: list[str] | tuple = ()) -> bool:
    extra = list(extra)
    if balancer != "hybrid-ai":
        return False
    if "--learner" in extra:
        i = extra.index("--learner")
        return i + 1 < len(extra) and extra[i + 1] == "select"
    return True


def train_selector(workload: str, ranks: int, steps: int, hostfile: str = "", interface: str = "auto",
                   extra: list[str] | tuple = (), log=print, timeout: float = 600) -> None:
    if SELECT_TRAIN <= 0:
        return
    env = sim_env()
    out = SLHLB_DIR / "results" / "select_training.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        out.write_text("workload,ranks,extra,run,arm,aborted,wall_time,reward,context_runs\n")
    for k in range(SELECT_TRAIN + 1):            # +1: the first run may find the context already trained
        args = ["--balancer", "hybrid-ai", "--workload", workload, "--steps", str(steps),
                "--seed", str(2000 + k)] + list(extra)
        try:
            res = run_sim(mpirun_cmd(ranks, args, hostfile, interface, env), timeout, env)
        except subprocess.TimeoutExpired:
            log(f"  selection training {workload} @ {ranks} ranks, run {k + 1}: TIMEOUT")
            continue
        m = parse_metrics(res.stdout) if res.returncode == 0 else {}
        if not m:
            log(f"  selection training {workload} @ {ranks} ranks, run {k + 1}: FAIL (exit {res.returncode})")
            continue
        runs = m.get("select_runs", 0.0)
        t = m.get("select_time", 0.0)
        reward = m.get("select_cells", 0.0) / t if t > 0 else 0.0
        with out.open("a") as f:
            f.write(f"{workload},{ranks},{' '.join(extra)},{k + 1},{m.get('select_arm', '')},"
                    f"{int(m.get('select_aborted', 0))},{m.get('wall_time', 0.0):.6f},{reward:.6g},{runs:.0f}\n")
        log(f"  selection training {workload} @ {ranks} ranks, run {k + 1}: {m.get('select_arm', '?')} "
            f"t={m.get('wall_time', 0.0):.3f}s (context runs {runs:.0f})")
        if runs >= SELECT_TRAIN:
            break


def stderr_summary(stderr: str, max_lines: int = 12) -> str:
    """The informative part of a failed run's stderr.

    Open MPI prints errors inside a box of '-----' lines, so the last line of
    stderr is always the border and says nothing. Drop border/blank lines and
    keep the last few real ones.
    """
    lines = [l.rstrip() for l in (stderr or "").splitlines()]
    lines = [l for l in lines if l.strip() and set(l.strip()) != {"-"}]
    return "\n".join(lines[-max_lines:])


def parse_metrics(stdout: str) -> dict:
    metrics = {}
    for line in stdout.splitlines():
        if line.startswith("METRIC_"):
            key, _, value = line.partition(": ")
            k = key.replace("METRIC_", "").lower()
            try:
                # "69.80%" -> 69.80: METRIC_AVG_CPU_UTIL is printed with a % sign
                metrics[k] = float(value.strip().rstrip("%"))
            except ValueError:
                metrics[k] = value
    return metrics


if __name__ == "__main__":
    # Diagnostic: launch ONE run exactly as the experiment drivers do and show
    # everything. Usage (from slhlb/):
    #   python3 scripts/mpi_launch.py RANKS [simulator args...]
    #   python3 scripts/mpi_launch.py 3 --balancer baseline --workload heat --steps 5
    import sys
    ranks = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    sim_args = sys.argv[2:] or ["--balancer", "baseline", "--workload", "heat", "--steps", "5"]
    env = sim_env()
    cmd = mpirun_cmd(ranks, sim_args, str(SLHLB_DIR / "cluster_hosts"), "auto", env)
    print("COMMAND:", " ".join(cmd), flush=True)
    res = run_sim(cmd, 300, env)
    print("EXIT CODE:", res.returncode)
    print("----- STDOUT (last 40 lines) -----")
    print("\n".join(res.stdout.splitlines()[-40:]))
    print("----- STDERR (full) -----")
    print(res.stderr)
