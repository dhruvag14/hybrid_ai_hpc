#!/usr/bin/env bash
# ==============================================================================
# cluster_node_setup.sh
# ==============================================================================
# Prepares a physical Ubuntu node to join the SL-HLB HPC Cluster:
# 1. Installs OpenMPI, Trilinos Zoltan, C/C++ compiler, Python3
# 2. Configures firewall (UFW) to allow traffic from every node in cluster_hosts
# 3. Grants persistent read access to Intel RAPL energy counters
# 4. Extracts ONNX Runtime C++ v1.18.0 & registers it with ldconfig
# 5. Python virtual environment (master node only, unless --full)
# 6. Compiles simulator binaries (`scripts/slhlb_sim`)
#
# Run this ON ALL 3 COMPUTERS, from the same path (e.g. /home/<user>/slhlb).
#   ./cluster_node_setup.sh          # role auto-detected from cluster_hosts
#   ./cluster_node_setup.sh --full   # force Python env on a worker too
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

FULL=0
if [ "${1:-}" = "--full" ]; then FULL=1; fi

# Role: master if one of this machine's IPv4 addresses is line 1 of cluster_hosts.
ROLE="worker"
MY_IPS="$(hostname -I 2>/dev/null || true)"
for ip in $MY_IPS; do
    if [ "$ip" = "$HEAD_IP" ]; then ROLE="master"; fi
done
IN_HOSTFILE=0
for ip in $MY_IPS; do
    for n in "${NODES[@]}"; do
        if [ "$ip" = "$n" ]; then IN_HOSTFILE=1; fi
    done
done

echo "================================================================="
echo "   SL-HLB Framework: Cluster Node Environment Setup             "
echo "================================================================="
echo "[*] Working directory: $SCRIPT_DIR"
echo "[*] Node Hostname: $(hostname)"
echo "[*] Node IPs: ${MY_IPS:-unknown}"
echo "[*] Role: $ROLE"
echo "[*] Current User: $(whoami)"
echo "[*] Date: $(date)"
echo "================================================================="
if [ "$IN_HOSTFILE" -eq 0 ]; then
    echo "  [!] WARNING: none of this node's IPs appear in cluster_hosts."
    echo "      Check the router's DHCP leases / static IPs and update cluster_hosts."
fi

# ------------------------------------------------------------------------------
# 1. Install System Dependencies
# ------------------------------------------------------------------------------
echo ""
echo "[1/6] Checking system packages..."
if command -v mpicc &> /dev/null && command -v make &> /dev/null && [ -f /usr/include/trilinos/zoltan.h ] && command -v python3 &> /dev/null && command -v flock &> /dev/null; then
    echo "  [✓] OpenMPI, Trilinos Zoltan, build tools, and Python3 already installed. Skipping apt-get."
elif command -v apt-get &> /dev/null; then
    echo "  -> Waiting for any background apt/dpkg locks to release..."
    while sudo fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1 || sudo fuser /var/lib/apt/lists/lock >/dev/null 2>&1; do
        echo "     [!] Apt lock held by background updater. Waiting 5 seconds..."
        sleep 5
    done
    echo "  -> Installing OpenMPI, Zoltan, build tools, and libraries..."
    sudo apt-get update -y
    sudo apt-get install -y \
        build-essential \
        g++ \
        gcc \
        make \
        openmpi-bin \
        libopenmpi-dev \
        libtrilinos-zoltan-dev \
        python3 \
        python3-pip \
        python3-venv \
        python3-dev \
        tar \
        gzip \
        wget \
        curl \
        hwloc \
        numactl \
        util-linux \
        openssh-server
    echo "  [✓] System packages installed successfully."
fi
echo "  [*] $(mpirun --version 2>/dev/null | head -n 1)  (must be identical on all nodes)"

# ------------------------------------------------------------------------------
# 2. Configure Firewall for Cluster Nodes
# ------------------------------------------------------------------------------
echo ""
echo "[2/6] Configuring firewall for MPI cluster communications..."
if command -v ufw &> /dev/null; then
    if sudo ufw status | grep -q "Status: active"; then
        echo "  -> UFW firewall is active. Permitting cluster nodes from cluster_hosts..."
        sudo ufw allow 22/tcp comment "SSH Cluster Access" || true
        # Open MPI uses dynamic TCP ports, so allow all traffic from cluster peers.
        for node_ip in "${NODES[@]}"; do
            sudo ufw allow from "$node_ip" to any comment "SLHLB Cluster Node" || true
        done
        echo "  [✓] Firewall configured."
    else
        echo "  [✓] UFW firewall is inactive (all internal ports accessible)."
    fi
fi

# Ensure SSH service is running
sudo systemctl enable --now ssh 2>/dev/null || true

# ------------------------------------------------------------------------------
# 3. Intel RAPL energy counters (readable without root, persistent)
# ------------------------------------------------------------------------------
echo ""
echo "[3/6] Configuring Intel RAPL hardware power counter permissions..."
# Since the 2020 PLATYPUS fix (CVE-2020-8694) energy_uj is root-only. A plain
# chmod is lost on reboot; a tmpfiles.d rule re-applies it at every boot.
RAPL_RULE=/etc/tmpfiles.d/slhlb-rapl.conf
if [ -d /sys/class/powercap/intel-rapl ]; then
    sudo tee "$RAPL_RULE" > /dev/null << 'EOF'
# SL-HLB: let unprivileged MPI ranks read package energy counters
z /sys/class/powercap/intel-rapl:*/energy_uj 0444 - - -
z /sys/class/powercap/intel-rapl:*/max_energy_range_uj 0444 - - -
z /sys/class/powercap/intel-rapl:*:*/energy_uj 0444 - - -
z /sys/class/powercap/intel-rapl:*:*/max_energy_range_uj 0444 - - -
EOF
    sudo systemd-tmpfiles --create "$RAPL_RULE" 2>/dev/null || true
    sudo chmod a+r /sys/class/powercap/intel-rapl/intel-rapl:*/energy_uj 2>/dev/null || true
    if [ -r /sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj ]; then
        echo "  [✓] RAPL readable (persists across reboots via $RAPL_RULE)."
    else
        echo "  [!] RAPL still not readable; METRIC_REAL_RAPL_* will be 0 on this node."
    fi
else
    echo "  [!] No intel-rapl powercap interface on this node; RAPL metrics unavailable."
fi

# ------------------------------------------------------------------------------
# 4. Extract & Link ONNX Runtime C++ Library (v1.18.0)
# ------------------------------------------------------------------------------
echo ""
echo "[4/6] Setting up ONNX Runtime C++ engine..."
ONNX_DIR="$SCRIPT_DIR/onnxruntime-linux-x64-1.18.0"
ONNX_TAR="$SCRIPT_DIR/onnxruntime-linux-x64-1.18.0.tgz"

if [ ! -d "$ONNX_DIR" ]; then
    if [ -f "$ONNX_TAR" ]; then
        echo "  -> Extracting local $ONNX_TAR..."
        tar -xzf "$ONNX_TAR"
    else
        echo "  -> Downloading ONNX Runtime v1.18.0 from GitHub..."
        wget -q --show-progress "https://github.com/microsoft/onnxruntime/releases/download/v1.18.0/onnxruntime-linux-x64-1.18.0.tgz"
        tar -xzf "onnxruntime-linux-x64-1.18.0.tgz"
    fi
fi

if [ -f "$ONNX_DIR/lib/libonnxruntime.so" ]; then
    echo "  [✓] ONNX Runtime library verified at $ONNX_DIR/lib/libonnxruntime.so"
else
    echo "  [✗] ERROR: libonnxruntime.so not found!"
    exit 1
fi

# Belt and braces: the binary also carries an rpath to this directory.
echo "  -> Registering ONNX Runtime in system ldconfig..."
echo "$ONNX_DIR/lib" | sudo tee /etc/ld.so.conf.d/slhlb_onnx.conf > /dev/null
sudo ldconfig

# ------------------------------------------------------------------------------
# 5. Python Virtual Environment (master only: trainer + analysis run there)
# ------------------------------------------------------------------------------
echo ""
echo "[5/6] Configuring Python virtual environment..."
if [ "$ROLE" = "master" ] || [ "$FULL" -eq 1 ]; then
    VENV_DIR="$SCRIPT_DIR/venv"
    if [ ! -d "$VENV_DIR" ]; then
        echo "  -> Creating isolated virtual environment at $VENV_DIR..."
        python3 -m venv "$VENV_DIR"
    fi

    source "$VENV_DIR/bin/activate"
    pip install --upgrade pip -q

    # CPU-only PyTorch wheels: the default index pulls multi-GB CUDA builds.
    echo "  -> Installing CPU PyTorch..."
    pip install -q --index-url https://download.pytorch.org/whl/cpu "torch>=2.0.0"
    echo "  -> Installing remaining Python dependencies..."
    pip install -q -r "$SCRIPT_DIR/requirements.txt"

    echo "  [✓] Python environment ready: $(python3 --version)"
else
    echo "  [✓] Worker node: skipped (only the master runs Python). Use --full to force."
fi

# ------------------------------------------------------------------------------
# 6. Compile SL-HLB Simulator Binaries
# ------------------------------------------------------------------------------
echo ""
echo "[6/6] Compiling SL-HLB binaries..."
make clean   # binaries only; results/ is never touched (see `make clean-results`)
make all

if [ -x "$SCRIPT_DIR/scripts/slhlb_sim" ]; then
    echo "  [✓] Simulator binary compiled successfully: $SCRIPT_DIR/scripts/slhlb_sim"
    echo "  [*] Source fingerprint: $(cat src/*.c src/*.h src/*.cpp Makefile | sha256sum | cut -c1-16)  (test_cluster_network.sh compares nodes)"
else
    echo "  [✗] Compilation failed!"
    exit 1
fi

mkdir -p "$SCRIPT_DIR/results/figures"

echo ""
echo "================================================================="
echo "   [✓] NODE SETUP COMPLETE FOR $(hostname) ($ROLE)!"
echo "================================================================="
