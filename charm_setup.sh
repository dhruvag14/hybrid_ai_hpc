#!/usr/bin/env bash
# ==============================================================================
# Charm++ baseline (D-082): fetch Charm++ v8.1.0 once on the master, build its
# MPI machine layer (on the cluster's Open MPI, so it is launched by mpirun
# with the same binding as slhlb_sim), build the heat baseline
# (charm_bench/heat) in FP64 and FP32, and copy both executables to the same
# path on every worker.
#
# Usage (on the master, once after deploying the package):
#   ./charm_setup.sh
# Re-running rebuilds the baseline; the Charm++ build in ~/charm_src is kept.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"
CHARM_TAG=v8.1.0
CHARM_HOME="$HOME/charm_src/charm"
ARCH=mpi-linux-x86_64
CHARMC="$CHARM_HOME/$ARCH/bin/charmc"
BIN="$SCRIPT_DIR/charm_bench/bin"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)

if [ ! -d "$CHARM_HOME/.git" ]; then
    echo "[1/4] Cloning Charm++ $CHARM_TAG into $CHARM_HOME ..."
    mkdir -p "$HOME/charm_src"
    git clone -q --depth 1 --branch "$CHARM_TAG" https://github.com/charmplusplus/charm.git "$CHARM_HOME" \
        || { echo "[!] clone failed"; exit 1; }
else
    echo "[1/4] Charm++ already in $CHARM_HOME"
fi

if [ ! -x "$CHARMC" ]; then
    echo "[2/4] Building Charm++ ($ARCH, --with-production), about 10 min ..."
    if ! (cd "$CHARM_HOME" && ./build charm++ "$ARCH" --with-production -j8 > "$HOME/charm_src/build.log" 2>&1); then
        echo "[!] Charm++ build failed, last lines of ~/charm_src/build.log:"; tail -20 "$HOME/charm_src/build.log"; exit 1
    fi
else
    echo "[2/4] Charm++ $ARCH already built"
fi

echo "[3/4] Building the heat baseline (FP64 and FP32, -O3 -march=native) ..."
B="$SCRIPT_DIR/charm_bench/build"
rm -rf "$B" && mkdir -p "$B" "$BIN" && cp "$SCRIPT_DIR"/charm_bench/heat/* "$B"/
if ! (cd "$B" && make CHARMC="$CHARMC" > build.log 2>&1); then
    echo "[!] build failed, last lines of $B/build.log:"; tail -20 "$B/build.log"; exit 1
fi
cp "$B/charm_heat_fp64" "$B/charm_heat_fp32" "$BIN/"
ls -l "$BIN"

echo "[4/4] Copying the executables to the workers ..."
MY_IPS=" $(hostname -I) "
for n in "${NODES[@]}"; do
    case "$MY_IPS" in *" $n "*) continue ;; esac
    if ssh "${SSH_OPTS[@]}" "$CLUSTER_USER@$n" "mkdir -p '$BIN'" \
       && scp -q "${SSH_OPTS[@]}" "$BIN"/charm_heat_fp64 "$BIN"/charm_heat_fp32 "$CLUSTER_USER@$n:$BIN/"; then
        echo "    $n ok"
    else
        echo "[!] copy to $n failed"; exit 1
    fi
done
echo "[✓] Charm++ baseline ready: ./charm_campaign.sh fast"
