#!/usr/bin/env bash
# ==============================================================================
# AMReX baseline (D-077): fetch AMReX 26.10 once on the master, build the heat
# baseline (amrex_bench/heat) in FP64 and FP32 with GNU make (no cmake
# needed), and copy both executables to the same path on every worker.
#
# Usage (on the master, once after deploying the package):
#   ./amrex_setup.sh
# Re-running rebuilds; the AMReX clone in ~/amrex_src is kept.
# ==============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"
AMREX_TAG=26.10
AMREX_HOME="$HOME/amrex_src/amrex"
BIN="$SCRIPT_DIR/amrex_bench/bin"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)

if [ ! -d "$AMREX_HOME/.git" ]; then
    echo "[1/3] Cloning AMReX $AMREX_TAG into $AMREX_HOME ..."
    mkdir -p "$HOME/amrex_src"
    git clone -q --depth 1 --branch "$AMREX_TAG" https://github.com/AMReX-Codes/amrex.git "$AMREX_HOME" \
        || { echo "[!] clone failed"; exit 1; }
else
    echo "[1/3] AMReX already in $AMREX_HOME ($(git -C "$AMREX_HOME" describe --tags 2>/dev/null))"
fi

echo "[2/3] Building the heat baseline (FP64 and FP32, -O3 -march=native) ..."
mkdir -p "$BIN"
for P in DOUBLE FLOAT; do
    B="$SCRIPT_DIR/amrex_bench/build_$P"
    rm -rf "$B" && mkdir -p "$B" && cp "$SCRIPT_DIR"/amrex_bench/heat/* "$B"/
    if ! (cd "$B" && make -j"$(nproc)" AMREX_HOME="$AMREX_HOME" PRECISION=$P > build.log 2>&1); then
        echo "[!] build $P failed, last lines of $B/build.log:"; tail -20 "$B/build.log"; exit 1
    fi
    EX=$(ls "$B"/*.ex | head -1)
    [ "$P" = DOUBLE ] && cp "$EX" "$BIN/amrex_heat_fp64" || cp "$EX" "$BIN/amrex_heat_fp32"
done
ls -l "$BIN"

echo "[3/3] Copying the executables to the workers ..."
MY_IPS=" $(hostname -I) "
for n in "${NODES[@]}"; do
    case "$MY_IPS" in *" $n "*) continue ;; esac
    if ssh "${SSH_OPTS[@]}" "$CLUSTER_USER@$n" "mkdir -p '$BIN'" \
       && scp -q "${SSH_OPTS[@]}" "$BIN"/amrex_heat_fp64 "$BIN"/amrex_heat_fp32 "$CLUSTER_USER@$n:$BIN/"; then
        echo "    $n ok"
    else
        echo "[!] copy to $n failed"; exit 1
    fi
done
echo "[✓] AMReX baseline ready: ./amrex_campaign.sh fast"
