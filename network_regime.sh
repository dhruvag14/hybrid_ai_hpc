#!/usr/bin/env bash
# ==============================================================================
# network_regime.sh  -  emulate a slow interconnect on the MPI card (D-053)
# ==============================================================================
# The paper compares balancers in two network regimes with ONE code version.
# The fast regime is the institute network as it is; the slow regime emulates
# the earlier 100 Mbit/s switch (measured then: ~300 us, 10.8 MB/s) with Linux
# traffic control on the cluster card (cl0) of EVERY node.
#
# Usage (on the master; asks for the sudo password on each node):
#   ./network_regime.sh slow      # 100 Mbit/s + 150 us one-way delay on cl0
#   ./network_regime.sh status    # show the qdisc on every node
#   ./network_regime.sh fast      # remove the emulation (back to normal)
#
# Then check with ./test_cluster_network.sh (the topology line shows the
# measured latency/bandwidth) and run ./run_cluster_suite.sh as usual.
# Always run "./network_regime.sh fast" afterwards. Only cl0 (the private MPI
# subnet) is shaped; the college connection on eno1 is not touched.
# ==============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/cluster_env.sh"

MODE="${1:-status}"
DEV="${SLHLB_SHAPE_DEV:-cl0}"
RATE="${SLHLB_SHAPE_RATE:-100mbit}"
DELAY="${SLHLB_SHAPE_DELAY:-150us}"

case "$MODE" in
  slow)   CMD="sudo tc qdisc replace dev $DEV root netem delay $DELAY rate $RATE && tc qdisc show dev $DEV" ;;
  fast)   CMD="sudo tc qdisc del dev $DEV root 2>/dev/null || true; tc qdisc show dev $DEV" ;;
  status) CMD="tc qdisc show dev $DEV" ;;
  *) echo "usage: $0 slow|fast|status"; exit 1 ;;
esac

for ip in "${NODES[@]}"; do
  echo "--- $ip ($MODE)"
  if [ "$ip" = "$HEAD_IP" ]; then
    bash -c "$CMD"
  else
    ssh -t "$CLUSTER_USER@$ip" "$CMD"
  fi
done
