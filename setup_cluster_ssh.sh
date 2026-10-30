#!/usr/bin/env bash
# ==============================================================================
# setup_cluster_ssh.sh
# ==============================================================================
# Configures passwordless SSH from the Head Node (line 1 of cluster_hosts) to
# every node in cluster_hosts, including itself (mpirun also ssh-es to the
# local host entry).
#
# Run this ON THE MASTER NODE only:
#   ./setup_cluster_ssh.sh [user]      # default user: current user
# Open MPI is launched with plm_rsh_no_tree_spawn=1, so workers never need to
# ssh to each other.
# ==============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${1:-}" ]; then export SLHLB_USER="$1"; fi
source "$SCRIPT_DIR/cluster_env.sh"
USER_NAME="$CLUSTER_USER"

echo "================================================================="
echo "   SL-HLB Cluster: Passwordless SSH Setup                        "
echo "================================================================="
echo "[*] Head Node: $(hostname) ($(whoami))"
echo "[*] Source Hostfile: $HOSTFILE"
echo "[*] Target Cluster Nodes (${NUM_NODES} found): ${NODES[*]}"
echo "[*] Remote user: $USER_NAME"
echo "================================================================="

# 1. Generate SSH Key if not exists
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
KEY_FILE="$HOME/.ssh/id_ed25519"
if [ ! -f "$KEY_FILE" ]; then
    echo "  -> Generating new cluster SSH key ($KEY_FILE)..."
    ssh-keygen -t ed25519 -N "" -f "$KEY_FILE"
else
    echo "  [✓] Existing SSH key found at $KEY_FILE"
fi

# 2. SSH client config: accept a node's host key the first time, then pin it.
#    (The old config disabled host-key checking and discarded known_hosts.)
SSH_CONFIG="$HOME/.ssh/config"
echo "  -> Updating ~/.ssh/config for parsed cluster nodes..."
touch "$SSH_CONFIG"
for ip in "${NODES[@]}"; do
    if ! grep -qx "Host $ip" "$SSH_CONFIG" 2>/dev/null; then
        cat << EOF >> "$SSH_CONFIG"

# SL-HLB Cluster Node
Host $ip
    User $USER_NAME
    StrictHostKeyChecking accept-new
    ConnectTimeout 5
    LogLevel ERROR
EOF
    fi
done
chmod 600 "$SSH_CONFIG"

# 3. Distribute Public Key to each cluster node
echo ""
echo "[*] Copying SSH public key to all nodes..."
echo "    NOTE: You will be asked for the password of '$USER_NAME' once per node."
echo ""

for ip in "${NODES[@]}"; do
    echo "  -> Authorizing key on $USER_NAME@$ip..."
    ssh-copy-id -i "${KEY_FILE}.pub" "$USER_NAME@$ip" || echo "     [!] ssh-copy-id failed for $ip"
done

# 4. Verify passwordless access
echo ""
echo "================================================================="
echo "   Verifying Passwordless SSH Access Across Cluster Nodes...     "
echo "================================================================="

ALL_SUCCESS=true
for ip in "${NODES[@]}"; do
    echo -n "  Testing connection to $USER_NAME@$ip... "
    if cluster_ssh "$ip" "echo OK: \$(hostname) - \$(nproc) logical CPUs" 2>/dev/null; then
        :
    else
        echo "FAILED!"
        ALL_SUCCESS=false
    fi
done

echo ""
if [ "$ALL_SUCCESS" = true ]; then
    echo "================================================================="
    echo "   [✓] SUCCESS: Passwordless SSH is fully verified across all nodes!"
    echo "================================================================="
else
    echo "================================================================="
    echo "   [!] WARNING: One or more nodes failed passwordless check."
    echo "       Please re-run this script or check network connectivity."
    echo "================================================================="
    exit 1
fi
