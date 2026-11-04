#!/usr/bin/env bash
# ==============================================================================
# deploy_cluster.sh — update every node from one package, over the network
# ==============================================================================
# Run ON THE MASTER, from its slhlb folder:
#   ./deploy_cluster.sh [PACKAGE]          # default: newest slhlb_cluster_package.tar.gz
#                                          #   in this folder, its parent or ~
#   ./deploy_cluster.sh [PACKAGE] --setup  # also run cluster_node_setup.sh on
#                                          #   every node (first install, new
#                                          #   system packages; asks for sudo)
# What it does:
#   1. unpacks the package over this folder (results/ and learned state stay;
#      file times = now, so make always rebuilds from the new sources);
#   2. copies it to every worker (scp, the master's SSH keys) and unpacks it
#      there at the same path;
#   3. rebuilds (`make all`) on all nodes at once, or runs cluster_node_setup.sh
#      with --setup;
#   4. checks that every node built the same sources (fingerprint as in
#      test_cluster_network.sh).
# Needs: passwordless SSH master -> workers (setup_cluster_ssh.sh). No sudo
# unless --setup.
# ==============================================================================
set -u

# Run from a copy: unpacking replaces this very file while bash reads it.
if [ -z "${SLHLB_DEPLOY_COPY:-}" ]; then
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    tmp="$(mktemp /tmp/slhlb_deploy.XXXXXX)"
    cp "${BASH_SOURCE[0]}" "$tmp"
    SLHLB_DEPLOY_COPY="$tmp" SLHLB_DEPLOY_DIR="$here" exec bash "$tmp" "$@"
fi
SCRIPT_DIR="$SLHLB_DEPLOY_DIR"
trap 'rm -f "$SLHLB_DEPLOY_COPY"' EXIT
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/cluster_env.sh"

PKG=""; SETUP=0
for a in "$@"; do
    case "$a" in
        --setup) SETUP=1 ;;
        *) PKG="$a" ;;
    esac
done
if [ -z "$PKG" ]; then
    PKG="$(ls -t "$SCRIPT_DIR"/slhlb_cluster_package.tar.gz "$SCRIPT_DIR"/../slhlb_cluster_package.tar.gz \
                 "$HOME"/slhlb_cluster_package.tar.gz 2>/dev/null | head -n 1)"
fi
if [ -z "$PKG" ] || [ ! -f "$PKG" ]; then
    echo "[!] Package not found. Usage: ./deploy_cluster.sh /path/to/slhlb_cluster_package.tar.gz"
    exit 1
fi
PKG="$(cd "$(dirname "$PKG")" && pwd)/$(basename "$PKG")"
if ! tar tzf "$PKG" slhlb/Makefile > /dev/null 2>&1; then
    echo "[!] $PKG is not an SL-HLB package (no slhlb/Makefile inside)"
    exit 1
fi
echo "[*] Package: $PKG ($(du -h "$PKG" | cut -f1), $(date -r "$PKG" '+%Y-%m-%d %H:%M'))"
echo "[*] Target:  $SCRIPT_DIR on ${NODES[*]}"

# Which node is this? The master must be the first line of cluster_hosts.
MY_IPS=" $(hostname -I 2>/dev/null) "
WORKERS=()
for n in "${NODES[@]}"; do
    case "$MY_IPS" in *" $n "*) ;; *) WORKERS+=("$n") ;; esac
done
if [ "${#WORKERS[@]}" -eq "$NUM_NODES" ]; then
    echo "[!] None of this machine's addresses is in cluster_hosts: run this on the master."
    exit 1
fi

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)
for w in "${WORKERS[@]}"; do
    if ! ssh "${SSH_OPTS[@]}" "$CLUSTER_USER@$w" true 2>/dev/null; then
        echo "[!] No passwordless SSH to $w: run ./setup_cluster_ssh.sh first."
        exit 1
    fi
done

# 1. master
echo "[1/4] Unpacking on the master..."
tar xzmf "$PKG" --strip-components=1 -C "$SCRIPT_DIR" || { echo "[!] unpack failed"; exit 1; }
chmod +x "$SCRIPT_DIR"/*.sh 2>/dev/null || true

# 2. workers: same folder path as here
echo "[2/4] Copying to ${#WORKERS[@]} worker(s)..."
REMOTE_PKG="/tmp/slhlb_cluster_package.tar.gz"
for w in "${WORKERS[@]}"; do
    if scp -q "${SSH_OPTS[@]}" "$PKG" "$CLUSTER_USER@$w:$REMOTE_PKG" \
        && ssh "${SSH_OPTS[@]}" "$CLUSTER_USER@$w" \
            "mkdir -p '$SCRIPT_DIR' && tar xzmf '$REMOTE_PKG' --strip-components=1 -C '$SCRIPT_DIR' && chmod +x '$SCRIPT_DIR'/*.sh && rm -f '$REMOTE_PKG'"; then
        echo "  $w: unpacked"
    else
        echo "  [!] $w: copy or unpack failed"; exit 1
    fi
done

# 3. build (in parallel) or full setup (one node after another: sudo prompts)
LOGDIR="$SCRIPT_DIR/results/logs"; mkdir -p "$LOGDIR"
TS=$(date +%Y%m%d_%H%M%S)
if [ "$SETUP" -eq 1 ]; then
    echo "[3/4] Running cluster_node_setup.sh on every node (enter sudo passwords when asked)..."
    (cd "$SCRIPT_DIR" && ./cluster_node_setup.sh) || { echo "[!] setup failed on the master"; exit 1; }
    for w in "${WORKERS[@]}"; do
        echo "  --- $w ---"
        ssh -t -o ConnectTimeout=10 "$CLUSTER_USER@$w" "cd '$SCRIPT_DIR' && ./cluster_node_setup.sh" \
            || { echo "[!] setup failed on $w"; exit 1; }
    done
else
    echo "[3/4] Building on all nodes..."
    pids=(); names=()
    (cd "$SCRIPT_DIR" && make all) > "$LOGDIR/build_master_$TS.log" 2>&1 & pids+=($!); names+=("master")
    for w in "${WORKERS[@]}"; do
        ssh "${SSH_OPTS[@]}" "$CLUSTER_USER@$w" "cd '$SCRIPT_DIR' && make all" > "$LOGDIR/build_${w}_$TS.log" 2>&1 &
        pids+=($!); names+=("$w")
    done
    fail=0
    for k in "${!pids[@]}"; do
        if wait "${pids[$k]}"; then echo "  ${names[$k]}: build OK"
        else
            echo "  [!] ${names[$k]}: build FAILED, last lines of $LOGDIR/build_${names[$k]}_$TS.log:"
            tail -n 15 "$LOGDIR/build_${names[$k]}_$TS.log" | sed 's/^/      /'
            fail=1
        fi
    done
    if [ "$fail" -ne 0 ]; then
        echo "[!] Build failed. If a library or package is missing: ./deploy_cluster.sh --setup"
        exit 1
    fi
fi

# 4. same sources everywhere
echo "[4/4] Checking every node has the same sources..."
FP_CMD="cd '$SCRIPT_DIR' && cat src/*.c src/*.h src/*.cpp Makefile | sha256sum | cut -c1-16"
LOCAL_FP="$(bash -c "$FP_CMD")"
ok=1
echo "  master: $LOCAL_FP"
for w in "${WORKERS[@]}"; do
    fp="$(ssh "${SSH_OPTS[@]}" "$CLUSTER_USER@$w" "$FP_CMD" 2>/dev/null)"
    bin="$(ssh "${SSH_OPTS[@]}" "$CLUSTER_USER@$w" "test -x '$SCRIPT_DIR/scripts/slhlb_sim' && echo yes || echo no" 2>/dev/null)"
    echo "  $w: ${fp:-?}  binary: $bin"
    if [ "$fp" != "$LOCAL_FP" ] || [ "$bin" != "yes" ]; then ok=0; fi
done
if [ "$ok" -eq 1 ]; then
    echo "[✓] All $NUM_NODES nodes updated and built from $(basename "$PKG")."
else
    echo "[!] Nodes differ: check the messages above."
    exit 1
fi
