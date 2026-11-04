#!/usr/bin/env python3
"""
package_cluster.py
==================
Builds slhlb_cluster_package.tar.gz: the deployable SL-HLB tree that is copied
to every cluster node and extracted to the SAME path on each of them.

    python package_cluster.py          (works on Windows or Linux)

Because the package is usually built on Windows:
  * text files are normalised to LF line endings (a CRLF shell script fails
    on Ubuntu with "bash\\r: No such file or directory"),
  * *.sh and scripts/*.py get mode 0755 inside the archive, so no chmod is
    needed after extraction,
  * PACKAGE_MANIFEST.txt (sha256 of every file) is embedded so nodes can be
    compared after deployment.

Excluded: venv/, LibTorch, unpacked ONNX Runtime (the .tgz is shipped and
extracted by cluster_node_setup.sh), build outputs, results, caches.
"""

import hashlib
import io
import os
import tarfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ARCHIVE = PROJECT_ROOT / "slhlb_cluster_package.tar.gz"

INCLUDE_DIRS = [
    "src",
    "ai_models",
    "scripts",
    "analysis",
    "docs",
    "data",          # real carbon-intensity trace (required at run time)
    "amrex_bench",   # AMReX heat baseline sources (D-077)
    "charm_bench",   # Charm++ heat baseline sources (D-082)
]

INCLUDE_FILES = [
    "Makefile",
    "requirements.txt",
    "cluster_hosts",
    "cluster_env.sh",
    "cluster_node_setup.sh",
    "setup_cluster_ssh.sh",
    "test_cluster_network.sh",
    "run_cluster_suite.sh",
    "network_regime.sh",
    "phase0_check.sh",
    "phase1_check.sh",
    "engine_check.sh",
    "contention_check.sh",
    "phase2_check.sh",
    "phase3_check.sh",
    "phase4_check.sh",
    "phase5_check.sh",
    "phase6_check.sh",
    "anomaly_check.sh",
    "phase7_campaign.sh",
    "phase9_campaign.sh",
    "phase10_campaign.sh",
    "amrex_setup.sh",
    "amrex_campaign.sh",
    "charm_setup.sh",
    "charm_campaign.sh",
    "deploy_cluster.sh",
    "watch_cluster.sh",
    "package_cluster.py",
    "onnxruntime-linux-x64-1.18.0.tgz",
    "README.md",
    "ARCHITECTURE.md",
    "FLOW.md",
    "AGENTS.md",
    "DECISION_LOG.md",
    "AGENT_SESSION_LOG.md",
]

TEXT_SUFFIXES = {".c", ".h", ".cpp", ".py", ".sh", ".md", ".txt", ".csv", ".json", ".tex", ""}
EXCLUDE_SUFFIXES = {".pyc", ".o", ".so", ".tmp"}
EXCLUDE_DIRS = {"__pycache__", ".git", "venv", "libtorch", "build", "bin", "tmp_build_dir",
                "onnxruntime-linux-x64-1.16.3", "onnxruntime-linux-x64-1.18.0"}
EXCLUDE_FILES = {"slhlb_sim", "test_zoltan_wrapper", "test_zoltan_real",
                 "workload1_convergence", "workload1_poisson_test"}


def should_include(path: Path) -> bool:
    rel_parts = path.relative_to(PROJECT_ROOT).parts
    if any(part in EXCLUDE_DIRS for part in rel_parts):
        return False
    return path.suffix not in EXCLUDE_SUFFIXES and path.name not in EXCLUDE_FILES


def collect_files():
    files = []
    for fname in INCLUDE_FILES:
        p = PROJECT_ROOT / fname
        if p.is_file():
            files.append(p)
        else:
            print(f"[!] Missing (skipped): {fname}")
    for dname in INCLUDE_DIRS:
        d = PROJECT_ROOT / dname
        if not d.is_dir():
            continue
        for root, _, filenames in os.walk(d):
            for f in filenames:
                file_path = Path(root) / f
                if should_include(file_path):
                    files.append(file_path)
    return sorted(set(files))


def file_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    is_text = path.suffix in TEXT_SUFFIXES and b"\0" not in data[:4096]
    return data.replace(b"\r\n", b"\n") if is_text else data


def file_mode(rel: Path) -> int:
    if rel.suffix == ".sh" or (rel.parts[0] == "scripts" and rel.suffix == ".py"):
        return 0o755
    return 0o644


def add_bytes(tar: tarfile.TarFile, arcname: str, data: bytes, mode: int, mtime: float) -> None:
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mode = mode
    info.mtime = int(mtime)
    tar.addfile(info, io.BytesIO(data))


def main():
    print("[*] Collecting files for cluster deployment...")
    files = collect_files()
    print(f"[*] Found {len(files)} files to package.")

    manifest = []
    now = time.time()
    with tarfile.open(ARCHIVE, "w:gz") as tar:
        for f in files:
            rel = f.relative_to(PROJECT_ROOT)
            data = file_bytes(f)
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {rel.as_posix()}")
            add_bytes(tar, f"slhlb/{rel.as_posix()}", data, file_mode(rel), f.stat().st_mtime)
        header = f"# SL-HLB cluster package built {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        add_bytes(tar, "slhlb/PACKAGE_MANIFEST.txt",
                  (header + "\n".join(manifest) + "\n").encode(), 0o644, now)

    size_mb = ARCHIVE.stat().st_size / (1024 * 1024)
    print("\n============================================================")
    print("   [SUCCESS] Cluster package created")
    print("============================================================")
    print(f"  -> {ARCHIVE.name} ({size_mb:.2f} MB, {len(files)} files + manifest)")
    print("  Deploy: copy to every node, then `tar -xzf slhlb_cluster_package.tar.gz`")
    print("          in the same parent directory (e.g. /home/<user>) on all nodes.")
    print("============================================================")


if __name__ == "__main__":
    main()
