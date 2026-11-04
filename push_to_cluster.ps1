<#
.SYNOPSIS
  Build the cluster package on this PC and update all cluster nodes over the network.

.DESCRIPTION
  1. python package_cluster.py            -> slhlb_cluster_package.tar.gz
  2. scp it to the master (Windows' built-in OpenSSH client)
  3. on the master: ./deploy_cluster.sh, which copies it to the workers,
     rebuilds on all nodes and checks they built the same sources.
  The master's address is remembered in .cluster_master next to this script,
  so after the first run plain .\push_to_cluster.ps1 is enough. The college
  network gives the master a new 172.1.46.x address now and then: pass
  -Master again when it changes (`hostname -I` on the master shows it).

.EXAMPLE
  .\push_to_cluster.ps1 -Master 172.1.46.57
  .\push_to_cluster.ps1                     # same master as last time
  .\push_to_cluster.ps1 -Setup              # also cluster_node_setup.sh (sudo)
  .\push_to_cluster.ps1 -NoBuild            # send the existing package as is
#>
param(
    [string]$Master = "",
    [string]$User = "Lab703",
    [string]$RemoteDir = "slhlb",     # folder on the nodes, relative to home
    [switch]$Setup,
    [switch]$NoBuild
)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
$memo = Join-Path $here ".cluster_master"

if ($Master -eq "") {
    if (Test-Path $memo) { $Master = (Get-Content $memo -TotalCount 1).Trim() }
    if ($Master -eq "") { throw "Give the master's address once: .\push_to_cluster.ps1 -Master <ip>" }
} else {
    Set-Content -Path $memo -Value $Master -Encoding ascii
}
foreach ($tool in "ssh", "scp") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "$tool not found: enable Windows' 'OpenSSH Client' (Settings > System > Optional features)."
    }
}

$pkg = Join-Path $here "slhlb_cluster_package.tar.gz"
if (-not $NoBuild) {
    Write-Host "[1/3] Building the package..."
    & python package_cluster.py | Select-String -Pattern "->|Missing|Error" | ForEach-Object { Write-Host "  $_" }
    if ($LASTEXITCODE -ne 0) { throw "package_cluster.py failed" }
}
if (-not (Test-Path $pkg)) { throw "$pkg not found" }

$target = "$User@$Master"
$remotePkg = "slhlb_cluster_package.tar.gz"          # in the master's home folder
Write-Host "[2/3] Copying to $target ..."
& scp -o ConnectTimeout=10 $pkg "${target}:$remotePkg"
if ($LASTEXITCODE -ne 0) { throw "scp to $target failed (address changed? SSH server running on the master?)" }

Write-Host "[3/3] Deploying from the master to all nodes..."
$flag = ""
if ($Setup) { $flag = " --setup" }
# Unpack deploy_cluster.sh itself first, so the very first push works too.
$cmd = "mkdir -p ~/$RemoteDir && tar xzmf ~/$remotePkg --strip-components=1 -C ~/$RemoteDir slhlb/deploy_cluster.sh slhlb/cluster_env.sh " +
       "&& chmod +x ~/$RemoteDir/deploy_cluster.sh && cd ~/$RemoteDir && ./deploy_cluster.sh ~/$remotePkg$flag"
& ssh -t -o ConnectTimeout=10 $target $cmd
if ($LASTEXITCODE -ne 0) { throw "deploy on the master failed (see the messages above)" }
Write-Host "Done: all nodes run the package built just now."
