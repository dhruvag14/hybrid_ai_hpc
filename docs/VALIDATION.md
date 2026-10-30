# Solver Validation

The benchmark workloads are real PDE solvers, so they are checked against
published or exact solutions. `run_cluster_suite.sh` repeats both checks on
the cluster in **Phase 0** (results in `results/validation_*.log` and
`results/ghia_validation.csv`).

```bash
mpirun -n 4 ./scripts/slhlb_sim --validate ghia     # or: make validate-ghia
mpirun -n 4 ./scripts/slhlb_sim --validate heat     # or: make validate-heat
```
Options: `--blocks-per-side M` (default 4), `--block-cells n` (default 32),
`--t-end T` (default 25 for Ghia, 0.002 for heat).

## 1. Navier–Stokes: lid-driven cavity, Re = 100

**Method.** Artificial compressibility (Chorin 1967) on a cell-centred grid:
central differences, forward-backward time stepping (velocity, halo exchange,
pressure), pressure smoothing ε = 0.5·c·Δx, artificial sound speed c = 3,
ν = 0.01, lid velocity 1. Run to t = 25 (steady state).

**Reference.** Ghia, U., Ghia, K. N. & Shin, C. T. (1982). *High-Re solutions
for incompressible flow using the Navier–Stokes equations and a multigrid
method.* J. Comput. Phys. 48, 387–411. Tables I and II, Re = 100: u along the
vertical centre line x = 0.5, v along the horizontal centre line y = 0.5
(15 interior points each; walls excluded).

**Result (2026-10-22, WSL test machine, 4 MPI ranks, 128×128 grid as 4×4 blocks of 32²):**

| Quantity | RMS error | Max error |
|---|---|---|
| u(x = 0.5, y) | 0.0017 | 0.0030 |
| v(x, y = 0.5) | 0.0042 | 0.0078 |

Errors are below 1 % of the lid velocity. Steady-state mean |∇·u| = 0.012;
it is not zero because the pressure-smoothing term needed against odd–even
decoupling on a collocated grid leaves a small O(Δx) divergence. This is a
known property of the scheme, reported rather than hidden.

**Decomposition independence.** The same run to t = 3 on 1, 2, 4 and 8 ranks
gives identical results to every printed digit (u RMS 0.02627, v RMS 0.03266,
divergence 1.828454e-02), so the halo exchange is exact.

## 2. Heat equation

**Method.** Explicit FTCS, κ = 1, Δt = 0.2·Δx²/κ, zero-flux walls.

**Reference.** Exact solution for a Gaussian in an infinite domain:
T(r, t) = (σ₀²/σ²(t)) · exp(−r² / 2σ²(t)), σ²(t) = σ₀² + 2κt, with σ₀ = 0.05
centred at (0.5, 0.5). Run to t = 0.002, so the walls (≥ 6σ away) do not matter.

**Result (WSL, 4 ranks, 128×128):** relative L2 error 5.7 × 10⁻⁴, max absolute
error 3.3 × 10⁻⁴ (peak value 0.38).

## 3. Conservation in the benchmark runs

Heat runs report `METRIC_HEAT_CONSERVATION_ERR`: |final energy − (initial +
injected)| / (initial + injected). Measured 2 × 10⁻⁶ – 1.3 × 10⁻⁴ (WSL, 4–8
ranks, with AMR and approximation). The small residual comes from the
non-conservative coarse–fine interface treatment (ghost values are resampled,
fluxes are not corrected).

## 4. Cluster results

First v6 cluster run, 2026-10-23 (3 × i9-12900, 16 ranks spread over the
three nodes, halo exchange over the 100 Mbit/s Ethernet link): the results are
**identical to the WSL runs** — Ghia u RMS 0.00167, v RMS 0.00420; heat
relative L2 5.7 × 10⁻⁴. The Ghia check took about 74 s on the cluster (it is
communication-bound). Benchmark heat runs: conservation error
5 × 10⁻¹¹ – 4 × 10⁻⁵. See analysis/CLUSTER_RUN_2026-10-23.md.
