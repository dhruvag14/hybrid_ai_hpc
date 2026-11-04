#ifndef SOLVERS_H
#define SOLVERS_H

/*
 * PDE solvers on the block domain (all cell-centred, 5-point stencils, one
 * ghost layer filled by domain_exchange):
 *
 *  Heat:   dT/dt = kappa * lap(T)                   explicit FTCS
 *  Navier: lid-driven cavity, Re = 1/nu = 100, artificial compressibility
 *          (Chorin 1967):
 *            du/dt + (u.grad)u = -grad p + nu lap u
 *            dp/dt + c^2 div u = eps_p lap p      (eps_p: pressure smoothing
 *                                                  against odd-even decoupling)
 *          forward-backward stepping: velocity first, halo exchange of (u,v),
 *          then pressure from the new velocity. At steady state div u -> 0 and
 *          the solution is the incompressible one (validated against
 *          Ghia, Ghia & Shin 1982, see --validate ghia).
 */

#include "domain.h"

#define HEAT_KAPPA        1.0
#define NS_NU             0.01     /* Re = U L / nu = 100 */
#define NS_C              3.0      /* artificial sound speed */
#define NS_EPS_FACTOR     0.5      /* eps_p = factor * c * dx */
/* Advection-diffusion (D-072): dT/dt + a.grad T = kappa lap T, constant
   velocity a = (ADV_U, ADV_V) > 0, first-order upwind, explicit:
     T' = T + r lap T - cx (T - T_W) - cy (T - T_S),
   r = kappa dt/dx^2, cx = ADV_U dt/dx, cy = ADV_V dt/dx. Monotone (every
   weight >= 0) when 4r + cx + cy <= 1; the time step keeps it at 0.8 on the
   finest blocks. */
#define ADV_KAPPA         5e-4
#define ADV_U             1.0
#define ADV_V             0.5

typedef struct {
    double residual_sum;   /* navier: sum |du|+|dv| over updated cells */
    double cells;          /* cell updates performed                  */
} SolverStats;

/* Global time step for the finest resolution present (n_max cells/block). */
double solver_dt(const Domain *d, int n_max);

void heat_update(const Domain *d, Block *b, double dt, SolverStats *st);
void adv_update(const Domain *d, Block *b, double dt, SolverStats *st);
/* Scalar workloads (heat, advection-diffusion): one update of the field. */
void scalar_update(const Domain *d, Block *b, double dt, SolverStats *st);
/* r, cx, cy of a block with n cells per side for the time step dt. */
void solver_adv_coeffs(const Domain *d, int n, double dt, double *r, double *cx, double *cy);
void ns_velocity_update(const Domain *d, Block *b, double dt, SolverStats *st);
void ns_pressure_update(const Domain *d, Block *b, double dt, SolverStats *st);

/* A block with f32 != NULL (FP32 approximation, D-060) computes in single
   precision on f32; the halo exchange keeps working on f (see solvers.c). */

/* Split updates for communication/computation overlap (D-050): call with
   PART_INTERIOR while the halo exchange is in flight (no ghost reads), then
   PART_RING after it completes (writes the result back); PART_ALL = both.
   out must hold solver_scratch(b) doubles and stay the same between parts. */
enum { PART_ALL = 0, PART_INTERIOR = 1, PART_RING = 2 };
/* D-078: | PART_NOPUT on the last part of a scalar (heat / advdiff) update
   leaves the result in out (same layout as the block, ghost ring included)
   instead of copying it back; solver_commit_swap() then makes out the
   block's field buffer and hands the old one back as the next scratch. */
enum { PART_NOPUT = 4 };
size_t solver_scratch(const Block *b);
void   solver_commit_swap(Block *b, double **alt, size_t *alt_len);
void   heat_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part);
void   adv_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part);
void   ns_velocity_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part);
void   ns_pressure_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part);

/* Initial condition of the scenario (independent of the decomposition). */
void solver_init_block(const Domain *d, Block *b);
/* Perturbation event: heat blob / divergence-free vortex at block centre. */
void solver_inject_event(const Domain *d, Block *b);
/* Undivided-difference refinement indicator over the interior. */
double solver_indicator(const Domain *d, const Block *b);
double solver_refine_threshold(const Domain *d);
/* Same indicator, and in the same pass the max |value| of every field (D-065). */
double solver_indicator_max(const Domain *d, const Block *b, double *maxabs);

/* Diagnostics over the interior (ghosts must be current). */
double heat_total(const Domain *d, const Block *b);            /* integral of T */
void   ns_divergence(const Domain *d, const Block *b, double *sum_abs, double *cells);

/* Shadow starting state (D-038). Ghosts always come from the coarse ghosts.
   INJECT: coarse prolonged piecewise constant (v6 before D-038; overstates the
           error: the fine stencil sees 2x2 steps the coarse one does not).
   LINEAR: conservative linear prolongation (periodic samples).
   FINE0 : the block's real fine data saved when it was coarsened (exact
           reference for the first step; falls back to LINEAR if absent). */
enum { SHADOW_INJECT = 0, SHADOW_LINEAR = 1, SHADOW_FINE0 = 2 };

/* Shadow (full-resolution) step for approximate blocks: build a 2x-finer copy
   of b including ghosts; after both have stepped, block_shadow_error returns
   ||R(fine) - coarse|| / ||R(fine)|| over the interior (1-cell rim excluded),
   using the first nfc fields. FP32 blocks (D-060): the shadow is an FP64 copy
   at the block's own resolution and the error is ||R64 - R32|| / ||R64||. */
int    block_make_shadow(Block *b, int mode);   /* SHADOW_* below */
/* Error floor (D-038): the reference norm is at least ERR_FLOOR_FRAC x the
   problem's characteristic scale per cell (Navier: lid speed 1; heat: global
   RMS of T at t = 0), so blocks with (almost) no signal do not give huge
   relative errors from rounding noise. */
#define ERR_FLOOR_FRAC 0.01
void   solver_set_error_scale(double scale);
extern double g_shadow_last_num, g_shadow_last_den;   /* last sample (debug) */
double block_shadow_error(Block *b, int nfc);

#endif
