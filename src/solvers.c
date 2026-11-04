/**
 * solvers.c — heat (FTCS) and artificial-compressibility Navier–Stokes on
 * ghost-padded blocks; indicators, events, diagnostics, shadow error.
 */
#include "solvers.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AT(f, n, i, j) (f)[(size_t)(j) * FSTRIDE(n) + (i)]

double solver_dt(const Domain *d, int n_max) {
    double dx = cell_dx(d, n_max);
    if (d->workload == WORKLOAD_HEAT)
        return 0.2 * dx * dx / HEAT_KAPPA;                 /* FTCS limit 0.25 */
    if (d->workload == WORKLOAD_ADVDIFF)                   /* 4r + cx + cy = 0.8 (D-072) */
        return 0.8 / (4.0 * ADV_KAPPA / (dx * dx) + (ADV_U + ADV_V) / dx);
    double dt_ac = dx / (1.0 + NS_C);                      /* acoustic CFL    */
    double dt_visc = dx * dx / (4.0 * NS_NU);              /* diffusion       */
    return 0.4 * (dt_ac < dt_visc ? dt_ac : dt_visc);
}

/* ------------------------------------------------------------------ kernels */
/* Cell loops for the split update (D-050). PART_INTERIOR: cells 2..n-1 (no
   ghost reads), PART_RING: the outer ring, PART_ALL: every cell. Each cell
   writes only its own entry of the scratch buffer from old values, so
   interior + ring gives exactly the same result as one full sweep. The inner
   loops are vectorised (restrict pointers, omp simd; D-060). */
#define CELL_RING(n, CELL)                                                         \
    do {                                                                           \
        for (int i_ = 1; i_ <= (n); i_++) { CELL(i_, 1); CELL(i_, (n)); }          \
        for (int j_ = 2; j_ <= (n) - 1; j_++) { CELL(1, j_); CELL((n), j_); }      \
    } while (0)
#define CELL_LOOP(n, part, CELL)                                                   \
    do {                                                                           \
        if ((part) == PART_RING) { CELL_RING(n, CELL); break; }                    \
        int lo_ = ((part) == PART_INTERIOR) ? 2 : 1;                               \
        int hi_ = ((part) == PART_INTERIOR) ? (n) - 1 : (n);                       \
        for (int j_ = lo_; j_ <= hi_; j_++) {                                      \
            _Pragma("omp simd")                                                    \
            for (int i_ = lo_; i_ <= hi_; i_++) CELL(i_, j_);                      \
        }                                                                          \
    } while (0)
#define CELL_LOOP_RES(n, part, CELL)                     /* with res += reduction */ \
    do {                                                                           \
        if ((part) == PART_RING) { CELL_RING(n, CELL); break; }                    \
        int lo_ = ((part) == PART_INTERIOR) ? 2 : 1;                               \
        int hi_ = ((part) == PART_INTERIOR) ? (n) - 1 : (n);                       \
        for (int j_ = lo_; j_ <= hi_; j_++) {                                      \
            _Pragma("omp simd reduction(+:res)")                                   \
            for (int i_ = lo_; i_ <= hi_; i_++) CELL(i_, j_);                      \
        }                                                                          \
    } while (0)

#define OUT(j) ((size_t)((j) - 1) * n)
#define HEAT_CELL(i, j) do {                                                                          \
        real c = AT(T, n, i, j);                                                                         \
        real lap = AT(T, n, i - 1, j) + AT(T, n, i + 1, j) + AT(T, n, i, j - 1) + AT(T, n, i, j + 1) - (real)4 * c; \
        AT(out, n, i, j) = c + r * lap;                                                               \
    } while (0)
#define ADV_CELL(i, j) do {                                                                           \
        real c = AT(T, n, i, j);                                                                      \
        real lap = AT(T, n, i - 1, j) + AT(T, n, i + 1, j) + AT(T, n, i, j - 1) + AT(T, n, i, j + 1) - (real)4 * c; \
        AT(out, n, i, j) = c + r * lap - cx * (c - AT(T, n, i - 1, j)) - cy * (c - AT(T, n, i, j - 1)); \
    } while (0)
#define NSV_CELL(i, j) do {                                                                           \
        real uc = AT(u, n, i, j), vc = AT(v, n, i, j);                                                   \
        real ux = (AT(u, n, i + 1, j) - AT(u, n, i - 1, j)) * i2dx;                                      \
        real uy = (AT(u, n, i, j + 1) - AT(u, n, i, j - 1)) * i2dx;                                      \
        real vx = (AT(v, n, i + 1, j) - AT(v, n, i - 1, j)) * i2dx;                                      \
        real vy = (AT(v, n, i, j + 1) - AT(v, n, i, j - 1)) * i2dx;                                      \
        real px = (AT(p, n, i + 1, j) - AT(p, n, i - 1, j)) * i2dx;                                      \
        real py = (AT(p, n, i, j + 1) - AT(p, n, i, j - 1)) * i2dx;                                      \
        real lu = (AT(u, n, i - 1, j) + AT(u, n, i + 1, j) + AT(u, n, i, j - 1) + AT(u, n, i, j + 1) - (real)4 * uc) * idx2; \
        real lv = (AT(v, n, i - 1, j) + AT(v, n, i + 1, j) + AT(v, n, i, j - 1) + AT(v, n, i, j + 1) - (real)4 * vc) * idx2; \
        real du = dt * (-(uc * ux + vc * uy) - px + (real)NS_NU * lu);                                      \
        real dv = dt * (-(uc * vx + vc * vy) - py + (real)NS_NU * lv);                                      \
        nu_[OUT(j) + ((i) - 1)] = uc + du;                                                            \
        nv_[OUT(j) + ((i) - 1)] = vc + dv;                                                            \
        res += (du < 0 ? -du : du) + (dv < 0 ? -dv : dv);                                                                  \
    } while (0)
#define NSP_CELL(i, j) do {                                                                           \
        real div = (AT(u, n, i + 1, j) - AT(u, n, i - 1, j)) * i2dx                                      \
              + (AT(v, n, i, j + 1) - AT(v, n, i, j - 1)) * i2dx;                                     \
        real pc = AT(p, n, i, j);                                                                        \
        real lp = (AT(p, n, i - 1, j) + AT(p, n, i + 1, j) + AT(p, n, i, j - 1) + AT(p, n, i, j + 1) - (real)4 * pc) * idx2; \
        out[OUT(j) + ((i) - 1)] = pc + dt * (-(real)(NS_C * NS_C) * div + eps * lp);                     \
    } while (0)

/* One copy of each kernel per precision: _d (FP64 storage) and _f (FP32
   storage, D-060). Fields are read from the block, results go to the scratch
   buffer (n x n per field, no ghosts). */
#define DEFINE_KERNELS(R, SFX)                                                                   \
static void heat_##SFX(const R *restrict T, R *restrict out, int n, R r, int part) {                 \
    typedef R real; CELL_LOOP(n, part, HEAT_CELL);                                                                    \
}                                                                                                     \
static void adv_##SFX(const R *restrict T, R *restrict out, int n, R r, R cx, R cy, int part) {     \
    typedef R real; CELL_LOOP(n, part, ADV_CELL);                                                     \
}                                                                                                     \
static double nsv_##SFX(const R *restrict u, const R *restrict v, const R *restrict p,               \
                        R *restrict nu_, R *restrict nv_, int n, R dt, R i2dx, R idx2, int part) {    \
    typedef R real; real res = 0;                                                                                        \
    CELL_LOOP_RES(n, part, NSV_CELL);                                                                 \
    return (double)res;                                                                               \
}                                                                                                     \
static void nsp_##SFX(const R *restrict u, const R *restrict v, const R *restrict p,                 \
                      R *restrict out, int n, R dt, R i2dx, R idx2, R eps, int part) {                \
    typedef R real; CELL_LOOP(n, part, NSP_CELL);                                                                     \
}                                                                                                     \
static void put_##SFX(R *restrict F, const R *restrict out, int n) {   /* scratch -> interior */     \
    for (int j = 1; j <= n; j++) memcpy(&AT(F, n, 1, j), out + OUT(j), (size_t)n * sizeof(R));        \
}                                                                                                     \
static void putg_##SFX(R *restrict F, const R *restrict out, int n) {  /* same, ghost layout (D-078) */ \
    for (int j = 1; j <= n; j++) memcpy(&AT(F, n, 1, j), &AT(out, n, 1, j), (size_t)n * sizeof(R));    \
}                                                                                                     \
static void ring_copy_##SFX(R *restrict to, const R *restrict from, int n) {  /* ghost ring only */     \
    memcpy(&AT(to, n, 0, 0), &AT(from, n, 0, 0), (size_t)FSTRIDE(n) * sizeof(R));                      \
    memcpy(&AT(to, n, 0, n + 1), &AT(from, n, 0, n + 1), (size_t)FSTRIDE(n) * sizeof(R));              \
    for (int j = 1; j <= n; j++) { AT(to, n, 0, j) = AT(from, n, 0, j); AT(to, n, n + 1, j) = AT(from, n, n + 1, j); } \
}
DEFINE_KERNELS(double, d)
DEFINE_KERNELS(float, f)

/* FP32 blocks (D-060): the block computes on b->f32; b->f keeps the FP64
   copy the halo exchange reads (faces) and writes (ghosts). Before a pass
   that reads ghosts they are copied into f32; after the write-back the
   block's outer ring of the written fields goes back into f. */
static void ghosts_to32(Block *b) {
    int n = b->n;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
    for (int k = 0; k < b->nf; k++) {
        const double *F = b->f + k * fs;
        float *G = b->f32 + k * fs;
        for (int i = 0; i <= n + 1; i++) { AT(G, n, i, 0) = (float)AT(F, n, i, 0); AT(G, n, i, n + 1) = (float)AT(F, n, i, n + 1); }
        for (int j = 1; j <= n; j++) { AT(G, n, 0, j) = (float)AT(F, n, 0, j); AT(G, n, n + 1, j) = (float)AT(F, n, n + 1, j); }
    }
}
static void ring_to64(Block *b, int k) {
    int n = b->n;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
    double *F = b->f + k * fs;
    const float *G = b->f32 + k * fs;
    for (int i = 1; i <= n; i++) { AT(F, n, i, 1) = AT(G, n, i, 1); AT(F, n, i, n) = AT(G, n, i, n); }
    for (int j = 2; j <= n - 1; j++) { AT(F, n, 1, j) = AT(G, n, 1, j); AT(F, n, n, j) = AT(G, n, n, j); }
}

/* Scalar workloads (one field): a whole field buffer in the block's layout,
   so it can be swapped in (D-078); FP32 blocks: as many floats. Navier-Stokes:
   two fields without ghosts, copied back. */
size_t solver_scratch(const Block *b) {
    size_t fs = (size_t)FSTRIDE(b->n) * FSTRIDE(b->n);
    if (b->nf == 1) return b->f32 ? (fs + 1) / 2 : fs;
    return (size_t)2 * b->n * b->n;
}

void solver_commit_swap(Block *b, double **alt, size_t *alt_len) {
    int n = b->n;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
    if (b->f32) {
        float *nw = (float *)*alt, *old = b->f32;
        ring_copy_f(nw, old, n);                 /* ghosts stay what they were */
        b->f32 = nw;
        *alt = (double *)old; *alt_len = fs * sizeof(float) / sizeof(double);
        ring_to64(b, 0);
    } else {
        double *nw = *alt, *old = b->f;
        ring_copy_d(nw, old, n);
        b->f = nw;
        *alt = old; *alt_len = fs;
    }
}

void heat_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part) {
    int n = b->n;
    double dx = cell_dx(d, n), r = HEAT_KAPPA * dt / (dx * dx);
    int noput = part & PART_NOPUT;
    part &= ~PART_NOPUT;
    if (b->f32) {
        if (part != PART_INTERIOR) ghosts_to32(b);
        heat_f(b->f32, (float *)out, n, (float)r, part);
        if (part == PART_INTERIOR) return;
        if (!noput) { putg_f(b->f32, (float *)out, n); ring_to64(b, 0); }
    } else {
        heat_d(b->f, out, n, r, part);
        if (part == PART_INTERIOR) return;
        if (!noput) putg_d(b->f, out, n);
    }
    if (st) st->cells += (double)n * n;
}

void solver_adv_coeffs(const Domain *d, int n, double dt, double *r, double *cx, double *cy) {
    double dx = cell_dx(d, n);
    *r = ADV_KAPPA * dt / (dx * dx);
    *cx = ADV_U * dt / dx;
    *cy = ADV_V * dt / dx;
}

void adv_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part) {
    int n = b->n;
    double r, cx, cy;
    solver_adv_coeffs(d, n, dt, &r, &cx, &cy);
    int noput = part & PART_NOPUT;
    part &= ~PART_NOPUT;
    if (b->f32) {
        if (part != PART_INTERIOR) ghosts_to32(b);
        adv_f(b->f32, (float *)out, n, (float)r, (float)cx, (float)cy, part);
        if (part == PART_INTERIOR) return;
        if (!noput) { putg_f(b->f32, (float *)out, n); ring_to64(b, 0); }
    } else {
        adv_d(b->f, out, n, r, cx, cy, part);
        if (part == PART_INTERIOR) return;
        if (!noput) putg_d(b->f, out, n);
    }
    if (st) st->cells += (double)n * n;
}

void adv_update(const Domain *d, Block *b, double dt, SolverStats *st) {
    double *out = malloc(solver_scratch(b) * sizeof(double));
    adv_update_part(d, b, dt, st, out, PART_ALL);
    free(out);
}

void scalar_update(const Domain *d, Block *b, double dt, SolverStats *st) {
    if (d->workload == WORKLOAD_ADVDIFF) adv_update(d, b, dt, st);
    else heat_update(d, b, dt, st);
}

void heat_update(const Domain *d, Block *b, double dt, SolverStats *st) {
    double *out = malloc(solver_scratch(b) * sizeof(double));
    heat_update_part(d, b, dt, st, out, PART_ALL);
    free(out);
}

void ns_velocity_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part) {
    int n = b->n;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n), nn = (size_t)n * n;
    double dx = cell_dx(d, n), i2dx = 0.5 / dx, idx2 = 1.0 / (dx * dx);
    double res;
    if (b->f32) {
        float *u = b->f32, *v = b->f32 + fs, *p = b->f32 + 2 * fs, *o = (float *)out;
        if (part != PART_INTERIOR) ghosts_to32(b);
        res = nsv_f(u, v, p, o, o + nn, n, (float)dt, (float)i2dx, (float)idx2, part);
        if (part != PART_INTERIOR) { put_f(u, o, n); put_f(v, o + nn, n); ring_to64(b, 0); ring_to64(b, 1); }
    } else {
        double *u = b->f, *v = b->f + fs, *p = b->f + 2 * fs;
        res = nsv_d(u, v, p, out, out + nn, n, dt, i2dx, idx2, part);
        if (part != PART_INTERIOR) { put_d(u, out, n); put_d(v, out + nn, n); }
    }
    if (st) st->residual_sum += res;
    if (part == PART_INTERIOR) return;
    if (st) st->cells += (double)n * n;
}

void ns_velocity_update(const Domain *d, Block *b, double dt, SolverStats *st) {
    double *out = malloc(solver_scratch(b) * sizeof(double));
    ns_velocity_update_part(d, b, dt, st, out, PART_ALL);
    free(out);
}

void ns_pressure_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part) {
    (void)st;
    int n = b->n;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
    double dx = cell_dx(d, n), i2dx = 0.5 / dx, idx2 = 1.0 / (dx * dx);
    double eps = NS_EPS_FACTOR * NS_C * dx;
    if (b->f32) {
        float *u = b->f32, *v = b->f32 + fs, *p = b->f32 + 2 * fs;
        if (part != PART_INTERIOR) ghosts_to32(b);
        nsp_f(u, v, p, (float *)out, n, (float)dt, (float)i2dx, (float)idx2, (float)eps, part);
        if (part != PART_INTERIOR) { put_f(p, (float *)out, n); ring_to64(b, 2); }
    } else {
        double *u = b->f, *v = b->f + fs, *p = b->f + 2 * fs;
        nsp_d(u, v, p, out, n, dt, i2dx, idx2, eps, part);
        if (part != PART_INTERIOR) put_d(p, out, n);
    }
}

void ns_pressure_update(const Domain *d, Block *b, double dt, SolverStats *st) {
    double *out = malloc(solver_scratch(b) * sizeof(double));
    ns_pressure_update_part(d, b, dt, st, out, PART_ALL);
    free(out);
}

static void cell_xy(const Domain *d, const Block *b, int i, int j, double *x, double *y) {
    double H = block_h(d);
    *x = (b->bx + (i - 0.5) / b->n) * H;
    *y = (b->by + (j - 0.5) / b->n) * H;
}

void solver_init_block(const Domain *d, Block *b) {
    int n = b->n;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
    memset(b->f, 0, (size_t)b->nf * fs * sizeof(double));
    if (d->workload == WORKLOAD_NAVIER) return;       /* cavity starts at rest */
    /* Heat: background 10 plus two Gaussian hot spots (amplitude 790, sigma 0.05). */
    const double cx[2] = {0.25, 0.70}, cy[2] = {0.75, 0.30}, s2 = 2.0 * 0.05 * 0.05;
    for (int j = 1; j <= n; j++)
        for (int i = 1; i <= n; i++) {
            double x, y; cell_xy(d, b, i, j, &x, &y);
            double t = 10.0;
            for (int k = 0; k < 2; k++)
                t += 790.0 * exp(-((x - cx[k]) * (x - cx[k]) + (y - cy[k]) * (y - cy[k])) / s2);
            FAT(b, 0, i, j) = t;
        }
}

void solver_inject_event(const Domain *d, Block *b) {
    double H = block_h(d);
    double xc = (b->bx + 0.5) * H, yc = (b->by + 0.5) * H;
    for (int j = 1; j <= b->n; j++)
        for (int i = 1; i <= b->n; i++) {
            double x, y; cell_xy(d, b, i, j, &x, &y);
            double rx = x - xc, ry = y - yc;
            if (d->workload != WORKLOAD_NAVIER) {  /* scalar: blob, +500 peak */
                double s = H / 12.0;
                FAT(b, 0, i, j) += 500.0 * exp(-(rx * rx + ry * ry) / (2.0 * s * s));
            } else {
                /* Divergence-free Gaussian vortex, peak speed 0.5 at r = sigma. */
                double s = H / 8.0;
                double g = exp(-(rx * rx + ry * ry) / (2.0 * s * s));
                double w = 0.5 / (s * exp(-0.5));
                FAT(b, 0, i, j) += -w * ry * g;
                FAT(b, 1, i, j) +=  w * rx * g;
            }
        }
}

double solver_refine_threshold(const Domain *d) {
    return (d->workload != WORKLOAD_NAVIER) ? 2.0 : 0.05;
}

/* Max undivided difference of field data F (any precision, stride n+2). */
#define INDICATOR(F)                                                                     \
    for (int k = 0; k < nk; k++)                                                         \
        for (int j = 1; j <= n; j++) {                                                   \
            const size_t q0 = k * fs + (size_t)j * FSTRIDE(n);                           \
            _Pragma("omp simd reduction(max:mx)")                                        \
            for (int i = 1; i < n; i++) {                                                \
                double g = fabs((double)F[q0 + i + 1] - (double)F[q0 + i]);             \
                mx = g > mx ? g : mx;                                                    \
            }                                                                            \
            if (j < n) {                                                                 \
                _Pragma("omp simd reduction(max:mx)")                                    \
                for (int i = 1; i <= n; i++) {                                           \
                    double g = fabs((double)F[q0 + i + FSTRIDE(n)] - (double)F[q0 + i]); \
                    mx = g > mx ? g : mx;                                                \
                }                                                                        \
            }                                                                            \
        }
#define FIELDMAX(F)                                                                      \
    for (int k = 0; k < b->nf; k++)                                                      \
        for (int j = 1; j <= n; j++) {                                                   \
            const size_t q0 = k * fs + (size_t)j * FSTRIDE(n);                           \
            _Pragma("omp simd reduction(max:ma)")                                        \
            for (int i = 1; i <= n; i++) {                                               \
                double a = fabs((double)F[q0 + i]);                                      \
                ma = a > ma ? a : ma;                                                    \
            }                                                                            \
        }

double solver_indicator_max(const Domain *d, const Block *b, double *maxabs) {
    int n = b->n, nk = (d->workload != WORKLOAD_NAVIER) ? 1 : 2;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
    double mx = 0.0, ma = 0.0;
    if (b->f32) { INDICATOR(b->f32) FIELDMAX(b->f32) }
    else        { INDICATOR(b->f) FIELDMAX(b->f) }
    *maxabs = ma;
    return mx;
}

double solver_indicator(const Domain *d, const Block *b) {
    int n = b->n, nk = (d->workload != WORKLOAD_NAVIER) ? 1 : 2;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
    double mx = 0.0;
    if (b->f32) { INDICATOR(b->f32) }          /* FP32 block (D-060): its current data */
    else        { INDICATOR(b->f) }
    return mx;
}

/* ------------------------------------------------------------ diagnostics */
double heat_total(const Domain *d, const Block *b) {
    double dx = cell_dx(d, b->n), s = 0.0;
    for (int j = 1; j <= b->n; j++)
        for (int i = 1; i <= b->n; i++) s += FAT(b, 0, i, j);
    return s * dx * dx;
}

void ns_divergence(const Domain *d, const Block *b, double *sum_abs, double *cells) {
    int n = b->n;
    double i2dx = 0.5 / cell_dx(d, n), s = 0.0;
    for (int j = 1; j <= n; j++)
        for (int i = 1; i <= n; i++)
            s += fabs((FAT(b, 0, i + 1, j) - FAT(b, 0, i - 1, j)) * i2dx
                    + (FAT(b, 1, i, j + 1) - FAT(b, 1, i, j - 1)) * i2dx);
    *sum_abs += s;
    *cells += (double)n * n;
}

/* ---------------------------------------------------------- shadow error */
int block_make_shadow(Block *b, int mode) {
    if (b->f32) {             /* FP32 block (D-060): FP64 reference from the same state */
        int n = b->n;
        size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n), cnt = (size_t)b->nf * fs;
        free(b->shadow);
        b->shadow = malloc(cnt * sizeof(double));
        if (!b->shadow) return -1;
        b->shadow_n = n;
        memcpy(b->shadow, b->f, cnt * sizeof(double));                /* current ghosts */
        for (int k = 0; k < b->nf; k++)
            for (int j = 1; j <= n; j++)
                for (int i = 1; i <= n; i++) b->shadow[k * fs + (size_t)j * FSTRIDE(n) + i] = b->f32[k * fs + (size_t)j * FSTRIDE(n) + i];
        return 0;
    }
    int nc = b->n, nf = 2 * nc;
    size_t fsc = (size_t)FSTRIDE(nc) * FSTRIDE(nc), fsf = (size_t)FSTRIDE(nf) * FSTRIDE(nf);
    if (mode == SHADOW_FINE0 && !(b->fine0 && b->fine0_n == nf)) mode = SHADOW_LINEAR;
    free(b->shadow);
    b->shadow = malloc((size_t)b->nf * fsf * sizeof(double));
    if (!b->shadow) return -1;
    b->shadow_n = nf;
    for (int k = 0; k < b->nf; k++) {
        double *S = b->shadow + k * fsf;
        const double *C = b->f + k * fsc;
        /* Ghosts (and, for INJECT, everything): fine index -> coarse (i + 1) / 2. */
        for (int j = 0; j <= nf + 1; j++)
            for (int i = 0; i <= nf + 1; i++)
                S[(size_t)j * FSTRIDE(nf) + i] = C[(size_t)((j + 1) / 2) * FSTRIDE(nc) + (i + 1) / 2];
        if (mode == SHADOW_LINEAR) {
            double *tmp = malloc(fsf * sizeof(double));
            if (!tmp) return -1;
            prolong_field(C, nc, tmp, 2, 1);
            for (int j = 1; j <= nf; j++)
                memcpy(S + (size_t)j * FSTRIDE(nf) + 1, tmp + (size_t)j * FSTRIDE(nf) + 1, (size_t)nf * sizeof(double));
            free(tmp);
        } else if (mode == SHADOW_FINE0) {
            const double *F = b->fine0 + k * fsf;
            for (int j = 1; j <= nf; j++)
                memcpy(S + (size_t)j * FSTRIDE(nf) + 1, F + (size_t)j * FSTRIDE(nf) + 1, (size_t)nf * sizeof(double));
        }
    }
    return 0;
}

double g_shadow_last_num = 0.0, g_shadow_last_den = 0.0;
double g_shadow_dmax = 0.0;      /* D-080: largest one-step FP32 error (max-norm, absolute) */
static double g_err_scale = 1.0;
void solver_set_error_scale(double scale) { g_err_scale = scale > 0.0 ? scale : 1.0; }

double block_shadow_error(Block *b, int nfc) {
    if (!b->shadow) return -1.0;
    int nc = b->n, nf = b->shadow_n, same = (nf == nc);    /* same: FP32 block (D-060) */
    size_t fsc = (size_t)FSTRIDE(nc) * FSTRIDE(nc), fsf = (size_t)FSTRIDE(nf) * FSTRIDE(nf);
    double num = 0.0, den = 0.0;
    for (int k = 0; k < nfc; k++)
        for (int J = 2; J <= nc - 1; J++)
            for (int I = 2; I <= nc - 1; I++) {
                const double *F = b->shadow + k * fsf;
                double r = same ? F[(size_t)J * FSTRIDE(nf) + I]
                         : 0.25 * (F[(size_t)(2 * J - 1) * FSTRIDE(nf) + 2 * I - 1] + F[(size_t)(2 * J - 1) * FSTRIDE(nf) + 2 * I]
                                 + F[(size_t)(2 * J) * FSTRIDE(nf) + 2 * I - 1] + F[(size_t)(2 * J) * FSTRIDE(nf) + 2 * I]);
                size_t q = k * fsc + (size_t)J * FSTRIDE(nc) + I;
                double c = b->f32 ? (double)b->f32[q] : b->f[q];
                if (same && fabs(r - c) > g_shadow_dmax) g_shadow_dmax = fabs(r - c);
                num += (r - c) * (r - c);
                den += r * r;
            }
    double floor_den = (double)nfc * (nc - 2) * (nc - 2) * (ERR_FLOOR_FRAC * g_err_scale) * (ERR_FLOOR_FRAC * g_err_scale);
    if (den < floor_den) den = floor_den;
    g_shadow_last_num = num; g_shadow_last_den = den;
    free(b->shadow); b->shadow = NULL;
    return den > 0.0 ? sqrt(num / den) : 0.0;
}
