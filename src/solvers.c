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
    double dt_ac = dx / (1.0 + NS_C);                      /* acoustic CFL    */
    double dt_visc = dx * dx / (4.0 * NS_NU);              /* diffusion       */
    return 0.4 * (dt_ac < dt_visc ? dt_ac : dt_visc);
}

/* ------------------------------------------------------------------ heat */
/* Cell loops for the split update (D-050). PART_INTERIOR: cells 2..n-1 (no
   ghost reads), PART_RING: the outer ring, PART_ALL: every cell. Each cell
   writes only its own entry of the scratch buffer from old values, so
   interior + ring gives exactly the same result as one full sweep. */
#define CELL_LOOP(n, part, CELL)                                                   \
    do {                                                                           \
        if ((part) == PART_RING) {                                                 \
            for (int i_ = 1; i_ <= (n); i_++) { CELL(i_, 1); CELL(i_, (n)); }      \
            for (int j_ = 2; j_ <= (n) - 1; j_++) { CELL(1, j_); CELL((n), j_); }  \
        } else {                                                                   \
            int lo_ = ((part) == PART_INTERIOR) ? 2 : 1;                           \
            int hi_ = ((part) == PART_INTERIOR) ? (n) - 1 : (n);                   \
            for (int j_ = lo_; j_ <= hi_; j_++)                                    \
                for (int i_ = lo_; i_ <= hi_; i_++) CELL(i_, j_);                  \
        }                                                                          \
    } while (0)

size_t solver_scratch(const Block *b) { return (size_t)2 * b->n * b->n; }

void heat_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part) {
    int n = b->n;
    double dx = cell_dx(d, n), r = HEAT_KAPPA * dt / (dx * dx);
    double *T = b->f;
#define HEAT_CELL(i, j) do {                                                                          \
        double c = AT(T, n, i, j);                                                                    \
        double lap = AT(T, n, i - 1, j) + AT(T, n, i + 1, j) + AT(T, n, i, j - 1) + AT(T, n, i, j + 1) - 4.0 * c; \
        out[(size_t)((j) - 1) * n + ((i) - 1)] = c + r * lap;                                         \
    } while (0)
    CELL_LOOP(n, part, HEAT_CELL);
#undef HEAT_CELL
    if (part == PART_INTERIOR) return;
    for (int j = 1; j <= n; j++)
        memcpy(&AT(T, n, 1, j), out + (size_t)(j - 1) * n, (size_t)n * sizeof(double));
    if (st) st->cells += (double)n * n;
}

void heat_update(const Domain *d, Block *b, double dt, SolverStats *st) {
    double *out = malloc(solver_scratch(b) * sizeof(double));
    heat_update_part(d, b, dt, st, out, PART_ALL);
    free(out);
}

void ns_velocity_update_part(const Domain *d, Block *b, double dt, SolverStats *st, double *out, int part) {
    int n = b->n;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
    double *u = b->f, *v = b->f + fs, *p = b->f + 2 * fs;
    double dx = cell_dx(d, n), i2dx = 0.5 / dx, idx2 = 1.0 / (dx * dx);
    double *nu_ = out, *nv_ = out + (size_t)n * n;
    double res = 0.0;
#define NSV_CELL(i, j) do {                                                                           \
        double uc = AT(u, n, i, j), vc = AT(v, n, i, j);                                              \
        double ux = (AT(u, n, i + 1, j) - AT(u, n, i - 1, j)) * i2dx;                                 \
        double uy = (AT(u, n, i, j + 1) - AT(u, n, i, j - 1)) * i2dx;                                 \
        double vx = (AT(v, n, i + 1, j) - AT(v, n, i - 1, j)) * i2dx;                                 \
        double vy = (AT(v, n, i, j + 1) - AT(v, n, i, j - 1)) * i2dx;                                 \
        double px = (AT(p, n, i + 1, j) - AT(p, n, i - 1, j)) * i2dx;                                 \
        double py = (AT(p, n, i, j + 1) - AT(p, n, i, j - 1)) * i2dx;                                 \
        double lu = (AT(u, n, i - 1, j) + AT(u, n, i + 1, j) + AT(u, n, i, j - 1) + AT(u, n, i, j + 1) - 4.0 * uc) * idx2; \
        double lv = (AT(v, n, i - 1, j) + AT(v, n, i + 1, j) + AT(v, n, i, j - 1) + AT(v, n, i, j + 1) - 4.0 * vc) * idx2; \
        double du = dt * (-(uc * ux + vc * uy) - px + NS_NU * lu);                                    \
        double dv = dt * (-(uc * vx + vc * vy) - py + NS_NU * lv);                                    \
        nu_[(size_t)((j) - 1) * n + ((i) - 1)] = uc + du;                                             \
        nv_[(size_t)((j) - 1) * n + ((i) - 1)] = vc + dv;                                             \
        res += fabs(du) + fabs(dv);                                                                   \
    } while (0)
    CELL_LOOP(n, part, NSV_CELL);
#undef NSV_CELL
    if (st) st->residual_sum += res;
    if (part == PART_INTERIOR) return;
    for (int j = 1; j <= n; j++) {
        memcpy(&AT(u, n, 1, j), nu_ + (size_t)(j - 1) * n, (size_t)n * sizeof(double));
        memcpy(&AT(v, n, 1, j), nv_ + (size_t)(j - 1) * n, (size_t)n * sizeof(double));
    }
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
    double *u = b->f, *v = b->f + fs, *p = b->f + 2 * fs;
    double dx = cell_dx(d, n), i2dx = 0.5 / dx, idx2 = 1.0 / (dx * dx);
    double eps = NS_EPS_FACTOR * NS_C * dx;
    double *np_ = out;
#define NSP_CELL(i, j) do {                                                                           \
        double div = (AT(u, n, i + 1, j) - AT(u, n, i - 1, j)) * i2dx                                 \
                   + (AT(v, n, i, j + 1) - AT(v, n, i, j - 1)) * i2dx;                                \
        double pc = AT(p, n, i, j);                                                                   \
        double lp = (AT(p, n, i - 1, j) + AT(p, n, i + 1, j) + AT(p, n, i, j - 1) + AT(p, n, i, j + 1) - 4.0 * pc) * idx2; \
        np_[(size_t)((j) - 1) * n + ((i) - 1)] = pc + dt * (-NS_C * NS_C * div + eps * lp);           \
    } while (0)
    CELL_LOOP(n, part, NSP_CELL);
#undef NSP_CELL
    if (part == PART_INTERIOR) return;
    for (int j = 1; j <= n; j++)
        memcpy(&AT(p, n, 1, j), np_ + (size_t)(j - 1) * n, (size_t)n * sizeof(double));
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
            if (d->workload == WORKLOAD_HEAT) {
                double s = H / 12.0;               /* heat blob, +500 peak */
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
    return (d->workload == WORKLOAD_HEAT) ? 2.0 : 0.05;
}

double solver_indicator(const Domain *d, const Block *b) {
    int n = b->n, nk = (d->workload == WORKLOAD_HEAT) ? 1 : 2;
    double mx = 0.0;
    for (int k = 0; k < nk; k++)
        for (int j = 1; j <= n; j++)
            for (int i = 1; i <= n; i++) {
                double c = FAT(b, k, i, j);
                if (i < n) { double g = fabs(FAT(b, k, i + 1, j) - c); if (g > mx) mx = g; }
                if (j < n) { double g = fabs(FAT(b, k, i, j + 1) - c); if (g > mx) mx = g; }
            }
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
static double g_err_scale = 1.0;
void solver_set_error_scale(double scale) { g_err_scale = scale > 0.0 ? scale : 1.0; }

double block_shadow_error(Block *b, int nfc) {
    if (!b->shadow) return -1.0;
    int nc = b->n, nf = b->shadow_n;
    size_t fsc = (size_t)FSTRIDE(nc) * FSTRIDE(nc), fsf = (size_t)FSTRIDE(nf) * FSTRIDE(nf);
    double num = 0.0, den = 0.0;
    for (int k = 0; k < nfc; k++)
        for (int J = 2; J <= nc - 1; J++)
            for (int I = 2; I <= nc - 1; I++) {
                const double *F = b->shadow + k * fsf;
                double r = 0.25 * (F[(size_t)(2 * J - 1) * FSTRIDE(nf) + 2 * I - 1] + F[(size_t)(2 * J - 1) * FSTRIDE(nf) + 2 * I]
                                 + F[(size_t)(2 * J) * FSTRIDE(nf) + 2 * I - 1] + F[(size_t)(2 * J) * FSTRIDE(nf) + 2 * I]);
                double c = b->f[k * fsc + (size_t)J * FSTRIDE(nc) + I];
                num += (r - c) * (r - c);
                den += r * r;
            }
    double floor_den = (double)nfc * (nc - 2) * (nc - 2) * (ERR_FLOOR_FRAC * g_err_scale) * (ERR_FLOOR_FRAC * g_err_scale);
    if (den < floor_den) den = floor_den;
    g_shadow_last_num = num; g_shadow_last_den = den;
    free(b->shadow); b->shadow = NULL;
    return den > 0.0 ? sqrt(num / den) : 0.0;
}
