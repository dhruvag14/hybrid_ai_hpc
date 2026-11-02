/*
 * bench_precision.c — phase 0 of the "fidelity as a resource" plan (D-059).
 *
 * Two questions, measured with the simulator's own stencils (solvers.c):
 *   1. Precision as a knob: how much faster is one block step in FP32 than in
 *      FP64, and how large is the FP32 error, compared with the knob SL-HLB
 *      already has (computing the block one level coarser)? Error is measured
 *      like the shadow step (block_shadow_error): ||R(fine) - approx|| /
 *      ||R(fine)||, against the FP64 full-resolution block.
 *   2. Core types: which core this process runs on (P = cpu_core, E =
 *      cpu_atom on Intel hybrid CPUs) and how fast it is.
 *
 * Not an MPI program: launch one copy per core with mpirun --bind-to core so
 * every core of a node is busy at once (realistic memory-bandwidth sharing);
 * each copy prints one CSV line per (workload, n). Header with --header.
 *
 *   ./scripts/bench_precision [--steps K] [--blocks B] [--sizes 128,256,512]
 */
#define _GNU_SOURCE
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define HEAT_KAPPA    1.0
#define NS_NU         0.01
#define NS_C          3.0
#define NS_EPS_FACTOR 0.5
#define FS(n) ((n) + 2)
#define AT(f, n, i, j) (f)[(size_t)(j) * FS(n) + (i)]

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* ---------------------------------------------------------------- kernels
   One copy per precision, same arithmetic as solvers.c. Ghosts: periodic
   wrap inside the block (the simulator fills them from neighbours; the cost
   is the same per cell). */
#define DEFINE_KERNELS(R, SFX)                                                                       \
static void ghosts_##SFX(R *f, int n) {                                                              \
    for (int i = 1; i <= n; i++) { AT(f, n, i, 0) = AT(f, n, i, n); AT(f, n, i, n + 1) = AT(f, n, i, 1); } \
    for (int j = 0; j <= n + 1; j++) { AT(f, n, 0, j) = AT(f, n, n, j); AT(f, n, n + 1, j) = AT(f, n, 1, j); } \
}                                                                                                    \
static void heat_##SFX(R *restrict T, R *restrict out, int n, R r) {                                                   \
    ghosts_##SFX(T, n);                                                                              \
    for (int j = 1; j <= n; j++)                                                                     \
        for (int i = 1; i <= n; i++) {                                                               \
            R c = AT(T, n, i, j);                                                                    \
            R lap = AT(T, n, i - 1, j) + AT(T, n, i + 1, j) + AT(T, n, i, j - 1) + AT(T, n, i, j + 1) - (R)4 * c; \
            out[(size_t)(j - 1) * n + (i - 1)] = c + r * lap;                                        \
        }                                                                                            \
    for (int j = 1; j <= n; j++) memcpy(&AT(T, n, 1, j), out + (size_t)(j - 1) * n, (size_t)n * sizeof(R)); \
}                                                                                                    \
static void ns_##SFX(R *restrict u, R *restrict v, R *restrict p, R *restrict out, int n, R dt, R dx) {                                  \
    R i2dx = (R)0.5 / dx, idx2 = (R)1 / (dx * dx), eps = (R)(NS_EPS_FACTOR * NS_C) * dx;             \
    R *nu_ = out, *nv_ = out + (size_t)n * n;                                                        \
    ghosts_##SFX(u, n); ghosts_##SFX(v, n); ghosts_##SFX(p, n);                                      \
    for (int j = 1; j <= n; j++)                                                                     \
        for (int i = 1; i <= n; i++) {                                                               \
            R uc = AT(u, n, i, j), vc = AT(v, n, i, j);                                              \
            R ux = (AT(u, n, i + 1, j) - AT(u, n, i - 1, j)) * i2dx;                                 \
            R uy = (AT(u, n, i, j + 1) - AT(u, n, i, j - 1)) * i2dx;                                 \
            R vx = (AT(v, n, i + 1, j) - AT(v, n, i - 1, j)) * i2dx;                                 \
            R vy = (AT(v, n, i, j + 1) - AT(v, n, i, j - 1)) * i2dx;                                 \
            R px = (AT(p, n, i + 1, j) - AT(p, n, i - 1, j)) * i2dx;                                 \
            R py = (AT(p, n, i, j + 1) - AT(p, n, i, j - 1)) * i2dx;                                 \
            R lu = (AT(u, n, i - 1, j) + AT(u, n, i + 1, j) + AT(u, n, i, j - 1) + AT(u, n, i, j + 1) - (R)4 * uc) * idx2; \
            R lv = (AT(v, n, i - 1, j) + AT(v, n, i + 1, j) + AT(v, n, i, j - 1) + AT(v, n, i, j + 1) - (R)4 * vc) * idx2; \
            nu_[(size_t)(j - 1) * n + (i - 1)] = uc + dt * (-(uc * ux + vc * uy) - px + (R)NS_NU * lu); \
            nv_[(size_t)(j - 1) * n + (i - 1)] = vc + dt * (-(uc * vx + vc * vy) - py + (R)NS_NU * lv); \
        }                                                                                            \
    for (int j = 1; j <= n; j++) {                                                                   \
        memcpy(&AT(u, n, 1, j), nu_ + (size_t)(j - 1) * n, (size_t)n * sizeof(R));                   \
        memcpy(&AT(v, n, 1, j), nv_ + (size_t)(j - 1) * n, (size_t)n * sizeof(R));                   \
    }                                                                                                \
    ghosts_##SFX(u, n); ghosts_##SFX(v, n);                                                          \
    for (int j = 1; j <= n; j++)                                                                     \
        for (int i = 1; i <= n; i++) {                                                               \
            R div = (AT(u, n, i + 1, j) - AT(u, n, i - 1, j)) * i2dx + (AT(v, n, i, j + 1) - AT(v, n, i, j - 1)) * i2dx; \
            R pc = AT(p, n, i, j);                                                                   \
            R lp = (AT(p, n, i - 1, j) + AT(p, n, i + 1, j) + AT(p, n, i, j - 1) + AT(p, n, i, j + 1) - (R)4 * pc) * idx2; \
            out[(size_t)(j - 1) * n + (i - 1)] = pc + dt * (-(R)(NS_C * NS_C) * div + eps * lp);     \
        }                                                                                            \
    for (int j = 1; j <= n; j++) memcpy(&AT(p, n, 1, j), out + (size_t)(j - 1) * n, (size_t)n * sizeof(R)); \
}
DEFINE_KERNELS(double, d)
DEFINE_KERNELS(float, f)

/* --------------------------------------------------------------- fields */
enum { HEAT = 0, NAVIER = 1 };
static int nfields(int wl) { return wl == HEAT ? 1 : 3; }

/* Smooth periodic initial state with structure at several scales (a block
   that needs refinement), the same for every resolution. */
static double init_val(int wl, int k, double x, double y) {
    const double tp = 2.0 * M_PI;
    if (wl == HEAT) return 1.0 + exp(-80.0 * ((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5))) + 0.1 * sin(tp * 3 * x) * cos(tp * 2 * y);
    if (k == 0) return  sin(tp * x) * cos(tp * y) + 0.2 * sin(tp * 4 * y);   /* u */
    if (k == 1) return -cos(tp * x) * sin(tp * y) + 0.2 * cos(tp * 3 * x);   /* v */
    return 0.25 * (cos(2 * tp * x) + cos(2 * tp * y));                       /* p */
}

static double *alloc_d(int wl, int n) { return calloc((size_t)nfields(wl) * FS(n) * FS(n), sizeof(double)); }
static void fill(int wl, double *f, int n) {
    size_t fs = (size_t)FS(n) * FS(n);
    for (int k = 0; k < nfields(wl); k++)
        for (int j = 1; j <= n; j++)
            for (int i = 1; i <= n; i++)
                f[k * fs + (size_t)j * FS(n) + i] = init_val(wl, k, (i - 0.5) / n, (j - 0.5) / n);
}

static double step_dt(int wl, double dx) {
    if (wl == HEAT) return 0.2 * dx * dx / HEAT_KAPPA;
    double a = dx / (1.0 + NS_C), b = dx * dx / (4.0 * NS_NU);
    return 0.4 * (a < b ? a : b);
}

static void run_d(int wl, double *f, double *out, int n, double dt, int steps) {
    size_t fs = (size_t)FS(n) * FS(n);
    double dx = 1.0 / n;
    for (int s = 0; s < steps; s++) {
        if (wl == HEAT) heat_d(f, out, n, HEAT_KAPPA * dt / (dx * dx));
        else ns_d(f, f + fs, f + 2 * fs, out, n, dt, dx);
    }
}
static void run_f(int wl, float *f, float *out, int n, double dt, int steps) {
    size_t fs = (size_t)FS(n) * FS(n);
    double dx = 1.0 / n;
    for (int s = 0; s < steps; s++) {
        if (wl == HEAT) heat_f(f, out, n, (float)(HEAT_KAPPA * dt / (dx * dx)));
        else ns_f(f, f + fs, f + 2 * fs, out, n, (float)dt, (float)dx);
    }
}

/* ||R(fine) - a|| / ||R(fine)|| over the interior of field k, a at n/ratio
   (ratio 1: same resolution), 1-cell rim of a excluded, as the shadow step. */
static double rel_err(const double *fine, int n, const double *a, int na, int nf) {
    int r = n / na;
    size_t fsf = (size_t)FS(n) * FS(n), fsa = (size_t)FS(na) * FS(na);
    double num = 0.0, den = 0.0;
    for (int k = 0; k < nf; k++)
        for (int j = 2; j <= na - 1; j++)
            for (int i = 2; i <= na - 1; i++) {
                double s = 0.0;
                for (int b = 0; b < r; b++)
                    for (int c = 0; c < r; c++) s += fine[k * fsf + (size_t)((j - 1) * r + 1 + b) * FS(n) + (i - 1) * r + 1 + c];
                s /= r * r;
                double e = s - a[k * fsa + (size_t)j * FS(na) + i];
                num += e * e; den += s * s;
            }
    return den > 0 ? sqrt(num / den) : 0.0;
}

/* ----------------------------------------------------------- core type */
static int in_list(const char *path, int cpu) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char buf[512];
    int found = 0;
    if (fgets(buf, sizeof buf, fp))
        for (char *tok = strtok(buf, ",\n"); tok; tok = strtok(NULL, ",\n")) {
            int a, b;
            int k = sscanf(tok, "%d-%d", &a, &b);
            if (k == 1) b = a;
            if (k >= 1 && cpu >= a && cpu <= b) found = 1;
        }
    fclose(fp);
    return found;
}
static const char *core_type(int cpu) {
    int p = in_list("/sys/devices/cpu_core/cpus", cpu), e = in_list("/sys/devices/cpu_atom/cpus", cpu);
    if (p == 1) return "P";
    if (e == 1) return "E";
    return "uniform";                                  /* not a hybrid CPU (e.g. WSL) */
}

int main(int argc, char **argv) {
    int steps = 20, blocks = 3, header = 0;
    char sizes[128] = "128,256,512";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--blocks") && i + 1 < argc) blocks = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sizes") && i + 1 < argc) snprintf(sizes, sizeof sizes, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--header")) header = 1;
    }
    if (header) {
        puts("host,rank,cpu,core_type,workload,n,t64_cell_ns,t32_cell_ns,tcoarse_cell_ns,speedup32,saved32,savedcoarse,"
             "err32_1,errcoarse_1,err32_10,errcoarse_10,ratio32_10,ratiocoarse_10");
        return 0;
    }
    char host[64] = "?";
    gethostname(host, sizeof host);
    const char *rk = getenv("OMPI_COMM_WORLD_RANK");
    int rank = rk ? atoi(rk) : 0, cpu = sched_getcpu();
    const char *ct = core_type(cpu);                   /* before the size loop: core_type() uses strtok */

    char list[128];
    snprintf(list, sizeof list, "%s", sizes);
    for (char *tok = strtok(list, ","); tok; tok = strtok(NULL, ",")) {
        int n = atoi(tok);
        if (n < 8 || n % 2) continue;
        for (int wl = HEAT; wl <= NAVIER; wl++) {
            int nf = nfields(wl), nc = n / 2;
            size_t len = (size_t)nf * FS(n) * FS(n), lenc = (size_t)nf * FS(nc) * FS(nc);
            double dt = step_dt(wl, 1.0 / n);
            /* timing: `blocks` blocks per process, like the ranks of the
               simulator (3 blocks per rank by default) */
            double **bd = malloc(blocks * sizeof *bd), **bc = malloc(blocks * sizeof *bc);
            float **bf = malloc(blocks * sizeof *bf);
            double *outd = malloc(2 * (size_t)n * n * sizeof(double));
            float *outf = malloc(2 * (size_t)n * n * sizeof(float));
            for (int b = 0; b < blocks; b++) {
                bd[b] = alloc_d(wl, n); fill(wl, bd[b], n);
                bc[b] = alloc_d(wl, nc); fill(wl, bc[b], nc);
                bf[b] = malloc(len * sizeof(float));
                for (size_t q = 0; q < len; q++) bf[b][q] = (float)bd[b][q];
            }
            double best64 = 1e30, best32 = 1e30, bestc = 1e30;
            for (int rep = 0; rep < 3; rep++) {               /* best of 3 against noise */
                double t0 = now();
                for (int b = 0; b < blocks; b++) run_d(wl, bd[b], outd, n, dt, steps);
                double t1 = now();
                for (int b = 0; b < blocks; b++) run_f(wl, bf[b], outf, n, dt, steps);
                double t2 = now();
                for (int b = 0; b < blocks; b++) run_d(wl, bc[b], outd, nc, dt, steps);   /* coarse block, same dt as SL-HLB */
                double t3 = now();
                if (t1 - t0 < best64) best64 = t1 - t0;
                if (t2 - t1 < best32) best32 = t2 - t1;
                if (t3 - t2 < bestc) bestc = t3 - t2;
            }
            double cells = (double)blocks * steps * n * n;    /* full-resolution cell updates */

            /* error after 1 and 10 steps from the same state */
            double e32[2], ec[2];
            int horizon[2] = {1, 10};
            for (int h = 0; h < 2; h++) {
                double *ref = alloc_d(wl, n), *crs = alloc_d(wl, nc), *f64 = alloc_d(wl, n);
                float *f32 = malloc(len * sizeof(float));
                fill(wl, ref, n); fill(wl, crs, nc);
                for (size_t q = 0; q < len; q++) f32[q] = (float)ref[q];
                run_d(wl, ref, outd, n, dt, horizon[h]);
                run_f(wl, f32, outf, n, dt, horizon[h]);
                run_d(wl, crs, outd, nc, dt, horizon[h]);
                for (size_t q = 0; q < len; q++) f64[q] = f32[q];
                e32[h] = rel_err(ref, n, f64, n, nf);
                ec[h] = rel_err(ref, n, crs, nc, nf);
                free(ref); free(crs); free(f64); free(f32);
            }
            (void)lenc;
            double s32 = 1.0 - best32 / best64, sc = 1.0 - bestc / best64;   /* fraction of step time saved */
            printf("%s,%d,%d,%s,%s,%d,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3e,%.3e,%.3e,%.3e,%.4g,%.4g\n",
                   host, rank, cpu, ct, wl == HEAT ? "heat" : "navier", n,
                   1e9 * best64 / cells, 1e9 * best32 / cells, 1e9 * bestc / cells, best64 / best32, s32, sc,
                   e32[0], ec[0], e32[1], ec[1],
                   e32[1] > 0 ? s32 / e32[1] : 0.0, ec[1] > 0 ? sc / ec[1] : 0.0);
            fflush(stdout);
            for (int b = 0; b < blocks; b++) { free(bd[b]); free(bc[b]); free(bf[b]); }
            free(bd); free(bc); free(bf); free(outd); free(outf);
        }
    }
    return 0;
}
