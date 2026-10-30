/*
 * calib.c - online-learned calibration of the cost model (D-056). See calib.h.
 */
#include "calib.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Strong ridge: corrections stay near 0 (ratio 1) until evidence outweighs it. */
#define RIDGE 10.0
#define RATIO_MIN -1.0
#define RATIO_MAX 3.0
#define MAX_PENDING 8

static double A_inv[CALIB_TARGETS][CALIB_DIM][CALIB_DIM];
static double bvec[CALIB_TARGETS][CALIB_DIM];
static long n_t[CALIB_TARGETS];
static double g_explore = 0.2;
static long samples = 0, total = 0, episode = 0;
static double ratio_sum[CALIB_TARGETS];
static long ratio_n[CALIB_TARGETS];

typedef struct {
    int step, target;
    double x[CALIB_DIM], pred_gain, pred_cost, load_before;
    int cost_done;
} Pending;
static Pending pend[MAX_PENDING];
static int n_pend = 0;
static int last_action_step = -1000;

static void reset_model(void) {
    memset(A_inv, 0, sizeof(A_inv));
    memset(bvec, 0, sizeof(bvec));
    memset(n_t, 0, sizeof(n_t));
    for (int t = 0; t < CALIB_TARGETS; t++)
        for (int i = 0; i < CALIB_DIM; i++) A_inv[t][i][i] = 1.0 / RIDGE;
}

static void context(const double *state, double *x) {
    x[0] = 1.0;
    for (int i = 1; i < CALIB_DIM; i++) x[i] = state[i - 1];
}

static void predict(int t, const double *x, double *mean, double *var) {
    double m = 0.0, q = 0.0;
    for (int i = 0; i < CALIB_DIM; i++) {
        double th = 0.0, ax = 0.0;
        for (int j = 0; j < CALIB_DIM; j++) { th += A_inv[t][i][j] * bvec[t][j]; ax += A_inv[t][i][j] * x[j]; }
        m += th * x[i];
        q += x[i] * ax;
    }
    *mean = m;
    *var = q > 0.0 ? q : 0.0;
}

static void update(int t, const double *x, double y) {
    double Ax[CALIB_DIM], denom = 1.0;
    for (int i = 0; i < CALIB_DIM; i++) {
        Ax[i] = 0.0;
        for (int j = 0; j < CALIB_DIM; j++) Ax[i] += A_inv[t][i][j] * x[j];
        denom += x[i] * Ax[i];
    }
    for (int i = 0; i < CALIB_DIM; i++)              /* Sherman-Morrison */
        for (int j = 0; j < CALIB_DIM; j++) A_inv[t][i][j] -= Ax[i] * Ax[j] / denom;
    for (int i = 0; i < CALIB_DIM; i++) bvec[t][i] += y * x[i];
    n_t[t]++;
}

static void learn(int t, const double *x, double ratio) {
    if (ratio < RATIO_MIN) ratio = RATIO_MIN;
    if (ratio > RATIO_MAX) ratio = RATIO_MAX;
    update(t, x, ratio - 1.0);                       /* residual against the uncorrected model */
    ratio_sum[t] += ratio; ratio_n[t]++;
    samples++; total++;
    FILE *f = fopen("results/calib_log.csv", "a");
    if (f) { fprintf(f, "%ld,%ld,%d,%.5f\n", episode, total, t, ratio); fclose(f); }
}

void calib_init(const char *state_path, double explore) {
    g_explore = explore;
    reset_model();
    episode = (long)time(NULL);
    FILE *f = state_path ? fopen(state_path, "r") : NULL;
    if (!f) return;
    int dim = 0, nt = 0;
    int ok = fscanf(f, "%d %d %ld", &dim, &nt, &total) == 3 && dim == CALIB_DIM && nt == CALIB_TARGETS;
    for (int t = 0; ok && t < CALIB_TARGETS; t++) {
        ok = fscanf(f, "%ld", &n_t[t]) == 1;
        for (int i = 0; ok && i < CALIB_DIM; i++)
            for (int j = 0; ok && j < CALIB_DIM; j++) ok = fscanf(f, "%lf", &A_inv[t][i][j]) == 1;
        for (int i = 0; ok && i < CALIB_DIM; i++) ok = fscanf(f, "%lf", &bvec[t][i]) == 1;
    }
    fclose(f);
    if (!ok) { reset_model(); total = 0; }
}

double calib_factor(int target, const double *state, int optimistic) {
    double x[CALIB_DIM], m, v;
    context(state, x);
    predict(target, x, &m, &v);
    double f = 1.0 + m + (optimistic ? g_explore * sqrt(v) : 0.0);
    if (f < RATIO_MIN) f = RATIO_MIN;
    if (f > RATIO_MAX) f = RATIO_MAX;
    return f;
}

void calib_record(int step, int gain_target, const double *state, double pred_gain, double pred_cost,
                  double load_before) {
    if (gain_target < 0) return;                     /* no action: nothing to calibrate */
    last_action_step = step;
    if (n_pend == MAX_PENDING) { memmove(pend, pend + 1, (MAX_PENDING - 1) * sizeof(Pending)); n_pend--; }
    Pending *p = &pend[n_pend++];
    p->step = step; p->target = gain_target;
    context(state, p->x);
    p->pred_gain = pred_gain; p->pred_cost = pred_cost; p->load_before = load_before;
    p->cost_done = (pred_cost <= 0.0);
}

void calib_observe(int step, double max_load, double prev_move_time) {
    int keep = 0;
    for (int k = 0; k < n_pend; k++) {
        Pending *p = &pend[k];
        /* move cost: measured in the step the moves ran (reported one step later) */
        if (!p->cost_done && step == p->step + 1) {
            if (p->pred_cost > 0.0) learn(CALIB_COST, p->x, prev_move_time / p->pred_cost);
            p->cost_done = 1;
        }
        if (step < p->step + CALIB_LAG) { pend[keep++] = *p; continue; }
        /* gain: attributable only if no other action ran in between */
        if (last_action_step == p->step && p->pred_gain > 0.0)
            learn(p->target, p->x, (p->load_before - max_load) / p->pred_gain);
    }
    n_pend = keep;
}

void calib_save(const char *state_path) {
    if (!state_path) return;
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s.tmp", state_path);
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    fprintf(f, "%d %d %ld\n", CALIB_DIM, CALIB_TARGETS, total);
    for (int t = 0; t < CALIB_TARGETS; t++) {
        fprintf(f, "%ld\n", n_t[t]);
        for (int i = 0; i < CALIB_DIM; i++) {
            for (int j = 0; j < CALIB_DIM; j++) fprintf(f, "%.12e ", A_inv[t][i][j]);
            fputc('\n', f);
        }
        for (int i = 0; i < CALIB_DIM; i++) fprintf(f, "%.12e ", bvec[t][i]);
        fputc('\n', f);
    }
    fclose(f);
    rename(tmp, state_path);
}

long calib_samples(void) { return samples; }

double calib_mean(int target) { return ratio_n[target] > 0 ? ratio_sum[target] / ratio_n[target] : 0.0; }
