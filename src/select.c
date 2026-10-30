/*
 * select.c - strategy selection across repeated runs (D-058). See select.h.
 */
#include "select.h"

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *select_arm_names[SELECT_ARMS] = {"SLHLB", "MIGONLY", "APXONLY", "DIFFUSION", "GREEDY", "NONE"};
/* exploration order: the engine first, risky plain migration last */
static const int explore_order[SELECT_ARMS] = {ARM_SLHLB, ARM_MIGONLY, ARM_APXONLY, ARM_NONE, ARM_DIFFUSION, ARM_GREEDY};

typedef struct { int wl, size, M, net; double n[SELECT_ARMS], mean[SELECT_ARMS]; } Ctx;

static Ctx *all = NULL;            /* rank 0: every context in the file */
static int n_all = 0;
static Ctx cur;                    /* this job's context (all ranks)   */
static int run_arm = ARM_SLHLB, cur_arm = ARM_SLHLB, aborted = 0, steps = 0;
static double run_t = 0.0, run_cells = 0.0;

static int same(const Ctx *a, const Ctx *b) { return a->wl == b->wl && a->size == b->size && a->M == b->M && a->net == b->net; }

int select_best_arm(void) {
    int b = -1;
    for (int a = 0; a < SELECT_ARMS; a++)
        if (cur.n[a] > 0 && (b < 0 || cur.mean[a] > cur.mean[b])) b = a;
    return b < 0 ? ARM_SLHLB : b;
}

static int choose(void) {
    for (int k = 0; k < SELECT_ARMS; k++)              /* every arm once, in a safe order */
        if (cur.n[explore_order[k]] <= 0.0) return explore_order[k];
    return select_best_arm();                          /* then follow the leader */
}

void select_init(int rank, const char *state_path, int workload, int size, int M, int net_class) {
    memset(&cur, 0, sizeof(cur));
    cur.wl = workload; cur.size = size; cur.M = M; cur.net = net_class;
    if (rank == 0 && state_path) {
        FILE *f = fopen(state_path, "r");
        Ctx c;
        while (f && fscanf(f, "%d %d %d %d", &c.wl, &c.size, &c.M, &c.net) == 4) {
            int ok = 1;
            for (int a = 0; ok && a < SELECT_ARMS; a++) ok = fscanf(f, "%lf %lf", &c.n[a], &c.mean[a]) == 2;
            if (!ok) break;
            all = realloc(all, (size_t)(n_all + 1) * sizeof(Ctx));
            all[n_all++] = c;
            if (same(&c, &cur)) cur = c;
        }
        if (f) fclose(f);
    }
    double buf[2 * SELECT_ARMS];
    for (int a = 0; a < SELECT_ARMS; a++) { buf[a] = cur.n[a]; buf[SELECT_ARMS + a] = cur.mean[a]; }
    MPI_Bcast(buf, 2 * SELECT_ARMS, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    for (int a = 0; a < SELECT_ARMS; a++) { cur.n[a] = buf[a]; cur.mean[a] = buf[SELECT_ARMS + a]; }
    run_arm = cur_arm = choose();
    aborted = 0; steps = 0; run_t = run_cells = 0.0;
}

static void record(void) {
    if (steps <= 0 || run_t <= 0.0) return;
    double r = run_cells / run_t;                      /* equivalent cell updates per second */
    cur.n[run_arm] += 1.0;
    cur.mean[run_arm] += (r - cur.mean[run_arm]) / cur.n[run_arm];
}

int select_step(int step, double cycle_s, double equiv_cells) {
    (void)step;
    if (aborted) return cur_arm;                       /* best arm until the end; reward recorded */
    run_t += cycle_s;
    run_cells += equiv_cells;
    steps++;
    int best = select_best_arm();
    if (run_arm != best && cur.n[best] > 0 && steps >= SELECT_MIN_STEPS
        && run_cells / run_t < SELECT_ABORT * cur.mean[best]) {
        record();                                      /* what the arm achieved before the abort */
        aborted = 1;
        cur_arm = best;
    }
    return cur_arm;
}

void select_finish(int rank, const char *state_path) {
    if (!aborted) record();
    if (rank != 0 || !state_path) return;
    int found = 0;
    for (int i = 0; i < n_all; i++) if (same(&all[i], &cur)) { all[i] = cur; found = 1; }
    if (!found) { all = realloc(all, (size_t)(n_all + 1) * sizeof(Ctx)); all[n_all++] = cur; }
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s.tmp", state_path);
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    for (int i = 0; i < n_all; i++) {
        fprintf(f, "%d %d %d %d", all[i].wl, all[i].size, all[i].M, all[i].net);
        for (int a = 0; a < SELECT_ARMS; a++) fprintf(f, " %.6g %.10g", all[i].n[a], all[i].mean[a]);
        fputc('\n', f);
    }
    fclose(f);
    rename(tmp, state_path);
}

int select_run_arm(void) { return run_arm; }
double select_run_time(void) { return run_t; }
double select_run_cells(void) { return run_cells; }
int select_aborted(void) { return aborted; }
double select_runs(void) {
    double s = 0.0;
    for (int a = 0; a < SELECT_ARMS; a++) s += cur.n[a];
    return s;
}
