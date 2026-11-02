#ifndef BALANCERS_H
#define BALANCERS_H

/*
 * Baseline load-balancer planners (greedy, Cybenko diffusion).
 *
 * Planners are pure functions of the global pressure vector: they never call
 * MPI themselves. Rank 0 runs the planner, broadcasts the resulting move list
 * and every rank executes it through the simulator's migrate_block()
 * handshake, in list order. Keeping all communication in one place is what
 * makes the baselines deadlock-free on a multi-node TCP network.
 */

#define MAX_PLAN 16        /* baseline planners */
#define MAX_PLAN_SL 64     /* SL-HLB plans (D-061: one plan may relieve every slow rank) */

typedef struct {
    int src, dest;
    int id;            /* block to move, or -1: the source picks (D-061) */
} MigrationPair;

/* Repeatedly move one block from the most- to the least-loaded rank. */
int greedy_plan(const double *pressures, const int *nblocks, int size,
                MigrationPair *out, int max_out);

/* First-order diffusion on the rank ring (neighbours = rank +/- 1). */
int diffusion_plan(const double *pressures, const int *nblocks, int size,
                   MigrationPair *out, int max_out);

#endif
