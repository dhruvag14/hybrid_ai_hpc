/**
 * greedy_balancer.c
 * =================
 * Greedy load balancing for AMR simulations (master-based).
 *
 * Algorithm (run on rank 0 over a private copy of the pressure vector):
 *   1. Find the most overloaded rank (max pressure) and the least loaded one.
 *   2. If the hot rank exceeds the mean by GREEDY_IMBALANCE_THRESH, plan to
 *      move one block hot -> cold and update the copy by the average
 *      per-block pressure of the hot rank.
 *   3. Repeat until balanced, the move would overshoot, or
 *      GREEDY_MAX_ROUNDS is reached.
 *
 * The previous version re-used the stale pressure vector every round (so it
 * planned the same hot->cold move ten times), duplicated the simulator's
 * Block/PerfState structs with a different layout, and was never called by
 * the dispatcher. It is now a pure planner; see balancers.h.
 *
 * Comparison to diffusion:
 *   - Greedy: fast convergence, needs global information.
 *   - Diffusion: slower convergence, neighbour-only information.
 */

#include "balancers.h"

#define GREEDY_MAX_ROUNDS        10
#define GREEDY_IMBALANCE_THRESH  0.10

int greedy_plan(const double *pressures, const int *nblocks, int size,
                MigrationPair *out, int max_out) {
    if (size < 2 || size > 4096) return 0;

    double p[size];
    int nb[size];
    double total = 0.0;
    for (int r = 0; r < size; r++) {
        p[r] = pressures[r];
        nb[r] = nblocks[r];
        total += p[r];
    }
    double avg = total / size;

    int n = 0;
    for (int round = 0; round < GREEDY_MAX_ROUNDS && n < max_out; round++) {
        int hot = 0, cold = 0;
        for (int r = 1; r < size; r++) {
            if (p[r] > p[hot]) hot = r;
            if (p[r] < p[cold]) cold = r;
        }
        if (hot == cold) break;
        if (p[hot] <= avg * (1.0 + GREEDY_IMBALANCE_THRESH)) break;
        if (p[hot] <= p[cold] * 1.1) break;
        if (nb[hot] <= 1) break;          /* never empty a rank completely */

        double unit = p[hot] / nb[hot];   /* expected pressure carried by one block */
        if (p[cold] + unit >= p[hot]) break;  /* move would only swap the hotspot */

        out[n].src = hot;
        out[n].dest = cold;
        out[n].id = -1;
        n++;
        p[hot] -= unit;  nb[hot]--;
        p[cold] += unit; nb[cold]++;
    }
    return n;
}
