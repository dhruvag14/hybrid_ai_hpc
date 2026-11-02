/**
 * diffusion_balancer.c
 * ====================
 * Diffusion-based load balancing for AMR simulations (Cybenko algorithm).
 *
 * Algorithm (first-order diffusion on the logical rank ring):
 *   For each of DIFFUSION_MAX_ITER sweeps over a copy of the pressures:
 *     flow(i -> j) = DIFFUSION_BETA * (p_i - p_j)   for ring edges (i, i+1)
 *     If the flow is worth at least half a block of the sender, plan one
 *     block move along that edge and update the copy.
 *
 * Only neighbour information is used to decide each edge, which is what
 * distinguishes diffusion from the global greedy/SL-HLB engines. With
 * `mpirun --map-by node` neighbouring ranks sit on different physical nodes,
 * so every diffusion move crosses the Ethernet link.
 *
 * The previous version ran its own MPI_Barrier/MPI_Allreduce loop in which
 * balanced ranks left the loop early (mismatched collectives -> deadlock),
 * received with an MPI_Iprobe race, and was never called by the dispatcher.
 * It is now a pure planner; see balancers.h.
 *
 * Paper Reference:
 *   Cybenko, G. (1989). "Dynamic load balancing for distributed memory
 *   multiprocessors." J. Parallel Distrib. Comput., 7(2), 279-301.
 */

#include "balancers.h"

#define DIFFUSION_MAX_ITER  5
#define DIFFUSION_THRESH    0.10    /* 10% imbalance threshold */
#define DIFFUSION_BETA      (1.0 / 3.0)  /* stable for degree-2 ring: beta <= 1/(deg+1) */

int diffusion_plan(const double *pressures, const int *nblocks, int size,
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
    int edges = (size == 2) ? 1 : size;  /* a 2-rank "ring" has one edge */
    for (int iter = 0; iter < DIFFUSION_MAX_ITER && n < max_out; iter++) {
        int moved = 0;
        for (int i = 0; i < edges && n < max_out; i++) {
            int j = (i + 1) % size;
            int from = (p[i] >= p[j]) ? i : j;
            int to = (from == i) ? j : i;
            if (p[from] <= avg * (1.0 + DIFFUSION_THRESH)) continue;
            if (nb[from] <= 1) continue;

            double flow = DIFFUSION_BETA * (p[from] - p[to]);
            double unit = p[from] / nb[from];
            if (flow < 0.5 * unit) continue;

            out[n].src = from;
            out[n].dest = to;
            out[n].id = -1;
            n++;
            moved = 1;
            p[from] -= unit; nb[from]--;
            p[to] += unit;   nb[to]++;
        }
        if (!moved) break;
    }
    return n;
}
