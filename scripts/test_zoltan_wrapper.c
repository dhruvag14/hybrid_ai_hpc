#include "../src/zoltan_wrapper.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int avail = zoltan_available();
    if (rank == 0) {
        printf("zoltan_available=%d\n", avail);
    }

    if (avail) {
        ZoltanContext *ctx = NULL;
        int rc = zoltan_context_create(&ctx, rank, size);
        if (rank == 0) {
            printf("create_rc=%d\n", rc);
        }

        if (rc == 0 && ctx != NULL) {
            int gids[2] = {rank * 2 + 1, rank * 2 + 2};
            double x[2] = {0.1 * rank, 0.1 * rank + 0.05};
            double y[2] = {0.2, 0.7};
            double w[2] = {1.0, 1.0};
            int dest_ranks[2] = {rank, rank};
            int permute[2] = {0, 1};

            rc = zoltan_partition_from_arrays(ctx, gids, x, y, w, 2, dest_ranks, permute);
            if (rank == 0) {
                printf("partition_rc=%d\n", rc);
            }

            zoltan_context_destroy(ctx);
        }
    }

    MPI_Finalize();
    return 0;
}
