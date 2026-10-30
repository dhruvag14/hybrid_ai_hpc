#ifndef ZOLTAN_WRAPPER_H
#define ZOLTAN_WRAPPER_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ZoltanContext ZoltanContext;

int zoltan_available(void);
int zoltan_context_create(ZoltanContext **ctx, int rank, int nprocs);
void zoltan_context_destroy(ZoltanContext *ctx);

/* RCB partition of objects with coordinates (x, y) and weights - collective call */
int zoltan_partition_from_arrays(ZoltanContext *ctx,
                                 int *gids,
                                 double *x,
                                 double *y,
                                 double *weights,
                                 int count,
                                 int *dest_ranks,
                                 int *permute_order);
int zoltan_compute_hilbert_key(int x, int y, int order);

#ifdef __cplusplus
}
#endif

#endif
