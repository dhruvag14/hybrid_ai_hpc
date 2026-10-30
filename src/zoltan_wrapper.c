#include "zoltan_wrapper.h"

#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>

#ifdef ENABLE_ZOLTAN
#include <trilinos/zoltan.h>
#include <mpi.h>
#endif

struct ZoltanContext {
    int rank;
    int nprocs;
    int enabled;
#ifdef ENABLE_ZOLTAN
    struct Zoltan_Struct *zz;
#endif
};

int zoltan_available(void) {
#ifdef ENABLE_ZOLTAN
    return 1;
#else
    return 0;
#endif
}

int zoltan_context_create(ZoltanContext **ctx, int rank, int nprocs) {
    if (!ctx) return -1;
    *ctx = NULL;
    ZoltanContext *c = calloc(1, sizeof(*c));
    if (!c) return -2;
    c->rank = rank; c->nprocs = nprocs; c->enabled = 0;
#ifdef ENABLE_ZOLTAN
    c->enabled = 1;
    static int zoltan_initialized = 0;  /* Guard Zoltan_Initialize to run only once */
    if (!zoltan_initialized) {
        float ver = 0.0f;
        Zoltan_Initialize(0, NULL, &ver);
        zoltan_initialized = 1;
    }
    c->zz = Zoltan_Create(MPI_COMM_WORLD);
    if (!c->zz) { free(c); return -3; }
#endif
    *ctx = c; return 0;
}

void zoltan_context_destroy(ZoltanContext *ctx) {
    if (!ctx) return;
#ifdef ENABLE_ZOLTAN
    if (ctx->zz) Zoltan_Destroy(&ctx->zz);
#endif
    free(ctx);
}

#ifdef ENABLE_ZOLTAN
/* meta struct passed to callbacks */
typedef struct {
    int count;
    int *gids;
    double *x;        /* block centre, domain coordinates */
    double *y;
    double *weights;  /* measured compute cost (s/step)   */
} ZMeta;

static int cb_num_obj(void *data, int *ierr) {
    ZMeta *m = (ZMeta *)data; if (ierr) *ierr = ZOLTAN_OK; return m->count;
}

static void cb_obj_list(void *data, int num_gid_entries, int num_lid_entries,
                        ZOLTAN_ID_PTR global_ids, ZOLTAN_ID_PTR local_ids,
                        int wdim, float *objwgts, int *ierr) {
    ZMeta *m = (ZMeta *)data;
    (void)num_gid_entries; (void)num_lid_entries;
    for (int i = 0; i < m->count; ++i) {
        global_ids[i] = (ZOLTAN_ID_TYPE)m->gids[i];
        local_ids[i] = (ZOLTAN_ID_TYPE)i;
        if (wdim > 0 && objwgts) objwgts[i*wdim] = (m->weights? (float)m->weights[i] : 1.0f);
    }
    if (ierr) *ierr = ZOLTAN_OK;
}

static int cb_num_geom(void *data, int *ierr) { (void)data; if (ierr) *ierr = ZOLTAN_OK; return 2; }

static void cb_geom(void *data, int num_gid_entries, int num_lid_entries,
                    ZOLTAN_ID_PTR global_id, ZOLTAN_ID_PTR local_id,
                    double *geom_vec, int *ierr) {
    ZMeta *m = (ZMeta *)data;
    (void)num_gid_entries; (void)num_lid_entries; (void)global_id;
    int idx = (int)local_id[0];
    if (idx >= 0 && idx < m->count) { geom_vec[0] = m->x[idx]; geom_vec[1] = m->y[idx]; }
    else { geom_vec[0] = geom_vec[1] = 0.0; }
    if (ierr) *ierr = ZOLTAN_OK;
}
#endif

int zoltan_partition_from_arrays(ZoltanContext *ctx,
                                 int *gids,
                                 double *x,
                                 double *y,
                                 double *weights,
                                 int count,
                                 int *dest_ranks,
                                 int *permute_order) {
#ifdef ENABLE_ZOLTAN
    /* Zoltan_LB_Partition is collective: a rank that owns zero blocks must
     * still enter it, otherwise every other rank hangs inside the call.
     * So count == 0 is valid here; only reject genuinely bad input. */
    if (!ctx || count < 0 || (count > 0 && !gids)) return -1;
    if (!ctx->enabled) return -2;

    ZMeta meta;
    meta.count = count; meta.gids = gids; meta.x = x; meta.y = y; meta.weights = weights;

    Zoltan_Set_Param(ctx->zz, "LB_METHOD", "RCB");
    Zoltan_Set_Param(ctx->zz, "NUM_GID_ENTRIES", "1");
    Zoltan_Set_Param(ctx->zz, "NUM_LID_ENTRIES", "1");
    Zoltan_Set_Param(ctx->zz, "OBJ_WEIGHT_DIM", "1");
    /* Disable debug logging to reduce overhead */
    Zoltan_Set_Param(ctx->zz, "DEBUG_LEVEL", "0");
    char buf[32]; snprintf(buf, sizeof(buf), "%d", ctx->nprocs); Zoltan_Set_Param(ctx->zz, "NUM_GLOBAL_PARTS", buf);

    Zoltan_Set_Num_Obj_Fn(ctx->zz, cb_num_obj, &meta);
    Zoltan_Set_Obj_List_Fn(ctx->zz, cb_obj_list, &meta);
    Zoltan_Set_Num_Geom_Fn(ctx->zz, cb_num_geom, &meta);
    Zoltan_Set_Geom_Fn(ctx->zz, cb_geom, &meta);

    int changes = 0;
    int num_gid_entries = 1;
    int num_lid_entries = 1;
    int num_import = 0;
    int num_export = 0;
    ZOLTAN_ID_PTR import_gids = NULL;
    ZOLTAN_ID_PTR import_lids = NULL;
    int *import_procs = NULL;
    int *import_to_part = NULL;
    ZOLTAN_ID_PTR export_gids = NULL;
    ZOLTAN_ID_PTR export_lids = NULL;
    int *export_procs = NULL;
    int *export_to_part = NULL;

    int rc = Zoltan_LB_Partition(ctx->zz,
                                 &changes,
                                 &num_gid_entries,
                                 &num_lid_entries,
                                 &num_import,
                                 &import_gids,
                                 &import_lids,
                                 &import_procs,
                                 &import_to_part,
                                 &num_export,
                                 &export_gids,
                                 &export_lids,
                                 &export_procs,
                                 &export_to_part);
    /* default: assign to local rank */
    for (int i = 0; i < count; ++i) dest_ranks[i] = ctx->rank;
    if (permute_order) for (int i = 0; i < count; ++i) permute_order[i] = i;

    if (rc == ZOLTAN_OK && num_export > 0 && export_lids && export_to_part) {
        for (int i = 0; i < num_export; ++i) {
            int local = (int)export_lids[i];
            int part = export_to_part[i];
            if (local >= 0 && local < count) dest_ranks[local] = part;
        }
    }

    /* Arrays come from Zoltan's allocator; release them through its API. */
    Zoltan_LB_Free_Part(&import_gids, &import_lids, &import_procs, &import_to_part);
    Zoltan_LB_Free_Part(&export_gids, &export_lids, &export_procs, &export_to_part);

    return rc == ZOLTAN_OK ? 0 : -5;
#else
    (void)ctx; (void)gids; (void)x; (void)y; (void)weights; (void)count; (void)dest_ranks; (void)permute_order;
    return -2;
#endif
}

int zoltan_compute_hilbert_key(int x, int y, int order) {
    int rx, ry, s, d = 0;
    if (order <= 0) return 0;
    for (s = order / 2; s > 0; s /= 2) {
        rx = (x & s) > 0; ry = (y & s) > 0;
        d += s * s * ((3 * rx) ^ ry);
        if (ry == 0) {
            if (rx == 1) { x = order - 1 - x; y = order - 1 - y; }
            int t = x; x = y; y = t;
        }
    }
    return d;
}
