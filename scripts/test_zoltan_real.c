#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trilinos/zoltan.h>

#ifndef ZOLTAN_OK
#define ZOLTAN_OK 0
#endif

typedef struct {
    int rank;
    int nprocs;
    int count;
    int gid_base;
} TestData;

static int num_obj_fn(void *data, int *ierr) {
    TestData *t = (TestData *)data;
    if (ierr) {
        *ierr = ZOLTAN_OK;
    }
    return t->count;
}

static int num_geom_fn(void *data, int *ierr) {
    (void)data;
    if (ierr) {
        *ierr = ZOLTAN_OK;
    }
    return 2;
}

static void obj_list_fn(void *data,
                        int num_gid_entries,
                        int num_lid_entries,
                        ZOLTAN_ID_PTR global_ids,
                        ZOLTAN_ID_PTR local_ids,
                        int wdim,
                        float *objwgts,
                        int *ierr) {
    TestData *t = (TestData *)data;
    for (int i = 0; i < t->count; ++i) {
        global_ids[i * num_gid_entries] = (ZOLTAN_ID_TYPE)(t->gid_base + i);
        local_ids[i * num_lid_entries] = (ZOLTAN_ID_TYPE)i;
        if (wdim > 0) {
            objwgts[i * wdim] = 1.0f;
        }
    }
    if (ierr) {
        *ierr = ZOLTAN_OK;
    }
}

static void geom_fn(void *data,
                    int num_gid_entries,
                    int num_lid_entries,
                    ZOLTAN_ID_PTR global_id,
                    ZOLTAN_ID_PTR local_id,
                    double *geom_vec,
                    int *ierr) {
    (void)num_gid_entries;
    (void)num_lid_entries;
    (void)local_id;
    TestData *t = (TestData *)data;
    int idx = (int)(global_id[0] - t->gid_base);
    geom_vec[0] = (double)t->rank + 0.1 * (double)idx;
    geom_vec[1] = (double)idx;
    if (ierr) {
        *ierr = ZOLTAN_OK;
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int nprocs = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    float version = 0.0f;
    int init_rc = Zoltan_Initialize(argc, argv, &version);
    if (rank == 0) {
        printf("Zoltan version: %.2f\n", version);
        printf("Zoltan init rc: %d\n", init_rc);
    }

    struct Zoltan_Struct *zz = Zoltan_Create(MPI_COMM_WORLD);
    if (zz == NULL) {
        if (rank == 0) {
            printf("Zoltan_Create failed\n");
        }
        MPI_Finalize();
        return 1;
    }

    Zoltan_Set_Param(zz, "LB_METHOD", "RCB");
    Zoltan_Set_Param(zz, "NUM_GID_ENTRIES", "1");
    Zoltan_Set_Param(zz, "NUM_LID_ENTRIES", "1");
    Zoltan_Set_Param(zz, "OBJ_WEIGHT_DIM", "1");
    Zoltan_Set_Param(zz, "NUM_GLOBAL_PARTS", "2");
    Zoltan_Set_Param(zz, "RETURN_LISTS", "PARTITION");
    Zoltan_Set_Param(zz, "DEBUG_LEVEL", "0");
    Zoltan_Set_Param(zz, "RCB_RECTILINEAR_BLOCKS", "1");

    TestData data;
    data.rank = rank;
    data.nprocs = nprocs;
    data.count = 2;
    data.gid_base = rank * 100;

    Zoltan_Set_Num_Obj_Fn(zz, num_obj_fn, &data);
    Zoltan_Set_Num_Geom_Fn(zz, num_geom_fn, &data);
    Zoltan_Set_Obj_List_Fn(zz, obj_list_fn, &data);
    Zoltan_Set_Geom_Fn(zz, geom_fn, &data);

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

    int part_rc = Zoltan_LB_Partition(zz,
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

    if (rank == 0) {
        printf("Zoltan partition rc: %d\n", part_rc);
        printf("num_export: %d\n", num_export);
        printf("num_import: %d\n", num_import);
    }

    Zoltan_LB_Free_Data(&import_gids, &import_lids, &import_procs,
                        &export_gids, &export_lids, &export_procs);
    free(import_to_part);
    free(export_to_part);
    Zoltan_Destroy(&zz);

    MPI_Finalize();
    return part_rc == ZOLTAN_OK ? 0 : 1;
}
