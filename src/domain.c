/**
 * domain.c — block-structured AMR domain, Hilbert partition, halo exchange.
 * See domain.h for the data layout.
 */
#include "domain.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

enum { FACE_W = 0, FACE_E = 1, FACE_S = 2, FACE_N = 3 };
static const int OPPOSITE[4] = {FACE_E, FACE_W, FACE_N, FACE_S};

/* ---------------------------------------------------------------- Hilbert */
static void hrot(int n, int *x, int *y, int rx, int ry) {
    if (ry == 0) {
        if (rx == 1) { *x = n - 1 - *x; *y = n - 1 - *y; }
        int t = *x; *x = *y; *y = t;
    }
}
static int xy2h(int n, int x, int y) {
    int d = 0;
    for (int s = n / 2; s > 0; s /= 2) {
        int rx = (x & s) > 0, ry = (y & s) > 0;
        d += s * s * ((3 * rx) ^ ry);
        hrot(s, &x, &y, rx, ry);
    }
    return d;
}
static int pow2_at_least(int m) { int p = 1; while (p < m) p <<= 1; return p; }

int block_hilbert_key(const Domain *d, const Block *b) {
    return xy2h(pow2_at_least(d->M), b->bx, b->by);
}

/* ------------------------------------------------------------- lifecycle */
int domain_init(Domain *d, int M, int base_n, int lmax, enum Workload w, int rank, int size) {
    memset(d, 0, sizeof(*d));
    d->M = M; d->nb = M * M; d->base_n = base_n; d->lmax = lmax;
    d->workload = w; d->nf = (w == WORKLOAD_NAVIER) ? 3 : 1;
    d->rank = rank; d->size = size;
    d->owner = calloc((size_t)d->nb, sizeof(int));
    d->res = calloc((size_t)d->nb, sizeof(int));
    return (d->owner && d->res) ? 0 : -1;
}

void domain_free(Domain *d) {
    free(d->owner); free(d->res);
    d->owner = d->res = NULL;
}

int block_alloc(Block *b, int n, int nf) {
    size_t cells = (size_t)nf * FSTRIDE(n) * FSTRIDE(n);
    double *f = calloc(cells, sizeof(double));
    if (!f) return -1;
    free(b->f);
    b->f = f; b->n = n; b->nf = nf;
    return 0;
}

void block_free(Block *b) {
    free(b->f); free(b->shadow); free(b->fine0); free(b->f32);
    b->f = b->shadow = b->fine0 = NULL;
    b->f32 = NULL;
    b->active = 0;
}

typedef struct { int key, id; } KeyId;
static int cmp_key(const void *a, const void *b) {
    return ((const KeyId *)a)->key - ((const KeyId *)b)->key;
}

int domain_create_blocks(Domain *d, Block *blocks, int max_blocks) {
    return domain_create_blocks_w(d, blocks, max_blocks, NULL);
}

int domain_create_blocks_w(Domain *d, Block *blocks, int max_blocks, const double *weight) {
    KeyId *order = malloc((size_t)d->nb * sizeof(KeyId));
    if (!order) return -1;
    int P = pow2_at_least(d->M);
    for (int id = 0; id < d->nb; id++) {
        order[id].id = id;
        order[id].key = xy2h(P, id % d->M, id / d->M);
    }
    qsort(order, (size_t)d->nb, sizeof(KeyId), cmp_key);
    /* Contiguous Hilbert chunks: rank r owns positions [r*nb/size, (r+1)*nb/size),
       or with weights [nb W_r, nb W_{r+1}), W_r = sum of the weights before r
       over their total, rounded, at least one block per rank (D-067). */
    int lo = (int)((long)d->rank * d->nb / d->size);
    int hi = (int)((long)(d->rank + 1) * d->nb / d->size);
    if (weight) {
        double tot = 0.0, acc = 0.0;
        for (int r = 0; r < d->size; r++) tot += weight[r] > 0.0 ? weight[r] : 0.0;
        int prev = 0;
        for (int r = 0; r < d->size && tot > 0.0; r++) {
            acc += weight[r] > 0.0 ? weight[r] : 0.0;
            int cut = (int)floor(acc / tot * d->nb + 0.5);
            int minc = prev + 1, maxc = d->nb - (d->size - 1 - r);   /* >= 1 block each */
            if (cut < minc) cut = minc;
            if (cut > maxc) cut = maxc;
            if (r == d->size - 1) cut = d->nb;
            if (r == d->rank) { lo = prev; hi = cut; }
            prev = cut;
        }
    }
    int k = 0;
    for (int p = lo; p < hi; p++) {
        if (k >= max_blocks) { free(order); return -2; }
        Block *b = &blocks[k++];
        memset(b, 0, sizeof(*b));
        b->id = order[p].id; b->bx = b->id % d->M; b->by = b->id / d->M;
        b->level = 0; b->approx = 0; b->locked_until = -1;
        if (block_alloc(b, d->base_n, d->nf) != 0) { free(order); return -3; }
        b->active = 1;
    }
    free(order);
    return k;
}

int local_index_of(const Block *blocks, int max_blocks, int id) {
    for (int i = 0; i < max_blocks; i++)
        if (blocks[i].active && blocks[i].id == id) return i;
    return -1;
}

/* ------------------------------------------------------------ resolution */
static double minmod(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return fabs(a) < fabs(b) ? a : b;
}

void prolong_field(const double *src, int n, double *dst, int r, int linear) {
    int nn = n * r, sc = FSTRIDE(n), sf = FSTRIDE(nn);
    for (int J = 1; J <= n; J++)
        for (int I = 1; I <= n; I++) {
            double c = src[(size_t)J * sc + I], sx = 0.0, sy = 0.0;
            if (linear) {
                sx = minmod(c - src[(size_t)J * sc + I - 1], src[(size_t)J * sc + I + 1] - c);
                sy = minmod(c - src[(size_t)(J - 1) * sc + I], src[(size_t)(J + 1) * sc + I] - c);
            }
            for (int q = 0; q < r; q++)
                for (int p = 0; p < r; p++) {
                    double ox = (p + 0.5) / r - 0.5, oy = (q + 0.5) / r - 0.5;   /* mean 0 */
                    dst[(size_t)((J - 1) * r + q + 1) * sf + (I - 1) * r + p + 1] = c + sx * ox + sy * oy;
                }
        }
}

int block_resize(Block *b, int new_n) {
    int n = b->n;
    if (new_n == n) return 0;
    size_t cells = (size_t)b->nf * FSTRIDE(new_n) * FSTRIDE(new_n);
    double *g = calloc(cells, sizeof(double));
    if (!g) return -1;
    size_t so = (size_t)FSTRIDE(n) * FSTRIDE(n), sn = (size_t)FSTRIDE(new_n) * FSTRIDE(new_n);
    for (int k = 0; k < b->nf; k++) {
        const double *src = b->f + k * so;
        double *dst = g + k * sn;
        if (new_n > n) {                       /* prolong: conservative linear (D-038) */
            prolong_field(src, n, dst, new_n / n, 1);
        } else {                               /* restrict: cell average     */
            int r = n / new_n;
            double inv = 1.0 / (r * r);
            for (int j = 1; j <= new_n; j++)
                for (int i = 1; i <= new_n; i++) {
                    double s = 0.0;
                    for (int jj = 0; jj < r; jj++)
                        for (int ii = 0; ii < r; ii++)
                            s += src[(size_t)((j - 1) * r + jj + 1) * FSTRIDE(n) + (i - 1) * r + ii + 1];
                    dst[(size_t)j * FSTRIDE(new_n) + i] = s * inv;
                }
        }
    }
    free(b->f);
    b->f = g; b->n = new_n;
    return 0;
}

int block_apply_resolution(const Domain *d, Block *b) {
    int fp32 = b->approx && b->approx_kind == APPROX_FP32;
    int target = block_req_n(d, b);
    if (b->approx && !fp32) target /= 2;
    if (target < 4) target = 4;
    if (!fp32 || target != b->n) block_set_fp32(b, 0);
    int rc = block_resize(b, target);
    if (rc == 0 && fp32) rc = block_set_fp32(b, 1);
    return rc;
}

static void copy_interior(Block *b, int to64) {
    int n = b->n;
    size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
    for (int k = 0; k < b->nf; k++)
        for (int j = 1; j <= n; j++) {
            size_t o = k * fs + (size_t)j * FSTRIDE(n) + 1;
            if (to64) for (int i = 0; i < n; i++) b->f[o + i] = b->f32[o + i];
            else      for (int i = 0; i < n; i++) b->f32[o + i] = (float)b->f[o + i];
        }
}
void block_sync64(Block *b) { if (b->f32) copy_interior(b, 1); }
void block_sync32(Block *b) { if (b->f32) copy_interior(b, 0); }

int block_set_fp32(Block *b, int on) {
    if (!on) {
        if (b->f32) { copy_interior(b, 1); free(b->f32); b->f32 = NULL; }
        return 0;
    }
    if (b->f32) return 0;
    size_t cnt = (size_t)b->nf * FSTRIDE(b->n) * FSTRIDE(b->n);
    b->f32 = malloc(cnt * sizeof(float));
    if (!b->f32) return -1;
    for (size_t q = 0; q < cnt; q++) b->f32[q] = (float)b->f[q];
    b->bound_pending += 1.0;                 /* one rounding of every value (D-065) */
    return 0;
}

double block_payload_bytes(const Block *b) {
    return (double)b->nf * b->n * b->n * sizeof(double);
}

/* ---------------------------------------------------------------- tables */
void domain_sync_tables(Domain *d, const Block *blocks, int max_blocks, int *flag) {
    int *tmp = calloc((size_t)2 * d->nb + 1, sizeof(int));
    int *out = calloc((size_t)2 * d->nb + 1, sizeof(int));
    for (int i = 0; i < max_blocks; i++) {
        if (!blocks[i].active) continue;
        tmp[blocks[i].id] = d->rank + 1;
        tmp[d->nb + blocks[i].id] = blocks[i].n;
    }
    tmp[2 * d->nb] = flag ? *flag : 0;
    MPI_Allreduce(tmp, out, 2 * d->nb + 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (flag) *flag = out[2 * d->nb];
    for (int id = 0; id < d->nb; id++) {
        d->owner[id] = out[id] - 1;
        d->res[id] = out[d->nb + id];
    }
    free(tmp); free(out);
}

/* ---------------------------------------------------------- halo exchange */
static int neighbour_id(const Domain *d, const Block *b, int face) {
    int x = b->bx, y = b->by;
    switch (face) {
        case FACE_W: x--; break;
        case FACE_E: x++; break;
        case FACE_S: y--; break;
        default:     y++; break;
    }
    if (x < 0 || y < 0 || x >= d->M || y >= d->M) return -1;  /* physical wall */
    return y * d->M + x;
}

/* Interior cells adjacent to `face`, field k, resampled to n_out values. */
static void get_edge(const Block *b, int face, int k, double *out, int n_out) {
    int n = b->n;
    double line[4096];
    double *v = (n <= 4096) ? line : malloc((size_t)n * sizeof(double));
    for (int t = 1; t <= n; t++) {
        switch (face) {
            case FACE_W: v[t - 1] = FAT(b, k, 1, t); break;
            case FACE_E: v[t - 1] = FAT(b, k, n, t); break;
            case FACE_S: v[t - 1] = FAT(b, k, t, 1); break;
            default:     v[t - 1] = FAT(b, k, t, n); break;
        }
    }
    if (n_out == n) {
        memcpy(out, v, (size_t)n * sizeof(double));
    } else if (n_out < n) {                    /* coarser receiver: average */
        int r = n / n_out;
        for (int t = 0; t < n_out; t++) {
            double s = 0.0;
            for (int q = 0; q < r; q++) s += v[t * r + q];
            out[t] = s / r;
        }
    } else {                                   /* finer receiver: replicate */
        int r = n_out / n;
        for (int t = 0; t < n_out; t++) out[t] = v[t / r];
    }
    if (v != line) free(v);
}

static void set_ghost(Block *b, int face, int k, const double *in) {
    int n = b->n;
    for (int t = 1; t <= n; t++) {
        switch (face) {
            case FACE_W: FAT(b, k, 0, t) = in[t - 1]; break;
            case FACE_E: FAT(b, k, n + 1, t) = in[t - 1]; break;
            case FACE_S: FAT(b, k, t, 0) = in[t - 1]; break;
            default:     FAT(b, k, t, n + 1) = in[t - 1]; break;
        }
    }
}

void domain_apply_bc(const Domain *d, Block *b, int nfx) {
    int n = b->n;
    for (int face = 0; face < 4; face++) {
        if (neighbour_id(d, b, face) >= 0) continue;
        for (int k = 0; k < nfx && k < b->nf; k++) {
            /* Heat: zero flux (ghost = interior). Navier: no-slip walls
               (velocity ghost = -interior), moving lid on the north wall
               (u ghost = 2*1 - interior), zero normal pressure gradient. */
            double sign = 1.0, wall = 0.0;
            if (d->workload == WORKLOAD_NAVIER && k < 2) {
                sign = -1.0;
                if (face == FACE_N && k == 0) wall = 2.0;   /* 2 * U_lid, U_lid = 1 */
            }
            for (int t = 1; t <= n; t++) {
                switch (face) {
                    case FACE_W: FAT(b, k, 0, t) = wall + sign * FAT(b, k, 1, t); break;
                    case FACE_E: FAT(b, k, n + 1, t) = wall + sign * FAT(b, k, n, t); break;
                    case FACE_S: FAT(b, k, t, 0) = wall + sign * FAT(b, k, t, 1); break;
                    default:     FAT(b, k, t, n + 1) = wall + sign * FAT(b, k, t, n); break;
                }
            }
        }
    }
}

int g_halo_aggregate = 1;
long g_halo_messages = 0;               /* halo messages sent by this rank */

/* ----------------------------------------------- halo compression (D-068) */
int g_halo_compress = HALO_RAW;
const int *g_halo_node = NULL;
int g_halo_all = 0;
int g_halo_nosnap = 0;
double g_halo_comp_errmax = 0.0, g_halo_raw_bytes = 0.0;

/* Values whose decoded magnitude is below HALO_SNAP_* go out as exact zeros
   (D-068): otherwise q16 turns runs of exact zeros next to one tiny value
   into denormals (lo + 65535 step), which spread into the zero regions and
   slow every kernel touching them (+75 % kernel time on an E-core rank,
   Navier, cluster). Added error <= the threshold, far below the bound. */
#define HALO_SNAP_Q16  1e-280
#define HALO_SNAP_FP32 1e-30
static double q16_value(double lo, double step, double c) {
    double y = lo + c * step;
    return (!g_halo_nosnap && fabs(y) < HALO_SNAP_Q16) ? 0.0 : y;
}

static int halo_mode(const Domain *d, int peer) {
    if (g_halo_compress == HALO_RAW || !g_halo_node) return HALO_RAW;
    return (g_halo_all || g_halo_node[peer] != g_halo_node[d->rank]) ? g_halo_compress : HALO_RAW;
}
/* Bytes of one message of `nfield` (segment, field) runs, `total` values. */
static size_t halo_bytes(int mode, int nfield, int total) {
    if (mode == HALO_FP32) return (size_t)total * sizeof(float);
    if (mode == HALO_Q16) return (size_t)nfield * 2 * sizeof(double) + (size_t)total * sizeof(unsigned short);
    return (size_t)total * sizeof(double);
}
/* Encode the runs (each `lens[k]` values starting at v + offs[k]) into out. */
static void halo_encode(int mode, const double *v, int total, const int *lens, int nrun, unsigned char *out) {
    if (mode == HALO_FP32) {
        float *o = (float *)out;
        for (int q = 0; q < total; q++) {
            o[q] = (!g_halo_nosnap && fabs(v[q]) < HALO_SNAP_FP32) ? 0.0f : (float)v[q];
            double e = fabs((double)o[q] - v[q]);
            if (e > g_halo_comp_errmax) g_halo_comp_errmax = e;
        }
        return;
    }
    unsigned char *p = out;
    const double *x = v;
    for (int k = 0; k < nrun; k++) {
        int n = lens[k];
        double lo = x[0], hi = x[0];
        for (int q = 1; q < n; q++) { if (x[q] < lo) lo = x[q]; if (x[q] > hi) hi = x[q]; }
        memcpy(p, &lo, sizeof lo); memcpy(p + sizeof lo, &hi, sizeof hi);
        p += 2 * sizeof(double);
        double step = (hi > lo) ? (hi - lo) / 65535.0 : 0.0;
        unsigned short *o = (unsigned short *)p;
        for (int q = 0; q < n; q++) {
            double c = step > 0.0 ? floor((x[q] - lo) / step + 0.5) : 0.0;
            if (c < 0.0) c = 0.0;
            if (c > 65535.0) c = 65535.0;
            o[q] = (unsigned short)c;
            double e = fabs(q16_value(lo, step, c) - x[q]);
            if (e > g_halo_comp_errmax) g_halo_comp_errmax = e;
        }
        p += (size_t)n * sizeof(unsigned short);
        x += n;
    }
}
/* runerr[k] (may be NULL): an upper bound on |decoded - sent| for every
   value of run k, from what the receiver sees (D-073). FP32: one rounding,
   |x| <= |f| (1 + u32); q16: half a step, plus the rounding of lo + c step,
   plus the zero snap. */
static void halo_decode(int mode, const unsigned char *in, int total, const int *lens, int nrun, double *v,
                        double *runerr) {
    const double u32 = 5.9604644775390625e-8, u64 = 1.1102230246251565e-16;
    if (mode == HALO_FP32) {
        const float *f = (const float *)in;
        for (int q = 0; q < total; q++) v[q] = f[q];
        if (runerr) {
            const double *x = v;
            for (int k = 0; k < nrun; k++) {
                double mx = 0.0;
                for (int q = 0; q < lens[k]; q++) if (fabs(x[q]) > mx) mx = fabs(x[q]);
                runerr[k] = u32 * (1.0 + 1e-6) * mx + (g_halo_nosnap ? 1.5e-45 : HALO_SNAP_FP32);
                x += lens[k];
            }
        }
        return;
    }
    const unsigned char *p = in;
    double *x = v;
    for (int k = 0; k < nrun; k++) {
        int n = lens[k];
        double lo, hi;
        memcpy(&lo, p, sizeof lo); memcpy(&hi, p + sizeof lo, sizeof hi);
        p += 2 * sizeof(double);
        double step = (hi > lo) ? (hi - lo) / 65535.0 : 0.0;
        const unsigned short *c = (const unsigned short *)p;
        for (int q = 0; q < n; q++) x[q] = q16_value(lo, step, (double)c[q]);
        if (runerr) runerr[k] = 0.5 * step + 4.0 * u64 * (fabs(lo) + fabs(hi)) + (g_halo_nosnap ? 0.0 : HALO_SNAP_Q16);
        p += (size_t)n * sizeof(unsigned short);
        x += n;
    }
}

typedef struct { int peer, key, li, face, len; } Seg;

static int cmp_seg(const void *a, const void *b) {
    const Seg *x = a, *y = b;
    if (x->peer != y->peer) return x->peer < y->peer ? -1 : 1;
    return (x->key > y->key) - (x->key < y->key);
}

double domain_exchange_begin(Domain *d, Block *blocks, int max_blocks, int nfx, int stage, HaloExchange *hx) {
    double sent = 0.0;
    int cap = 4 * max_blocks;
    Seg *snd = malloc((size_t)cap * sizeof(Seg)), *rcv = malloc((size_t)cap * sizeof(Seg));
    int ns = 0, nr = 0;
    /* Faces whose neighbour lives on another rank. The send segment for face f
       of block b is keyed by the RECEIVING side (neighbour id, opposite face),
       so sender and receiver order the segments identically. */
    for (int i = 0; i < max_blocks; i++) {
        Block *b = &blocks[i];
        if (!b->active) continue;
        for (int face = 0; face < 4; face++) {
            int nid = neighbour_id(d, b, face);
            if (nid < 0 || d->owner[nid] == d->rank) continue;
            int peer = d->owner[nid];
            snd[ns++] = (Seg){peer, nid * 4 + OPPOSITE[face], i, face, nfx * d->res[nid]};
            rcv[nr++] = (Seg){peer, b->id * 4 + face, i, face, nfx * b->n};
        }
    }
    qsort(snd, ns, sizeof(Seg), cmp_seg);
    qsort(rcv, nr, sizeof(Seg), cmp_seg);
    memset(hx, 0, sizeof(*hx));
    hx->nfx = nfx;
    hx->req = malloc((size_t)(2 * cap + 2) * sizeof(MPI_Request));
    hx->buf = calloc((size_t)(2 * cap + 2), sizeof(double *));
    hx->seg_li = malloc((size_t)(nr + 1) * sizeof(int));
    hx->seg_face = malloc((size_t)(nr + 1) * sizeof(int));
    hx->seg_len = malloc((size_t)(nr + 1) * sizeof(int));
    hx->seg_dst = malloc((size_t)(nr + 1) * sizeof(double *));
    hx->nseg = nr;
    hx->raw = calloc((size_t)(2 * cap + 2), sizeof(unsigned char *));
    hx->rq_a = malloc((size_t)(nr + 1) * sizeof(int));
    hx->rq_z = malloc((size_t)(nr + 1) * sizeof(int));
    hx->rq_dst = malloc((size_t)(nr + 1) * sizeof(double *));
    hx->nrq = 0;
    const int tag_base = stage * 8192;

    /* Receives: one per peer (aggregated) or one per face. */
    for (int a = 0; a < nr;) {
        int z = a, total = 0;
        if (g_halo_aggregate) { while (z < nr && rcv[z].peer == rcv[a].peer) total += rcv[z++].len; }
        else total = rcv[z++].len;
        double *r = malloc((size_t)total * sizeof(double));
        int tag = g_halo_aggregate ? tag_base : tag_base + 1 + rcv[a].key;
        int mode = halo_mode(d, rcv[a].peer);
        if (mode == HALO_RAW) {
            MPI_Irecv(r, total, MPI_DOUBLE, rcv[a].peer, tag, MPI_COMM_WORLD, &hx->req[hx->nreq]);
        } else {                                       /* compressed (D-068) */
            size_t nbytes = halo_bytes(mode, (z - a) * nfx, total);
            unsigned char *raw = malloc(nbytes);
            MPI_Irecv(raw, (int)nbytes, MPI_BYTE, rcv[a].peer, tag, MPI_COMM_WORLD, &hx->req[hx->nreq]);
            hx->raw[hx->nreq] = raw;
            hx->rq_a[hx->nrq] = a; hx->rq_z[hx->nrq] = z; hx->rq_dst[hx->nrq] = r; hx->nrq++;
        }
        hx->buf[hx->nreq++] = r;
        int off = 0;
        for (int q = a; q < z; q++) {
            hx->seg_li[q] = rcv[q].li; hx->seg_face[q] = rcv[q].face; hx->seg_len[q] = rcv[q].len;
            hx->seg_dst[q] = r + off; off += rcv[q].len;
        }
        a = z;
    }
    /* Sends, packed in the receiver's order. */
    for (int a = 0; a < ns;) {
        int z = a, total = 0;
        if (g_halo_aggregate) { while (z < ns && snd[z].peer == snd[a].peer) total += snd[z++].len; }
        else total = snd[z++].len;
        double *s = malloc((size_t)total * sizeof(double));
        int off = 0;
        for (int q = a; q < z; q++) {
            int nn = snd[q].len / nfx;
            for (int k = 0; k < nfx; k++) get_edge(&blocks[snd[q].li], snd[q].face, k, s + off + (size_t)k * nn, nn);
            off += snd[q].len;
        }
        int tag = g_halo_aggregate ? tag_base : tag_base + 1 + snd[a].key;
        int mode = halo_mode(d, snd[a].peer);
        if (mode == HALO_RAW) {
            MPI_Isend(s, total, MPI_DOUBLE, snd[a].peer, tag, MPI_COMM_WORLD, &hx->req[hx->nreq]);
            sent += (double)total * sizeof(double);
        } else {                                       /* compressed (D-068) */
            int nrun = (z - a) * nfx;
            int *lens = malloc((size_t)nrun * sizeof(int));
            for (int q = a, k = 0; q < z; q++)
                for (int f = 0; f < nfx; f++) lens[k++] = snd[q].len / nfx;
            size_t nbytes = halo_bytes(mode, nrun, total);
            unsigned char *raw = malloc(nbytes);
            halo_encode(mode, s, total, lens, nrun, raw);
            free(lens);
            MPI_Isend(raw, (int)nbytes, MPI_BYTE, snd[a].peer, tag, MPI_COMM_WORLD, &hx->req[hx->nreq]);
            hx->raw[hx->nreq] = raw;
            sent += (double)nbytes;
            g_halo_raw_bytes += (double)total * sizeof(double);
        }
        g_halo_messages++;
        hx->buf[hx->nreq++] = s;
        a = z;
    }
    free(snd); free(rcv);

    /* Same-rank neighbours: copy directly while messages are in flight. */
    for (int i = 0; i < max_blocks; i++) {
        Block *b = &blocks[i];
        if (!b->active) continue;
        for (int face = 0; face < 4; face++) {
            int nid = neighbour_id(d, b, face);
            if (nid < 0 || d->owner[nid] != d->rank) continue;
            int li = local_index_of(blocks, max_blocks, nid);
            if (li < 0) continue;
            double *tmp = malloc((size_t)b->n * sizeof(double));
            for (int k = 0; k < nfx; k++) {
                get_edge(&blocks[li], OPPOSITE[face], k, tmp, b->n);
                set_ghost(b, face, k, tmp);
            }
            free(tmp);
        }
    }
    return sent;
}

void domain_exchange_progress(HaloExchange *hx) {
    int done = 0;
    if (hx->nreq > 0) MPI_Testall(hx->nreq, hx->req, &done, MPI_STATUSES_IGNORE);
}

void domain_exchange_end(Domain *d, Block *blocks, int max_blocks, HaloExchange *hx) {
    MPI_Waitall(hx->nreq, hx->req, MPI_STATUSES_IGNORE);
    for (int m = 0; m < hx->nrq; m++) {               /* compressed receives (D-068) */
        int a = hx->rq_a[m], z = hx->rq_z[m], nrun = (z - a) * hx->nfx, total = 0;
        int *lens = malloc((size_t)nrun * sizeof(int));
        for (int q = a, k = 0; q < z; q++) {
            total += hx->seg_len[q];
            for (int f = 0; f < hx->nfx; f++) lens[k++] = hx->seg_len[q] / hx->nfx;
        }
        const unsigned char *raw = NULL;
        for (int q = 0; q < hx->nreq; q++) if (hx->buf[q] == hx->rq_dst[m]) { raw = hx->raw[q]; break; }
        int mode = g_halo_compress;
        double *re = malloc((size_t)(nrun + 1) * sizeof(double));
        if (raw) {
            halo_decode(mode, raw, total, lens, nrun, hx->rq_dst[m], re);
            for (int q = a, k = 0; q < z; q++)                    /* run k -> segment q's block */
                for (int f = 0; f < hx->nfx; f++, k++) {
                    Block *gb = &blocks[hx->seg_li[q]];
                    if (re[k] > gb->ghost_err) gb->ghost_err = re[k];
                }
        }
        free(re);
        free(lens);
    }
    for (int q = 0; q < hx->nseg; q++) {
        Block *b = &blocks[hx->seg_li[q]];
        for (int k = 0; k < hx->nfx; k++) set_ghost(b, hx->seg_face[q], k, hx->seg_dst[q] + (size_t)k * b->n);
    }
    for (int i = 0; i < max_blocks; i++) if (blocks[i].active) domain_apply_bc(d, &blocks[i], hx->nfx);
    for (int q = 0; q < hx->nreq; q++) { free(hx->buf[q]); free(hx->raw[q]); }
    free(hx->req); free(hx->buf); free(hx->seg_li); free(hx->seg_face); free(hx->seg_len); free(hx->seg_dst);
    free(hx->raw); free(hx->rq_a); free(hx->rq_z); free(hx->rq_dst);
    memset(hx, 0, sizeof(*hx));
}

double domain_exchange(Domain *d, Block *blocks, int max_blocks, int nfx, int stage) {
    HaloExchange hx;
    double sent = domain_exchange_begin(d, blocks, max_blocks, nfx, stage, &hx);
    domain_exchange_end(d, blocks, max_blocks, &hx);
    return sent;
}
