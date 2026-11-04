#ifndef DOMAIN_H
#define DOMAIN_H

/*
 * Block-structured AMR domain on the unit square, distributed over MPI ranks.
 *
 * The global domain [0,1]^2 is split into an M x M grid of blocks. Each block
 * holds nf cell-centred fields at its own resolution n x n (n = base * 2^level,
 * halved while the block is in approximate mode) plus one ghost layer.
 * Neighbouring blocks exchange ghost cells every solver stage (halo exchange,
 * non-blocking MPI between ranks, resampled between resolutions). Block
 * ownership and resolution of every block are replicated on all ranks
 * (domain_sync_tables) so any rank can address any neighbour.
 */

#include <mpi.h>

#define MAX_LOCAL_BLOCKS 192   /* D-081: 48x48 blocks at 8/node with speed placement (was 96) */
#define MAX_FIELDS       3

enum Workload { WORKLOAD_HEAT, WORKLOAD_NAVIER, WORKLOAD_ADVDIFF };   /* ADVDIFF: D-072 */
/* Approximation kinds (D-060): one level coarser, or the same cells in FP32. */
enum ApproxKind { APPROX_COARSE = 0, APPROX_FP32 = 1 };

typedef struct {
    int    active;
    int    id, bx, by;        /* global block id = by*M + bx            */
    int    level;             /* requested refinement level (0..LMAX)   */
    int    approx;            /* 1: approximated, see approx_kind       */
    int    approx_kind;       /* APPROX_COARSE or APPROX_FP32 (D-060)   */
    int    n;                 /* current cells per side                 */
    int    nf;                /* fields: heat 1 (T), navier 3 (u,v,p)   */
    int    locked_until;      /* no re-migration before this step       */
    double cost_ema;          /* measured compute seconds per step      */
    double *f;                /* nf * (n+2)^2, field-major, row-major   */
    double *shadow;           /* full-resolution shadow (error sampling)*/
    int    shadow_n;
    int    err_measured;      /* approx block: shadow error sampled yet */
    double err_last;          /* latest measured approximation error    */
    double err_acc;           /* error accumulated while coarse (D-046)  */
    double cost_var;          /* EMA variance of the measured step time  */
    int    approx_ban_until;  /* error limit hit: no approx before this */
    double *fine0;            /* fine data saved when approximated (D-038) */
    int    fine0_n;
    float  *f32;              /* FP32 working copy (approx_kind FP32)   */
    double cost_full;         /* FP64 full-resolution cost when approximated (D-063) */
    double shadow_t;          /* shadow + probe time of this block this step         */
    double err_probe;         /* measured coarse error of an FP32 block, < 0: none   */
    double amr_t, amr_ema;    /* AMR indicator time of this block (last step, EMA)    */
    double bound_pending;     /* FP32 roundings of the data this step, in u32 x M (D-065) */
    int    solve_fp32;        /* computed in FP32 in this step's solve (D-065)        */
    int    solve_n;           /* cells per side in this step's solve (D-065)          */
    double bound_m;           /* max |field| of the block at the step start (D-065)   */
    double bound_m_next;      /* max |field| seen by the AMR pass, for the next step  */
    int    bound_m_ok;        /* bound_m_next valid (unset: event, coarse, new block) */
    double ghost_err;         /* largest error of a compressed ghost value received
                                 this step, from the actual run ranges (D-073)       */
    double diag_kt, diag_cells;          /* SLHLB_DENORM_SAMPLE: kernel s, cell updates */
    double diag_dn_int, diag_dn_gh;      /* largest sampled denormal count: interior, ghosts */
} Block;

typedef struct {
    int M;                    /* blocks per side                         */
    int nb;                   /* M*M                                      */
    int base_n;               /* cells per side at level 0               */
    int lmax;                 /* maximum refinement level                */
    enum Workload workload;
    int nf;
    int rank, size;
    int *owner;               /* [nb] owning rank                        */
    int *res;                 /* [nb] current n of each block            */
} Domain;

/* Field access: field k, cell (i,j), i = x index, j = y index, 0..n+1 */
#define FSTRIDE(n) ((n) + 2)
#define FAT(b, k, i, j) ((b)->f[(size_t)(k) * FSTRIDE((b)->n) * FSTRIDE((b)->n) + (size_t)(j) * FSTRIDE((b)->n) + (i)])

static inline double block_h(const Domain *d) { return 1.0 / d->M; }
static inline double cell_dx(const Domain *d, int n) { return 1.0 / ((double)d->M * n); }
static inline int block_req_n(const Domain *d, const Block *b) { return d->base_n << b->level; }

int  domain_init(Domain *d, int M, int base_n, int lmax, enum Workload w, int rank, int size);
void domain_free(Domain *d);
/* Hilbert-curve partition of the block grid; fills local blocks of this rank. */
int  domain_create_blocks(Domain *d, Block *blocks, int max_blocks);
/* Same, with rank r's share of the curve proportional to weight[r] (D-067;
   NULL = equal shares); every rank gets at least one block. All ranks must
   pass the same weights. */
int  domain_create_blocks_w(Domain *d, Block *blocks, int max_blocks, const double *weight);
void block_free(Block *b);
int  block_alloc(Block *b, int n, int nf);
/* Change resolution: prolong (conservative linear, minmod slopes; ghosts
   must be current) or restrict (average). Both conserve block averages. */
int  block_resize(Block *b, int new_n);
/* Prolong the interior of one n x n field (stride n+2, ghosts read) by r into
   dst (stride n*r+2). linear = 0: piecewise constant; 1: conservative linear
   with minmod slopes (children average exactly to the parent). */
void prolong_field(const double *src, int n, double *dst, int r, int linear);
/* Apply the requested level and approx flag to the block's data: coarse
   approximation halves n; FP32 approximation keeps n and creates f32, any
   other state writes f32 back into f and frees it. */
int  block_apply_resolution(const Domain *d, Block *b);
/* FP32 working copy (D-060): on = 1 creates f32 from f, on = 0 copies its
   interior back into f and frees it. block_sync64 copies the interior of f32
   into f (call before reading f's interior); block_sync32 the reverse. */
int  block_set_fp32(Block *b, int on);
void block_sync64(Block *b);
void block_sync32(Block *b);
int  block_hilbert_key(const Domain *d, const Block *b);
/* Replicate owner and resolution of every block (one MPI_Allreduce). If
   flag is not NULL, *flag is max-reduced in the same call (D-050). */
void domain_sync_tables(Domain *d, const Block *blocks, int max_blocks, int *flag);
/* Halo exchange of the first nfx fields of every local block, then the
   physical boundary conditions. stage selects a distinct MPI tag range.
   Returns the bytes this rank sent to other ranks. */
double domain_exchange(Domain *d, Block *blocks, int max_blocks, int nfx, int stage);

/* Split halo exchange (D-050). begin posts one aggregated message per
   neighbour rank (all faces towards that rank, ordered by the receiving
   block's id and face on both sides) and copies same-rank faces; the caller
   may compute cells that need no ghost values; end waits, fills the ghosts
   and applies the physical boundary conditions. g_halo_aggregate = 0 posts
   one message per face instead (pre-D-050 behaviour, for comparison). */
typedef struct {
    int nreq, nseg, nfx;
    MPI_Request *req;
    double **buf;                 /* send and receive buffers               */
    unsigned char **raw;          /* compressed receive buffers (D-068)     */
    int *rq_a, *rq_z, nrq;        /* compressed receives: segments a..z-1   */
    double **rq_dst;
    int *seg_li, *seg_face, *seg_len;
    double **seg_dst;             /* receive position of each segment       */
} HaloExchange;
extern int g_halo_aggregate;
extern long g_halo_messages;
/* Error-bounded halo compression of messages to ranks on another node
   (D-068): 0 off, 1 FP32 (error <= 2^-24 |v| + 1e-30), 2 q16 (per face and
   field min, max and 16-bit steps; error <= (max - min) / 131070 + 1e-280;
   tiny values go out as exact zeros, see domain.c). g_halo_node[r]
   = node of rank r (set by the simulator). */
enum { HALO_RAW = 0, HALO_FP32 = 1, HALO_Q16 = 2 };
extern int g_halo_compress;
extern const int *g_halo_node;
extern int g_halo_all;                  /* test hook: compress intra-node messages too */
extern int g_halo_nosnap;               /* diagnosis: no zero snap of tiny values */
extern double g_halo_comp_errmax;       /* largest compression error sent   */
extern double g_halo_raw_bytes;         /* bytes the compressed messages would have had */
double domain_exchange_begin(Domain *d, Block *blocks, int max_blocks, int nfx, int stage, HaloExchange *hx);
void   domain_exchange_end(Domain *d, Block *blocks, int max_blocks, HaloExchange *hx);
/* Drive MPI progress of a posted exchange (MPI_Testall); call between blocks
   while computing interiors: messages above the eager limit only advance
   inside MPI calls. */
void   domain_exchange_progress(HaloExchange *hx);
/* Fill physical-wall ghosts (heat: zero flux; navier: no-slip, lid u=1). */
void domain_apply_bc(const Domain *d, Block *b, int nfx);
/* Bytes moved when this block migrates. */
double block_payload_bytes(const Block *b);
int  local_index_of(const Block *blocks, int max_blocks, int id);

#endif
