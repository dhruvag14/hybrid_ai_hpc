/**
 * slhlb_sim.c — Self-Learning Hybrid Load Balancing (SL-HLB) on a real
 * block-structured AMR solver, bare-metal MPI cluster build.
 *
 * Everything reported is measured on the hardware (see DECISION_LOG D-029..D-034):
 *   - real PDEs on one global domain: heat equation (FTCS) or the
 *     lid-driven cavity at Re = 100 (artificial compressibility), with halo
 *     exchange between neighbouring blocks every stage;
 *   - AMR from measured gradients; "approximate" = compute a block one level
 *     coarser, or in FP32 (--approx-kind fp32, D-060); its error is measured
 *     with full-resolution FP64 shadow steps;
 *   - balancing on measured per-block compute time;
 *   - network latency/bandwidth measured at start-up;
 *   - energy from Intel RAPL every step; carbon = measured energy x a real
 *     recorded grid-intensity trace.
 * Validation modes: --validate ghia (Ghia et al. 1982) and --validate heat
 * (exact Gaussian solution).
 */
#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#if defined(__SSE__) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

#include "domain.h"
#include "solvers.h"
#include "energy.h"
#include "balancers.h"
#include "zoltan_wrapper.h"
#include "ai_engine.h"
#include "calib.h"
#include "select.h"

#define WARMUP_STEPS        3      /* excluded from timing and counters        */
#define STEPS_PER_CYCLE     2      /* solver sub-steps per balancing cycle     */
#define INJECT_INTERVAL     8      /* perturbation event every N steps          */
#define SHADOW_INTERVAL     4      /* approx-error shadow sample every N steps  */
#define SHADOW_INTERVAL_FP32 16    /* FP32 blocks: error ~1e-7 and steady (D-060) */
#define LOCK_STEPS          3      /* a migrated block stays put this long      */
#define IMBALANCE_THRESH    0.10   /* base threshold, scaled down at high ranks */
#define HIGH_RANK_THRESH    6
#define MIGRATION_HORIZON   10     /* steps over which a migration must pay off */
#define APPROX_COST_RATIO   0.25   /* coarsened block: 1/4 of the cells          */
#define FP32_COST_RATIO     0.55   /* FP32 block: 1.8-1.9x faster on the i9-12900 P-cores (D-059) */
#define APPROX_BAN_STEPS    16     /* block over the error limit: no approx this long */
#define TAG_MIG_READY       98
#define TAG_MIG_DATA        99
#define RL_MODEL_PATH       "ai_models/rl_agent.onnx"
#define CALIB_STATE_PATH    "ai_models/calib_state.txt"
#define SELECT_STATE_PATH   "ai_models/select_state.txt"
#define DEFAULT_TRACE       "data/carbon_trace_uk.csv"

enum Balancer {BALANCER_PROPOSED, BALANCER_BASELINE, BALANCER_DIFFUSION, BALANCER_GREEDY, BALANCER_ZOLTAN, BALANCER_HYBRID_AI};
static const char *balancer_names[] = {"proposed", "baseline", "diffusion", "greedy", "zoltan", "hybrid-ai"};
static const char *workload_names[] = {"heat", "navier", "advdiff"};

static int g_verbose = 0;

/* Ablation variants of the proposed engine (D-045): which component is off. */
enum Ablation {ABL_NONE, ABL_MIGONLY, ABL_APXONLY, ABL_NOGUARD, ABL_NOCARBON, ABL_OLDCARBON};
static const char *ablation_names[] = {"none", "migonly", "apxonly", "noguard", "nocarbon", "oldcarbon"};
#define N_ABLATIONS 6

/* Noise gate (D-049, revised D-053): every block keeps an EMA variance of its
   measured step time around its EMA mean (timing noise only: a block's cost
   does not change when it moves); a rank's noise variance is the sum over its
   blocks. An action must predict a gain above g_noise_k standard deviations.
   (The first version used the variance of each rank's total load, which our
   own moves and AMR inflate, so the gate blocked almost every plan.) */
#define COST_VAR_BETA 0.25
static double *g_load_var = NULL;
static double g_noise_k = 2.0;
/* Sequential noise test (D-054): decisions use EMA block costs (weight 0.5 on
   the newest sample), whose variance is beta/(2-beta) = 1/3 of one sample's,
   and an imbalance on the same hot rank for n consecutive cycles shrinks the
   uncertainty of its mean by sqrt(n). Threshold = K sqrt(var_ema / n). */
#define EMA_VAR_FACTOR (1.0 / 3.0)
static int g_hot_prev = -1, g_persist = 0;
static long g_gated = 0;              /* decisions where the gate blocked every move (rank 0) */

/* Carbon-aware accuracy budget (D-048): per-block error budget factor and
   alpha window from the grid's carbon intensity (clean ... dirty). */
#define BUDGET_FACTOR_CLEAN 0.5
#define BUDGET_FACTOR_DIRTY 2.0
/* Current budget (error budget x carbon factor); a block may be approximated
   only while its accumulated error is below it, so headroom returns when the
   grid gets dirtier (no permanent ban). 0 = no budget. */
static double g_budget_now = 0.0;
static int g_ablation = ABL_NONE;
/* Kind of approximation the approximation action applies (D-060). */
static int g_approx_kind = APPROX_FP32;      /* default since D-065 (was coarse) */
static const char *approx_kind_names[] = {"coarse", "fp32", "auto"};
#define APPROX_AUTO 2              /* --approx-kind auto: ratio-greedy over both kinds (D-062) */
static double approx_ratio(int kind) { return kind == APPROX_FP32 ? FP32_COST_RATIO : APPROX_COST_RATIO; }

/* Expected per-step error of each kind (D-062): mean of every rank's shadow
   samples of that kind so far (fused allgather, identical on all ranks), or
   the prior below until a kind has samples. */
#define ERR_PRIOR_FP32      1e-7
static double g_err_kind[2] = {0.0, ERR_PRIOR_FP32};
/* Free blocks on each rank (not approximated, may be): with auto the
   predicted saving of the hot rank's next approximation is FP32's while it
   has one, else the FP32 -> coarse upgrade's. */
static double *g_free_blocks = NULL;
/* Effective cost ratios including the shadow samples that check the error: a
   coarse block pays one full-resolution step every SHADOW_INTERVAL steps, an
   FP32 block one FP64 step every SHADOW_INTERVAL_FP32 steps (D-062). */
#define EFF_RATIO_COARSE (APPROX_COST_RATIO + 1.0 / SHADOW_INTERVAL)
#define EFF_RATIO_FP32   (FP32_COST_RATIO + 1.0 / SHADOW_INTERVAL_FP32)
/* Measured effective ratios (D-063): mean over all ranks' approximated
   block-steps of (kernel + shadow/probe time) / FP64 full cost; the
   constants above until a kind has EFF_MIN_SAMPLES samples. */
#define EFF_MIN_SAMPLES 8
static double g_eff[2] = {EFF_RATIO_COARSE, EFF_RATIO_FP32};
static int g_steps_left = 0;       /* steps until the end of the run (FP32 reserve, D-063) */
/* Knob epochs (D-064): with --approx-kind auto the run is cut into epochs of
   KNOB_EPOCH steps (= INJECT_INTERVAL, one perturbation each); every epoch
   uses one knob for all approximated blocks -- FP32, or coarse wherever the
   block's budget allows (the rest FP32). Score: rank 0's measured step time
   per full-resolution-equivalent cell update (everything the step costs:
   memory contention, halos, AMR, checks), the first KNOB_SKIP steps of an
   epoch left out while blocks convert. Epochs 0-3 alternate FP32 / coarse;
   then the knob with the lower mean score, the other one every
   KNOB_RECHECK-th epoch. Inputs are identical on all ranks (fused allgather),
   so every rank switches at the same step. Block-level ratios (g_eff) are
   kept as metrics only: they do not track step time on these nodes (D-063). */
#define KNOB_EPOCH   8
#define KNOB_SKIP    2
#define KNOB_RECHECK 3
static int g_knob = APPROX_FP32;
static double g_knob_sum[2], g_ep_sum = 0.0;
static int g_knob_n[2], g_ep_n = 0, g_ep_index = 0;
static int next_knob(int ep) {
    if (ep < 4) return (ep % 2 == 0) ? APPROX_FP32 : APPROX_COARSE;
    double f = g_knob_n[APPROX_FP32] ? g_knob_sum[APPROX_FP32] / g_knob_n[APPROX_FP32] : 1e30;
    double c = g_knob_n[APPROX_COARSE] ? g_knob_sum[APPROX_COARSE] / g_knob_n[APPROX_COARSE] : 1e30;
    int best = (c < f) ? APPROX_COARSE : APPROX_FP32;
    return (ep % KNOB_RECHECK == 0) ? 1 - best : best;
}
/* Predicted cost ratio of the hot rank's next approximation in the current
   knob (plan valuation, replicated); 1 = nothing left to approximate. */
static double auto_ratio(int hot) {
    int free_b = g_free_blocks && g_free_blocks[hot] > 0.0;
    if (g_knob == APPROX_FP32) return free_b ? EFF_RATIO_FP32 : 1.0;
    return free_b ? EFF_RATIO_COARSE : EFF_RATIO_COARSE / EFF_RATIO_FP32;
}

/* Strategies the engines choose between every cycle (D-053). */
enum { STRAT_GREEDY = 0, STRAT_DIFFUSION = 1, STRAT_SINGLE = 2, STRAT_APPROX = 3, STRAT_NONE = 4, N_STRAT = 5 };
static const char *strat_names[N_STRAT] = {"GREEDY", "DIFFUSION", "SINGLE", "APPROX", "NONE"};

/* ======================================================= network probe */
static double g_net_lat = 1.0e-4, g_net_bw = 1.17e7, g_intra_lat = 5.0e-6, g_intra_bw = 1.17e7;
static int *node_of = NULL, num_nodes = 1;
static double *lat_matrix = NULL;

static double pingpong(int a, int b, int rank, int bytes, int iters) {
    if (rank != a && rank != b) return 0.0;
    char *buf = calloc((size_t)(bytes > 0 ? bytes : 1), 1);
    int peer = (rank == a) ? b : a;
    double t = 0.0;
    for (int i = -2; i < iters; i++) {        /* two untimed warm-up rounds */
        if (i == 0 && rank == a) t = MPI_Wtime();
        if (rank == a) {
            MPI_Send(buf, bytes, MPI_BYTE, peer, 7, MPI_COMM_WORLD);
            MPI_Recv(buf, bytes, MPI_BYTE, peer, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } else {
            MPI_Recv(buf, bytes, MPI_BYTE, peer, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Send(buf, bytes, MPI_BYTE, peer, 7, MPI_COMM_WORLD);
        }
    }
    free(buf);
    return (rank == a) ? (MPI_Wtime() - t) / (2.0 * iters) : 0.0;
}

/* Node identity, measured latency/bandwidth, node-aware latency matrix. */
static void init_topology(int size, int rank, MPI_Comm node_comm) {
    int leader = rank;
    MPI_Bcast(&leader, 1, MPI_INT, 0, node_comm);
    node_of = malloc(size * sizeof(int));
    g_halo_node = node_of;                         /* halo compression between nodes (D-068) */
    MPI_Allgather(&leader, 1, MPI_INT, node_of, 1, MPI_INT, MPI_COMM_WORLD);
    num_nodes = 0;
    for (int r = 0; r < size; r++) if (node_of[r] == r) num_nodes++;
    int remote = -1, local = -1;
    for (int r = 1; r < size; r++) {
        if (node_of[r] != node_of[0] && remote < 0) remote = r;
        if (node_of[r] == node_of[0] && local < 0) local = r;
    }
    double probe[3] = {g_net_lat, g_net_bw, g_intra_lat};
    int big = 128 * 128 * (int)sizeof(double);
    int peer = (remote >= 0) ? remote : local;
    if (peer >= 0) {
        double t_small = pingpong(0, peer, rank, 8, 50);
        double t_big = pingpong(0, peer, rank, big, 10);
        if (rank == 0) { probe[0] = t_small; if (t_big > t_small) probe[1] = big / (t_big - t_small); }
    }
    if (remote >= 0 && local >= 0) { double t = pingpong(0, local, rank, 8, 50); if (rank == 0) probe[2] = t; }
    else if (rank == 0) probe[2] = probe[0];
    MPI_Bcast(probe, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    g_net_lat = probe[0]; g_net_bw = probe[1]; g_intra_lat = probe[2];

    /* Intra-node bandwidth (D-040): first pair of ranks sharing a node (the
       same pair on every rank, from node_of). Without such a pair no move can
       stay inside a node, and the network value is kept. */
    g_intra_bw = g_net_bw;                         /* single node: the probe above was intra */
    if (remote >= 0) {
        int a = -1, b = -1;
        for (int i = 0; i < size && a < 0; i++)
            for (int j = i + 1; j < size; j++)
                if (node_of[i] == node_of[j]) { a = i; b = j; break; }
        if (a >= 0) {
            double ts = pingpong(a, b, rank, 8, 50), tb = pingpong(a, b, rank, big, 10), bw = g_net_bw;
            if (rank == a && tb > ts) bw = big / (tb - ts);
            MPI_Bcast(&bw, 1, MPI_DOUBLE, a, MPI_COMM_WORLD);
            g_intra_bw = bw;
        }
    }
    double intra_ratio = (remote >= 0 && g_net_lat > 0.0) ? g_intra_lat / g_net_lat : 1.0;
    lat_matrix = malloc((size_t)size * size * sizeof(double));
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            lat_matrix[i * size + j] = (i == j) ? 0.0 : (node_of[i] == node_of[j] ? intra_ratio : 1.0);
    if (rank == 0) {
        printf("  [topology] nodes=%d  %s lat=%.1f us  bw=%.1f MB/s  intra-node lat=%.1f us  bw=%.1f MB/s\n",
               num_nodes, remote >= 0 ? "inter-node" : "intra-node", g_net_lat * 1e6, g_net_bw / 1e6, g_intra_lat * 1e6, g_intra_bw / 1e6);
        fflush(stdout);
    }
}

/* ===================================================== performance state */
typedef struct {
    double alpha, alpha_min, alpha_max;
    int    alpha_locked;
    double err_est;                 /* EMA of measured approximation error   */
    double err_limit;
    double t_prev;
    int    state, state_changes, carbon_thrift_steps;
    double carbon_intensity;
    int    carbon_band;             /* 0 clean (< p25), 1 mid, 2 dirty (> p75)   */
    double budget_factor;           /* error-budget multiplier (D-048)            */
    int    carbon_budget;           /* 1: carbon-aware budget active this step    */
    double budget_factor_sum; int budget_factor_n;
    double apx_band[3];             /* approximate block-steps per carbon band    */
    double band_steps[3];           /* steps per carbon band                      */
    long   carbon_held;             /* approximations held back on a clean grid   */
    /* measured counters (reset at warm-up) */
    double compute_time, comm_time, shadow_time, cell_updates, halo_bytes, total_bytes;
    int    migrations, approximations;
    int    approx_refused, approx_reverts;   /* hard error limit (D-036)         */
    int    budget_restores;                  /* error budget spent (D-046)       */
    double err_over_limit;                   /* error samples above the limit    */
    double approx_block_steps;
    double err_sum, err_max; int err_samples;
    double err_k_sum[2], err_k_n[2];          /* per kind, whole run (D-062)       */
    double apx_kind_steps[2];                 /* approximate block-steps per kind  */
    int    apx_kind_count[3];                 /* approximations: coarse, fp32, fp32->coarse */
    double eff_k_sum[2], eff_k_n[2];          /* measured effective cost ratio per kind (D-063) */
    long   probes;                            /* coarse probes of FP32 blocks */
    int    demotions;                         /* auto: coarse -> FP32 when its share is spent */
    int    knob_conversions;                  /* blocks converted at knob epoch changes (D-064) */
    long   cfid_conversions;                  /* blocks converted by carbon-elastic fidelity (D-066) */
    double e_band[3];                         /* measured energy (J) per carbon band (D-066) */
    double ns_residual_sum, ns_residual_cells;
    long   act_mig, act_apx, act_none, act_mig_local;
    long   strat[N_STRAT];          /* strategy chosen per decision (D-053)        */
    long   rl_guided;               /* RL decisions replaced by the analytic one   */
    double mig_step;                /* this rank's move time in the current step   */
    int    onnx_reloads, online_train_triggers;
    long   deferred;                /* actions held back by hysteresis (D-043) */
} PerfState;

/* ===================================================== feedback & carbon */
static void tune_alpha(PerfState *ps, double delta) {
    if (ps->alpha_locked) return;
    double a = ps->alpha;
    if (ps->err_est >= 0.8 * ps->err_limit) a -= 0.20;   /* measured-error guard */
    else if (delta > 0.0) a += 0.15;                     /* cycle got slower      */
    else a -= 0.10;
    if (a < ps->alpha_min) a = ps->alpha_min;
    if (a > ps->alpha_max) a = ps->alpha_max;
    ps->alpha = a;
}

/* Governor on the REAL trace: thresholds are the trace's quartiles. */
static void apply_carbon_policy(PerfState *ps, const CarbonTrace *tr, double ci, int proposed) {
    ps->carbon_intensity = ci;
    ps->carbon_band = (ci > tr->p75) ? 2 : (ci < tr->p25 ? 0 : 1);
    ps->budget_factor = 1.0;
    ps->carbon_budget = 0;
    if (!proposed || g_ablation == ABL_NOCARBON) return;
    int prev = ps->state, locked = ps->alpha_locked;
    if (g_ablation != ABL_OLDCARBON) {
        /* D-048: spend accuracy when energy is carbon-expensive. Dirty grid:
           larger error budget and a higher alpha (approximation weighted up);
           clean grid: smaller budget, alpha capped (compute at full resolution). */
        double t = (ci - tr->p25) / (tr->p75 - tr->p25 > 0 ? tr->p75 - tr->p25 : 1.0);
        if (t < 0.0) t = 0.0;
        if (t > 1.0) t = 1.0;
        ps->budget_factor = BUDGET_FACTOR_CLEAN + (BUDGET_FACTOR_DIRTY - BUDGET_FACTOR_CLEAN) * t;
        ps->carbon_budget = 1;
        if (!locked) {
            ps->alpha_min = 1.0 + 1.0 * t;
            ps->alpha_max = 1.5 + 2.0 * t;
            if (ps->alpha < ps->alpha_min) ps->alpha = ps->alpha_min;
            if (ps->alpha > ps->alpha_max) ps->alpha = ps->alpha_max;
        }
        ps->state = ps->carbon_band;
        if (ps->carbon_band == 2) ps->carbon_thrift_steps++;
        if (ps->state != prev) ps->state_changes++;
        return;
    }
    /* Pre-D-048 governor (ablation "oldcarbon"): caps alpha when the grid is dirty. */
    if (ci > tr->p75) {
        if (!locked) { ps->alpha_max = 2.0; if (ps->alpha < 1.5) ps->alpha = 1.5; }
        ps->carbon_thrift_steps++;
        ps->state = 2;
    } else if (ci < tr->p25) {
        if (!locked) ps->alpha_max = 3.5;
        ps->state = (ps->approximations > 0) ? 1 : 0;
    } else {
        double t = (ci - tr->p25) / (tr->p75 - tr->p25 > 0 ? tr->p75 - tr->p25 : 1.0);
        if (!locked) ps->alpha_max = 3.5 - 1.5 * t;
        ps->state = 1;
    }
    if (ps->state != prev) ps->state_changes++;
}

/* ============================================================ migration */
static int find_free_slot(Block *blocks) {
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (!blocks[i].active) return i;
    return -1;
}

/*
 * Two-phase handshake between exactly two ranks (deadlock-free; D-003):
 *   dest -> src : READY (1 if a free slot exists)
 *   src  -> dest: header (or -1 sentinel if cancelled), then the block data.
 * Ranks not named return immediately. Returns 1 on the rank that sent.
 */
static int migrate_block(Block *blocks, int src, int dest, int idx, int step, PerfState *ps, int rank) {
    if (src < 0 || dest < 0 || src == dest) return 0;
    if (rank != src && rank != dest) return 0;
    double t0 = MPI_Wtime(), t_move = -1.0;       /* t_move: after the handshake (D-058) */
    int moved = 0;
    if (rank == dest) {
        int slot = find_free_slot(blocks);
        int ready = (slot != -1);
        MPI_Send(&ready, 1, MPI_INT, src, TAG_MIG_READY, MPI_COMM_WORLD);
        if (ready) {
            int hdr[9];
            MPI_Recv(hdr, 9, MPI_INT, src, TAG_MIG_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            t_move = MPI_Wtime();
            if (hdr[0] >= 0) {
                Block *b = &blocks[slot];
                memset(b, 0, sizeof(*b));
                b->id = hdr[0]; b->bx = hdr[1]; b->by = hdr[2]; b->level = hdr[3]; b->approx = hdr[4];
                b->approx_ban_until = hdr[7]; b->approx_kind = hdr[8];
                block_alloc(b, hdr[5], hdr[6]);
                size_t cnt = (size_t)b->nf * FSTRIDE(b->n) * FSTRIDE(b->n);
                MPI_Recv(b->f, (int)cnt, MPI_DOUBLE, src, TAG_MIG_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                double tail[7];
                MPI_Recv(tail, 7, MPI_DOUBLE, src, TAG_MIG_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                b->cost_ema = tail[0]; b->err_acc = tail[1]; b->cost_var = tail[2]; b->cost_full = tail[3]; b->err_probe = tail[4];
                b->bound_m_next = tail[5]; b->bound_m_ok = (int)tail[6];
                if (b->approx && b->approx_kind == APPROX_FP32) block_set_fp32(b, 1);   /* D-060 */
                b->locked_until = step + LOCK_STEPS;
                b->active = 1;
            }
        }
    } else {
        int ready = 0;
        MPI_Recv(&ready, 1, MPI_INT, dest, TAG_MIG_READY, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        t_move = MPI_Wtime();
        Block *b = (idx >= 0 && idx < MAX_LOCAL_BLOCKS && blocks[idx].active) ? &blocks[idx] : NULL;
        if (ready) {
            if (!b || b->locked_until > step) {
                int sig[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
                MPI_Send(sig, 9, MPI_INT, dest, TAG_MIG_DATA, MPI_COMM_WORLD);
            } else {
                int hdr[9] = {b->id, b->bx, b->by, b->level, b->approx, b->n, b->nf, b->approx_ban_until, b->approx_kind};
                size_t cnt = (size_t)b->nf * FSTRIDE(b->n) * FSTRIDE(b->n);
                block_sync64(b);                                   /* FP32 block: send its current data */
                MPI_Send(hdr, 9, MPI_INT, dest, TAG_MIG_DATA, MPI_COMM_WORLD);
                MPI_Send(b->f, (int)cnt, MPI_DOUBLE, dest, TAG_MIG_DATA, MPI_COMM_WORLD);
                double tail[7] = {b->cost_ema, b->err_acc, b->cost_var, b->cost_full, b->err_probe,
                                  b->bound_m_next, (double)b->bound_m_ok};
                MPI_Send(tail, 7, MPI_DOUBLE, dest, TAG_MIG_DATA, MPI_COMM_WORLD);
                ps->total_bytes += (double)cnt * sizeof(double) + sizeof(hdr) + sizeof(tail);
                block_free(b);
                ps->migrations++;
                moved = 1;
            }
        }
    }
    ps->comm_time += MPI_Wtime() - t0;
    if (t_move > 0.0) ps->mig_step += MPI_Wtime() - t_move;   /* transfer only, no waiting for the partner */
    return moved;
}

/* Most expensive movable block (measured cost). */
static int pick_costliest(Block *blocks, int step, int need_not_approx) {
    int best = -1;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active || b->locked_until > step) continue;
        if (need_not_approx && (b->approx || b->approx_ban_until > step)) continue;
        if (need_not_approx && g_budget_now > 0.0 && b->err_acc >= g_budget_now) continue;   /* D-046/D-048 */
        if (best < 0 || b->cost_ema > blocks[best].cost_ema) best = i;
    }
    return best;
}

/* Coarse block back to FP32 at full resolution (D-063). */
static void demote_to_fp32(const Domain *d, Block *b) {
    b->approx_kind = APPROX_FP32; b->err_measured = 0;
    b->err_probe = -1.0;                                /* re-upgrade only on a fresh probe */
    block_apply_resolution(d, b);                       /* prolong, then FP32 copy */
    b->cost_ema *= FP32_COST_RATIO / APPROX_COST_RATIO; /* until re-measured */
}

/* Coarsen block b (full FP64 or FP32) with the exact first-step reference. */
static void make_coarse(const Domain *d, Block *b) {
    double before = b->approx ? approx_ratio(b->approx_kind) : 1.0;
    block_sync64(b);
    size_t cnt = (size_t)b->nf * FSTRIDE(b->n) * FSTRIDE(b->n);
    free(b->fine0);
    b->fine0 = malloc(cnt * sizeof(double));
    if (b->fine0) { memcpy(b->fine0, b->f, cnt * sizeof(double)); b->fine0_n = b->n; }
    if (!b->approx) { b->cost_full = b->cost_ema + b->amr_ema; b->err_probe = -1.0; }
    b->approx = 1; b->approx_kind = APPROX_COARSE; b->err_measured = 0;
    block_apply_resolution(d, b);
    b->cost_ema *= APPROX_COST_RATIO / before;          /* until re-measured */
}

/* May block b spend one more coarse step (D-063 budget room and FP32 reserve)? */
static int coarse_fits(const Domain *d, const Block *b) {
    if ((block_req_n(d, b) / 2) < 4) return 0;
    double e32 = g_err_kind[APPROX_FP32] > 1e-12 ? g_err_kind[APPROX_FP32] : 1e-12;
    double ec = (b->approx && b->approx_kind == APPROX_FP32 && b->err_probe >= 0.0) ? b->err_probe : g_err_kind[APPROX_COARSE];
    double room = g_budget_now > 0.0 ? g_budget_now - b->err_acc : 1e30;
    return ec <= room - e32 * g_steps_left;
}

/* Approximation choice under auto (D-062 budget, D-064 knob): on the hot rank
   the eligible item with the largest saving (fixed effective ratios, used
   only to rank items of one rank against each other) among: FP32 on a full
   block; in a coarse epoch also coarse on a full block and FP32 -> coarse,
   where coarse_fits(). Returns the block and sets *kind and *upgrade. */
static int choose_approx_auto(const Domain *d, Block *blocks, int step, int *kind, int *upgrade) {
    double e32 = g_err_kind[APPROX_FP32] > 1e-12 ? g_err_kind[APPROX_FP32] : 1e-12;
    int best = -1;
    double bs = 0.0;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active || b->locked_until > step || b->approx_ban_until > step) continue;
        double room = g_budget_now > 0.0 ? g_budget_now - b->err_acc : 1e30;
        if (e32 > room) continue;
        double c = b->cost_ema > 0.0 ? b->cost_ema : 1e-9;
        int cf = (g_knob == APPROX_COARSE) && coarse_fits(d, b);
        double s = 0.0; int k = -1, up = 0;
        if (!b->approx) {
            if (cf) { s = c * (1.0 - EFF_RATIO_COARSE); k = APPROX_COARSE; }
            else    { s = c * (1.0 - EFF_RATIO_FP32);   k = APPROX_FP32; }
        } else if (b->approx_kind == APPROX_FP32 && cf) {
            double full = b->cost_full > 0.0 ? b->cost_full : c / FP32_COST_RATIO;
            s = full * (EFF_RATIO_FP32 - EFF_RATIO_COARSE); k = APPROX_COARSE; up = 1;
        }
        if (k >= 0 && s > bs) { bs = s; best = i; *kind = k; *upgrade = up; }
    }
    return best;
}

/* Carbon-elastic fidelity (D-066), --carbon-fidelity K_clean,K_mid,K_dirty
   with K in {fp64, fp32, coarse}: the fidelity of the whole domain follows
   the grid's carbon band (clean < p25 <= mid <= p75 < dirty of the trace),
   set at the start of every step from that step's intensity. Every block is
   brought to the band's knob: fp64 = full precision; fp32 = FP32 where its
   budget room allows; coarse = coarse where coarse_fits() (FP32 reserve and
   probed error), else FP32. The error budget, shadow checks, demotion and,
   with fp64/fp32 only, the heat error bound (D-065) all apply; the load
   balancer's own approximation action is off (fidelity is global). */
#define CFID_FP64 (-1)
static int g_cfid_on = 0, g_cfid[3] = {CFID_FP64, CFID_FP64, CFID_FP64};
static const char *cfid_name(int k) { return k == APPROX_FP32 ? "fp32" : (k == APPROX_COARSE ? "coarse" : "fp64"); }
static int parse_cfid(const char *s) {
    int n = 0;
    char buf[64];
    snprintf(buf, sizeof buf, "%s", s);
    for (char *tok = strtok(buf, ","); tok && n < 3; tok = strtok(NULL, ","), n++)
        g_cfid[n] = !strcmp(tok, "fp32") ? APPROX_FP32 : (!strcmp(tok, "coarse") ? APPROX_COARSE : CFID_FP64);
    return n == 3;
}

/* Bring this rank's blocks to fidelity `knob` (D-066). */
static int g_bound_tripped_fwd(void);
static void apply_fidelity(const Domain *d, Block *blocks, int knob, int step, PerfState *ps) {
    if (g_bound_tripped_fwd() >= 0) knob = CFID_FP64;       /* bound guard / tolerance (D-074) */
    double e32 = g_err_kind[APPROX_FP32] > 1e-12 ? g_err_kind[APPROX_FP32] : 1e-12;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active) continue;
        double room = g_budget_now > 0.0 ? g_budget_now - b->err_acc : 1e30;
        int fp32_ok = b->approx_ban_until <= step && e32 <= room;
        if (knob == CFID_FP64) {
            if (!b->approx) continue;
            double r = approx_ratio(b->approx_kind);
            b->approx = 0; b->err_measured = 0;
            block_apply_resolution(d, b);
            b->cost_ema /= r;
            ps->cfid_conversions++;
        } else if (knob == APPROX_FP32 || !coarse_fits(d, b) || b->approx_ban_until > step) {
            if (b->approx && b->approx_kind == APPROX_COARSE) { demote_to_fp32(d, b); ps->cfid_conversions++; }
            else if (!b->approx && fp32_ok) {
                b->cost_full = b->cost_ema + b->amr_ema; b->err_probe = -1.0;
                b->approx = 1; b->approx_kind = APPROX_FP32; b->err_measured = 0;
                block_apply_resolution(d, b);
                b->cost_ema *= FP32_COST_RATIO;
                ps->cfid_conversions++;
            }
        } else if (!b->approx || b->approx_kind == APPROX_FP32) {   /* coarse, fits */
            make_coarse(d, b);
            ps->cfid_conversions++;
        }
    }
}

/* New knob epoch (D-064): bring this rank's approximated blocks to the knob. */
static void convert_to_knob(const Domain *d, Block *blocks, PerfState *ps) {
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active || !b->approx) continue;
        if (g_knob == APPROX_FP32 && b->approx_kind == APPROX_COARSE) { demote_to_fp32(d, b); ps->knob_conversions++; }
        else if (g_knob == APPROX_COARSE && b->approx_kind == APPROX_FP32 && coarse_fits(d, b)) {
            make_coarse(d, b); ps->apx_kind_count[2]++; ps->knob_conversions++;
        }
    }
}

/* Hilbert outlier: movable block farthest from the rank's mean curve position. */
static int pick_hilbert_outlier(const Domain *d, Block *blocks, int step) {
    double sum = 0.0; int n = 0;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++)
        if (blocks[i].active) { sum += block_hilbert_key(d, &blocks[i]); n++; }
    if (n == 0) return -1;
    double avg = sum / n; int best = -1; double bd = -1.0;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active || b->locked_until > step) continue;
        double dd = fabs(block_hilbert_key(d, b) - avg);
        if (dd > bd) { bd = dd; best = i; }
    }
    return best;
}

/* ====================================================== decision engine */
typedef struct { double load, nblocks, bytes, max_n, load_var, mig_time, equiv, tpc; } RankInfo;   /* tpc: s per cell (D-061) */
/*
 * Plan evaluation, all inputs measured (D-053): for the current loads the
 * engine builds three migration plans -- the greedy plan (up to MAX_PLAN
 * hot->cold moves), the diffusion plan (ring-neighbour moves) and the best
 * single move from the hot rank -- and replays each one on the measured rank
 * loads (one block of a rank carries load/blocks of it):
 *   gain = max load before - max load after         (s per step)
 *   cost = critical path of the one-off move costs   (each move costs
 *          (lat_matrix * latency + block bytes / bandwidth) * carbon scale on
 *          both ranks; a rank does its moves one after the other)
 *   net  = HORIZON * gain - cost
 * A plan is gated (D-049) unless gain > K sqrt(var_src + var_dst) for its
 * noisiest move. Approximating one block of the hot rank:
 *   gain_apx = hot - max(hot - block*(1 - ratio), 2nd load), ratio =
 *              APPROX_COST_RATIO (coarse) or FP32_COST_RATIO (fp32, D-060)
 *   benefit  = (1 - 1/alpha) * gain_apx * HORIZON
 * SL-HLB runs the ungated plan with the largest positive net if it beats the
 * approximation benefit, otherwise it approximates. SL-HLB-RL sees the same
 * predictions as features and picks the strategy itself.
 */
typedef struct {
    int hot, imbalanced;
    double avg;
    MigrationPair mv[3][MAX_PLAN_SL];   /* plans for GREEDY, DIFFUSION, SINGLE */
    int nmv[3];
    double gain[N_STRAT], net[N_STRAT], cost[N_STRAT], noise[N_STRAT];
    int gated[N_STRAT];
    double apx_benefit;               /* alpha-weighted, used by SL-HLB      */
} PlanEval;

/* Block table (D-061): measured cost (seconds per step on its owner; < 0 =
   locked) and cells per side of every block, replicated each step so every
   rank values the same plans with the blocks that would really move. */
static double *g_bt_cost = NULL;
static int *g_bt_n = NULL;
static const Domain *g_bt_dom = NULL;
static double g_face_bytes = 8.0;   /* bytes per face cell per step (fields x stages x substeps x 8) */
static int g_plan_legacy = 0;       /* --plan-model legacy: the pre-D-061 average-block model */

/* Off-node halo time per step that moving block id from s to d changes: a
   face to a neighbour on another node costs face bytes / network bandwidth on
   both sides. Applied to p[] when p != NULL, else accumulated for s and d. */
static void halo_change(const int *own, int id, int s, int d, int n, double *p, double *ds, double *dd) {
    int M = g_bt_dom->M, bx = id % M, by = id / M;
    double ft = n * g_face_bytes / g_net_bw;
    int nbr[4] = {bx > 0 ? id - 1 : -1, bx < M - 1 ? id + 1 : -1, by > 0 ? id - M : -1, by < M - 1 ? id + M : -1};
    for (int f = 0; f < 4; f++) {
        if (nbr[f] < 0) continue;
        int o = own[nbr[f]];
        double before = (node_of[o] != node_of[s]) ? ft : 0.0, after = (node_of[o] != node_of[d]) ? ft : 0.0;
        if (p) { p[s] -= before; p[d] += after; p[o] += after - before; continue; }
        *ds -= before; *dd += after;
        if (o == s) *ds += after - before;
        else if (o == d) *dd += after - before;
    }
}

static void value_plan(const RankInfo *info, int size, MigrationPair *mv, int n, double scale,
                       double *gain, double *cost, double *noise) {
    double *p = malloc((size_t)size * sizeof(double)), *nb = malloc((size_t)size * sizeof(double));
    double *cr = calloc((size_t)size, sizeof(double)), *nodeb = calloc((size_t)size, sizeof(double));
    double before = 0.0, after = 0.0, var = 0.0;
    for (int r = 0; r < size; r++) {
        p[r] = info[r].load; nb[r] = info[r].nblocks;
        if (p[r] > before) before = p[r];
    }
    int legacy = g_plan_legacy || !g_bt_cost || !g_bt_dom;
    int nbk = legacy ? 0 : g_bt_dom->nb;
    int *own = legacy ? NULL : malloc((size_t)nbk * sizeof(int));
    char *used = legacy ? NULL : calloc((size_t)nbk, 1);
    if (own) memcpy(own, g_bt_dom->owner, (size_t)nbk * sizeof(int));
    for (int k = 0; k < n; k++) {
        int s = mv[k].src, d = mv[k].dest, pre = mv[k].id;   /* pre: block chosen by the planner */
        mv[k].id = -1;
        if (s < 0 || d < 0 || s == d || nb[s] <= 1.0) continue;
        double bytes;
        if (legacy) {
            double unit = p[s] / nb[s];
            p[s] -= unit; p[d] += unit;
            bytes = info[s].nblocks > 0 ? info[s].bytes / info[s].nblocks : 0.0;
        } else {
            /* D-061: the block of s that lowers max(load s, load d) most, with
               its measured cost, scaled by the speed of d's core (time per
               cell, d / s) and the off-node halo time the move changes. A move
               that lowers neither is dropped. */
            double rs = (info[s].tpc > 0.0 && info[d].tpc > 0.0) ? info[d].tpc / info[s].tpc : 1.0;
            int best = -1;
            double bestv = (p[s] > p[d] ? p[s] : p[d]) * (1.0 - 1e-9);
            if (pre >= 0 && pre < nbk && own[pre] == s && !used[pre] && g_bt_cost[pre] >= 0.0) best = pre;
            else for (int id = 0; id < nbk; id++) {
                if (own[id] != s || used[id] || g_bt_cost[id] < 0.0) continue;
                double c = g_bt_cost[id], ds = 0.0, dd = 0.0;
                halo_change(own, id, s, d, g_bt_n[id], NULL, &ds, &dd);
                double ls = p[s] - c + ds, ld = p[d] + c * rs + dd, v = ls > ld ? ls : ld;
                if (v < bestv) { bestv = v; best = id; }
            }
            if (best < 0) continue;
            double c = g_bt_cost[best];
            p[s] -= c; p[d] += c * rs;
            halo_change(own, best, s, d, g_bt_n[best], p, NULL, NULL);
            own[best] = d; used[best] = 1; mv[k].id = best;
            bytes = (double)g_bt_dom->nf * g_bt_n[best] * g_bt_n[best] * sizeof(double);
        }
        nb[s] -= 1.0; nb[d] += 1.0;
        double bw = (node_of[s] == node_of[d]) ? g_intra_bw : g_net_bw;
        double c = (lat_matrix[s * size + d] * g_net_lat + bytes / bw) * scale;
        cr[s] += c; cr[d] += c;
        if (node_of[s] != node_of[d]) { nodeb[node_of[s]] += bytes; nodeb[node_of[d]] += bytes; }
        if (g_load_var && g_load_var[s] + g_load_var[d] > var) var = g_load_var[s] + g_load_var[d];
    }
    double cmax = 0.0;
    for (int r = 0; r < size; r++) {
        if (p[r] > after) after = p[r];
        if (cr[r] > cmax) cmax = cr[r];
        /* D-061: moves between nodes share each node's network link */
        if (!legacy && nodeb[r] / g_net_bw * scale > cmax) cmax = nodeb[r] / g_net_bw * scale;
    }
    *gain = before - after;
    *cost = cmax;
    free(own); free(used); free(nodeb);
    *noise = (g_noise_k > 0.0) ? g_noise_k * sqrt(var * EMA_VAR_FACTOR / (g_persist > 0 ? g_persist : 1)) : 0.0;
    free(p); free(nb); free(cr);
}

/* Speed-aware greedy plan (D-061), the GREEDY candidate of the block model:
   repeatedly take the most loaded rank and the (block, destination) that
   lowers max(load source, load destination) most -- block cost scaled by the
   destination's time per cell, off-node halo change, and the transfer time
   spread over the horizon -- until the most loaded rank cannot improve. With
   many equally slow ranks (E-cores) one plan relieves all of them; a plan of
   single hot->cold moves cannot lower the maximum. */
static int speed_greedy_plan(const RankInfo *info, int size, double scale, MigrationPair *out, int max_out) {
    int nbk = g_bt_dom->nb, n = 0;
    double *p = malloc((size_t)size * sizeof(double)), *nb = malloc((size_t)size * sizeof(double));
    int *own = malloc((size_t)nbk * sizeof(int));
    char *used = calloc((size_t)nbk, 1);
    memcpy(own, g_bt_dom->owner, (size_t)nbk * sizeof(int));
    for (int r = 0; r < size; r++) { p[r] = info[r].load; nb[r] = info[r].nblocks; }
    while (n < max_out) {
        int s = 0;
        for (int r = 1; r < size; r++) if (p[r] > p[s]) s = r;
        if (nb[s] <= 1.0) break;
        int bb = -1, bd = -1;
        double bestv = p[s] * (1.0 - 1e-9);
        for (int id = 0; id < nbk; id++) {
            if (own[id] != s || used[id] || g_bt_cost[id] < 0.0) continue;
            double c = g_bt_cost[id];
            double bytes = (double)g_bt_dom->nf * g_bt_n[id] * g_bt_n[id] * sizeof(double);
            for (int d = 0; d < size; d++) {
                if (d == s || info[d].tpc <= 0.0 || info[s].tpc <= 0.0) continue;
                double ds = 0.0, dd = 0.0;
                halo_change(own, id, s, d, g_bt_n[id], NULL, &ds, &dd);
                double bw = (node_of[s] == node_of[d]) ? g_intra_bw : g_net_bw;
                double mc = (lat_matrix[s * size + d] * g_net_lat + bytes / bw) * scale / MIGRATION_HORIZON;
                double ls = p[s] - c + ds + mc, ld = p[d] + c * info[d].tpc / info[s].tpc + dd + mc;
                double v = ls > ld ? ls : ld;
                if (v < bestv) { bestv = v; bb = id; bd = d; }
            }
        }
        if (bb < 0) break;                        /* the most loaded rank cannot improve */
        double c = g_bt_cost[bb];
        p[s] -= c; p[bd] += c * info[bd].tpc / info[s].tpc;
        halo_change(own, bb, s, bd, g_bt_n[bb], p, NULL, NULL);
        own[bb] = bd; used[bb] = 1; nb[s] -= 1.0; nb[bd] += 1.0;
        out[n].src = s; out[n].dest = bd; out[n].id = bb; n++;
    }
    free(p); free(nb); free(own); free(used);
    return n;
}

static void evaluate_plans(const RankInfo *info, int size, double alpha, double ci, const CarbonTrace *tr,
                           PlanEval *pe) {
    memset(pe, 0, sizeof(*pe));
    for (int s = 0; s < N_STRAT; s++) pe->net[s] = -1e30;
    pe->net[STRAT_NONE] = 0.0;
    double total = 0.0; int hot = 0;
    for (int r = 0; r < size; r++) { total += info[r].load; if (info[r].load > info[hot].load) hot = r; }
    pe->hot = hot;
    pe->avg = total / size;
    double thresh = IMBALANCE_THRESH;
    if (size >= HIGH_RANK_THRESH) thresh = IMBALANCE_THRESH / log2((double)size + 1.0);
    pe->imbalanced = info[hot].load > pe->avg * (1.0 + thresh);
    if (!pe->imbalanced || size < 2) { g_hot_prev = -1; g_persist = 0; return; }
    g_persist = (hot == g_hot_prev) ? g_persist + 1 : 1;     /* same rank hot again */
    g_hot_prev = hot;

    double scale = 1.0, spread = tr->p75 - tr->p25 > 0 ? tr->p75 - tr->p25 : 1.0;
    if (ci > tr->p50 && g_ablation != ABL_NOCARBON) { scale = 1.0 + 1.5 * (ci - tr->p50) / spread; if (scale > 2.5) scale = 2.5; }

    double *p = malloc((size_t)size * sizeof(double));
    int *nbi = malloc((size_t)size * sizeof(int));
    for (int r = 0; r < size; r++) { p[r] = info[r].load; nbi[r] = (int)info[r].nblocks; }
    if (g_plan_legacy || !g_bt_cost) pe->nmv[STRAT_GREEDY] = greedy_plan(p, nbi, size, pe->mv[STRAT_GREEDY], MAX_PLAN);
    else pe->nmv[STRAT_GREEDY] = speed_greedy_plan(info, size, scale, pe->mv[STRAT_GREEDY], MAX_PLAN_SL);
    pe->nmv[STRAT_DIFFUSION] = diffusion_plan(p, nbi, size, pe->mv[STRAT_DIFFUSION], MAX_PLAN);
    free(p); free(nbi);

    /* best single move from the hot rank */
    double best_single = -1e30;
    for (int tgt = 0; tgt < size && info[hot].nblocks > 1.0; tgt++) {
        if (tgt == hot) continue;
        MigrationPair one = {hot, tgt, -1};
        double g, c, nz;
        value_plan(info, size, &one, 1, scale, &g, &c, &nz);
        if (g <= 0.0) continue;
        double net = MIGRATION_HORIZON * g - c;
        if (net > best_single) { best_single = net; pe->mv[STRAT_SINGLE][0] = one; pe->nmv[STRAT_SINGLE] = 1; }
    }

    for (int s = STRAT_GREEDY; s <= STRAT_SINGLE; s++) {
        if (pe->nmv[s] <= 0) continue;
        double g, c, nz;
        value_plan(info, size, pe->mv[s], pe->nmv[s], scale, &g, &c, &nz);
        pe->gain[s] = g;
        pe->net[s] = MIGRATION_HORIZON * g - c;
        pe->gated[s] = (g <= nz);
        pe->cost[s] = c;
        pe->noise[s] = nz;
    }

    double nb = info[hot].nblocks > 0 ? info[hot].nblocks : 1.0;
    double block = info[hot].load / nb, second = 0.0;
    for (int r = 0; r < size; r++) if (r != hot && info[r].load > second) second = info[r].load;
    double ratio = (g_approx_kind == APPROX_AUTO) ? auto_ratio(hot) : approx_ratio(g_approx_kind);
    double apx_hot = info[hot].load - block * (1.0 - ratio);
    double gain_apx = info[hot].load - (apx_hot > second ? apx_hot : second);
    pe->gain[STRAT_APPROX] = gain_apx;
    pe->net[STRAT_APPROX] = MIGRATION_HORIZON * gain_apx;
    pe->apx_benefit = (alpha > 1.0 ? 1.0 - 1.0 / alpha : 0.0) * gain_apx * MIGRATION_HORIZON;
    pe->noise[STRAT_APPROX] = (g_noise_k > 0.0 && g_load_var)
        ? g_noise_k * sqrt(g_load_var[hot] * EMA_VAR_FACTOR / g_persist) : 0.0;
    pe->gated[STRAT_APPROX] = gain_apx <= pe->noise[STRAT_APPROX];
}

/* SL-HLB's choice from the evaluation; returns the strategy. */
static int choose_proposed(const PlanEval *pe) {
    if (!pe->imbalanced) return STRAT_NONE;
    if (g_ablation == ABL_APXONLY) return STRAT_APPROX;
    int best = -1, gated = 0;
    double bn = 0.0;
    for (int s = STRAT_GREEDY; s <= STRAT_SINGLE; s++) {
        if (pe->nmv[s] <= 0 || pe->net[s] <= 0.0) continue;
        if (pe->gated[s]) { gated = 1; continue; }
        if (pe->net[s] > bn) { bn = pe->net[s]; best = s; }
    }
    if (g_ablation == ABL_MIGONLY) { if (best < 0 && gated) g_gated++; return best >= 0 ? best : STRAT_NONE; }
    if (best >= 0 && bn > pe->apx_benefit) return best;
    if (!pe->gated[STRAT_APPROX] && pe->gain[STRAT_APPROX] > 0.0) return STRAT_APPROX;
    g_gated++;                                   /* nothing predicts a gain above the noise */
    return best >= 0 ? best : STRAT_NONE;
}

/* RL state (D-053): the four measured features plus the plan evaluator's
   predicted net benefits of greedy, diffusion and approximation, normalised by
   HORIZON x mean load and clipped to [-1, 1] (-1 = no plan). */
static void rl_state(const PlanEval *pe, double imbalance, double transfer, double err_ratio, double size_ratio,
                     double *s) {
    s[0] = imbalance / 2.5 < 1.0 ? imbalance / 2.5 : 1.0;
    s[1] = transfer / 0.1 < 1.0 ? transfer / 0.1 : 1.0;
    s[2] = (err_ratio < 2.0 ? err_ratio : 2.0) / 2.0;
    s[3] = size_ratio < 1.0 ? size_ratio : 1.0;
    int idx[3] = {STRAT_GREEDY, STRAT_DIFFUSION, STRAT_APPROX};
    double norm = MIGRATION_HORIZON * (pe->avg > 0.0 ? pe->avg : 1.0);
    for (int k = 0; k < 3; k++) {
        double v = (pe->net[idx[k]] <= -1e29) ? -1.0 : pe->net[idx[k]] / norm;
        s[4 + k] = v > 1.0 ? 1.0 : (v < -1.0 ? -1.0 : v);
    }
}

/* ================================================================ helpers */
static int event_block(int k, int nb) {        /* scenario-fixed event location sequence */
    unsigned long long h = 2654435761ULL * (unsigned long long)(k + 1);
    return (int)(h % (unsigned long long)nb);
}

static int max_res(const Domain *d) {
    int m = 0;
    for (int i = 0; i < d->nb; i++) if (d->res[i] > m) m = d->res[i];
    return m;
}

/* D-038 investigation: SLHLB_SHADOW_DEBUG=1 builds all three shadow variants
   for every sample and prints their errors (costly; never in benchmarks). */
static int g_shadow_debug = 0;
static double *dbg_shadow[MAX_LOCAL_BLOCKS][3];
static int dbg_n[MAX_LOCAL_BLOCKS], dbg_first[MAX_LOCAL_BLOCKS];

/* Coarse probe (D-063): restriction of fine data F (n cells, with ghosts) to
   n/2 cells -- interior 2x2 averages, face ghosts pairwise averages, corners
   copied -- so an FP32 block can measure what coarsening it would cost. */
static double *restrict_with_ghosts(const double *F, int n, int nf) {
    int nc = n / 2, sf = FSTRIDE(n), sc = FSTRIDE(nc);
    size_t fsf = (size_t)sf * sf, fsc = (size_t)sc * sc;
    double *C = calloc((size_t)nf * fsc, sizeof(double));
    if (!C) return NULL;
    for (int k = 0; k < nf; k++) {
        const double *A = F + k * fsf;
        double *B = C + k * fsc;
#define FI(i, j) A[(size_t)(j) * sf + (i)]
#define CI(i, j) B[(size_t)(j) * sc + (i)]
        for (int J = 1; J <= nc; J++)
            for (int I = 1; I <= nc; I++)
                CI(I, J) = 0.25 * (FI(2 * I - 1, 2 * J - 1) + FI(2 * I, 2 * J - 1) + FI(2 * I - 1, 2 * J) + FI(2 * I, 2 * J));
        for (int T = 1; T <= nc; T++) {
            CI(0, T) = 0.5 * (FI(0, 2 * T - 1) + FI(0, 2 * T));
            CI(nc + 1, T) = 0.5 * (FI(n + 1, 2 * T - 1) + FI(n + 1, 2 * T));
            CI(T, 0) = 0.5 * (FI(2 * T - 1, 0) + FI(2 * T, 0));
            CI(T, nc + 1) = 0.5 * (FI(2 * T - 1, n + 1) + FI(2 * T, n + 1));
        }
        CI(0, 0) = FI(0, 0); CI(nc + 1, 0) = FI(n + 1, 0); CI(0, nc + 1) = FI(0, n + 1); CI(nc + 1, nc + 1) = FI(n + 1, n + 1);
#undef FI
#undef CI
    }
    return C;
}

static void step_copy(Domain *d, Block *s, double dt) {
    if (d->workload != WORKLOAD_NAVIER) scalar_update(d, s, dt, NULL);
    else { ns_velocity_update(d, s, dt, NULL); domain_apply_bc(d, s, 2); ns_pressure_update(d, s, dt, NULL); }
}

static void shadow_step(Domain *d, Block *b, double dt) {
    Block s = *b; s.f = b->shadow; s.n = b->shadow_n; s.shadow = NULL; s.fine0 = NULL; s.f32 = NULL;
    if (d->workload != WORKLOAD_NAVIER) scalar_update(d, &s, dt, NULL);
    else { ns_velocity_update(d, &s, dt, NULL); domain_apply_bc(d, &s, 2); ns_pressure_update(d, &s, dt, NULL); }
}

/* One full time step of the PDE over all local blocks (heat: 1 stage,
   navier: velocity stage, halo exchange of (u,v), pressure stage). Approx
   blocks marked for shadowing get a full-resolution reference step. */
/* Communication/computation overlap (D-050): per-block scratch buffers that
   survive between the interior and the ring pass of one update stage. */
static int g_overlap = 1;
/* SL-HLB-RL learner (D-056): online-learned calibration of the cost model
   (default) or the earlier actor-critic policy (--learner ac, for comparison). */
enum { LEARNER_MODEL = 0, LEARNER_AC = 1, LEARNER_SELECT = 2 };
static int g_learner = LEARNER_SELECT;     /* D-058: strategy selection by default */
#define CALIB_EXPLORE 0.2
/* Fused per-step collectives (D-050): one allgather carries loads, error sums,
   migration counts and rank 0's cycle time; every rank then computes the same
   decision (except hybrid-ai, whose model runs on rank 0), and the "approx
   applied" flag rides on the table sync. 0 = pre-D-050 separate calls. */
static int g_fused = 1;
/* --sync-every K (D-085; D-084 diagnosis: SLHLB_SYNC_EVERY=K): the global
   collectives that carry decisions (load allgather, block-table allreduce)
   run only on sync steps, every K steps, and everything that changes a
   block's owner or size waits for a sync step: AMR regrid, migration,
   coarsening and its reverts. The bound's own allreduce stays every step,
   so the guarantee is unchanged. Default 8 = the perturbation interval, so
   each event is regridded on the step it happens; 1 = every step (before
   D-085, bit-identical to the D-084 binary). */
static int g_sync_every = 8, g_sync_given = 0;
#define EXT 21                        /* doubles per rank in the fused allgather */
static double *g_scratch[MAX_LOCAL_BLOCKS];
static size_t g_scratch_len[MAX_LOCAL_BLOCKS];

static double *scratch_for(int i, const Block *b) {
    size_t need = solver_scratch(b);
    if (g_scratch_len[i] < need) {
        free(g_scratch[i]);
        g_scratch[i] = malloc(need * sizeof(double));
        g_scratch_len[i] = need;
    }
    return g_scratch[i];
}

typedef void (*PartUpdate)(const Domain *, Block *, double, SolverStats *, double *, int);

/* Step-phase timers (D-061 diagnosis): wall time of each part of the time
   loop per rank after warm-up, printed per rank at the end (RANKTAB). */
enum { TM_SOLVE, TM_AMR, TM_GATHER, TM_CONTROL, TM_DECIDE, TM_EXEC, TM_LOOP, N_TM };
static const char *tm_names[N_TM] = {"solve", "amr", "gather", "control", "decide", "exec", "loop"};
static double g_tm[N_TM], g_tm_last = 0.0;
static int g_tm_cur = TM_LOOP, g_tm_on = 0;
static void tm_mark(int next) {
    double now = MPI_Wtime();
    if (g_tm_on) g_tm[g_tm_cur] += now - g_tm_last;
    g_tm_last = now; g_tm_cur = next;
}

/* Speed placement (D-067): every rank times the workload's own kernel on one
   base-size FP64 block, all ranks at once (so memory contention between the
   node's ranks is included), best of 3 rounds of 10 updates; the inverse
   times weight the initial Hilbert partition. */
static int g_placement_speed = 0;
static int g_place_uniform = 0;          /* speed requested, cores found equal: even */
#define PLACE_HETERO 0.5
static void emulate_slow(double t0);
static double *calibrate_speed(Domain *d, int size) {
    Block tb;
    memset(&tb, 0, sizeof tb);
    double *w = malloc((size_t)size * sizeof(double)), best = 1e30;
    if (block_alloc(&tb, d->base_n, d->nf) == 0) {
        tb.bx = tb.by = 0;
        solver_init_block(d, &tb);
        double dt = solver_dt(d, d->base_n);
        for (int rep = 0; rep < 4; rep++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            for (int s = 0; s < 10; s++) {
                double ts = MPI_Wtime();
                if (d->workload != WORKLOAD_NAVIER) scalar_update(d, &tb, dt, NULL);
                else { ns_velocity_update(d, &tb, dt, NULL); ns_pressure_update(d, &tb, dt, NULL); }
                emulate_slow(ts);
            }
            double t = MPI_Wtime() - t0;
            if (rep > 0 && t < best) best = t;          /* round 0 warms caches */
        }
        block_free(&tb);
    }
    double inv = best < 1e29 ? 1.0 / best : 0.0;
    MPI_Allgather(&inv, 1, MPI_DOUBLE, w, 1, MPI_DOUBLE, MPI_COMM_WORLD);
    /* Weight only when the cores really differ (slowest < PLACE_HETERO x the
       fastest, e.g. E- vs P-cores): on equal cores the spread is calibration
       noise and cost 7-9 % on the cluster at 8 ranks per node (D-067). */
    double wmin = 1e30, wmax = 0.0;
    for (int r = 0; r < size; r++) { if (w[r] < wmin) wmin = w[r]; if (w[r] > wmax) wmax = w[r]; }
    if (wmax <= 0.0 || wmin / wmax >= PLACE_HETERO) { g_place_uniform = 1; free(w); return NULL; }
    return w;
}

/* ===================================================== error bound (D-065)
 * Guaranteed end-to-end bound for heat with FP32 blocks, max norm, against
 * the FP64 run with the same AMR history (METRIC_AMR_HASH):
 *  - FTCS with r = kappa dt / dx^2 <= 1/4 is a convex combination of the cell
 *    and its 4 neighbours; halo copy, averaging (coarser receiver) and
 *    replication (finer receiver) and the zero-flux walls are convex too, so
 *    one substep cannot increase the max-norm difference of two runs;
 *  - one substep: only the block's edge cells see a neighbour, with weight r
 *    (corner cells 2r), so B_b <- B_b + 2r max(0, B_nbr - B_b) + local
 *    rounding, B_nbr the largest face neighbour's bound; FP32 block (unit roundoff u = 2^-24, the
 *    kernel's operation order, inputs bounded by M = global max |T| at the
 *    start of the step, max principle): delta <= (1 + 34 r) u M  (17 u M for
 *    the four-term Laplacian sum, 2 x 8 u M for r and the product, u M for
 *    the update, r u M for the FP32 ghosts; M per block = max |T| at the
 *    step start over the 5 x 5 blocks around it, which bounds every value the
 *    block's two substeps can read, by the max principle); FP64 blocks 2 (1 + 34 r) u64 M
 *    (both runs round in FP64);
 *  - every FP32 conversion of a block (entering FP32, resize, perturbation
 *    event) adds u M once;
 *  - refinement (conservative linear prolongation, minmod slopes in x and y,
 *    offsets +-1/4; minmod is 1-Lipschitz): a child differs by at most the
 *    parent's error plus 1/4 of two slope errors, each at most the error of
 *    the parent and of a neighbour cell (a ghost on the block's edge):
 *    B_b <- 1.5 B_b + 0.5 max(B_b, B_nbr); averaging on coarsening does not
 *    grow it.
 * The bound is max_b B_b; final fields are block averages, which do not grow
 * it either. Valid only for heat, no coarse approximation, r <= 1/4; for
 * Navier-Stokes the same bookkeeping is printed as an accounting figure only
 * (nonlinear, not max-norm non-expansive).
 */
#define BT_W 8                          /* doubles per block in the bound table (D-073) */
static int g_bound = 0;                 /* --bound: track the bound (one Allreduce per step) */
static int g_ftz = 1;                   /* denormals flushed in hardware (D-069) */
static double g_bound_limit = 0.0;      /* --bound-limit L: keep the bound <= L x M0 (guard) */
static int g_bound_tripped = -1;        /* step the guard stopped FP32, -1 = never */
/* --tolerance eps (D-074): certified operation, relative to M0. A
   refinement can double the bound (minmod prolongation is 1-Lipschitz), so
   rounding errors made early are amplified by every later refinement: the
   error budget is best spent late. The run starts in FP64; after every step
   the controller projects the end bound if FP32 ran from now on,
     P = (B + steps_left x d32) x exp(g x steps_left) x headroom,
   d32 = the largest per-step growth FP32 can cause (max over blocks of the
         bound's local terms for an FP32 block, plus one conversion; spreading
         never raises the maximum), a guaranteed figure,
   g   = observed log-amplification of the bound by refinements per step,
         sum log(max B after / before refinement) / max(steps, 8): a forecast.
   P < 0.8 eps: FP32 allowed; P >= eps: every block back to FP64. The bound is
   a guarantee in every case; whether the end bound met eps depends on the
   refinements still to come and is measured and reported (TOL_MET). */
static double g_tol = 0.0, g_tol_head = 1.0, g_tol_proj = 0.0, g_tol_d32 = 0.0;
static double g_tol_amp_log = 0.0;
static int g_steps_left_now = 0, g_tol_first_on = -1, g_tol_switches = 0, g_tol_off = 0;
static double *g_eb = NULL, *g_eb_tab = NULL;
static double g_bound_M0 = 0.0, g_bound_Mmax = 0.0;
static double g_bound_now = 0.0;        /* largest bound over all blocks (D-086) */
static int g_bound_coarse = 0, g_bound_rmax_bad = 0;
static unsigned long long g_amr_hash = 0;
static double bound_rel_now(void) {
    return g_bound_M0 > 0.0 ? g_bound_now / g_bound_M0 : 0.0;
}

/* Bound table, BT_W doubles per block (D-065, generalised in D-073):
     [0] solved in FP32   [1] gamma: rounding weight of the scheme
     [2] refined          [3] FP32 conversions of the data this step (in u32 M)
     [4] max |field| (M)  [5] ghost weight: total weight of the ghost cells
                              in an edge (corner) cell = spread of the bound
     [6] scheme not monotone at this block's time step (bound invalid)
     [7] largest error of a compressed ghost actually received (absolute) */
static int g_bound_refined_now = 0;     /* a refinement in this step's table */

/* Scheme constants of one block (D-073). A monotone explicit scheme
   T' = sum_k w_k T_k, w_k >= 0, sum w_k = 1, is max-norm non-expansive, so a
   perturbation is never amplified; only its spread to neighbouring blocks and
   the new rounding errors of every step add up.
   heat (FTCS): w = 1 - 4r, r (x4); edge cell: ghost weight r, corner 2r.
     rounding of one cell update <= (1 + 34 r) u M, plus the corner cell's two
     rounded ghost values (2 r u M, of which r was already counted): 1 + 35 r.
     Monotone for r <= 1/4.
   advdiff (upwind): w = 1 - 4r - cx - cy, r + cx (W), r + cy (S), r (E, N);
     rounding <= (3 + 57 r + 10 cx + 8 cy) u M plus the rounded ghosts of a
     corner cell ((2 r + cx + cy) u M): 3 + 59 r + 11 cx + 9 cy. Monotone for
     4r + cx + cy <= 1. Navier-Stokes: accounting only (not monotone). */
static void bound_scheme(const Domain *d, int n, double dt, double *gam, double *spread, double *bad) {
    if (d->workload == WORKLOAD_ADVDIFF) {
        double r, cx, cy;
        solver_adv_coeffs(d, n, dt, &r, &cx, &cy);
        *gam = 3.0 + 59.0 * r + 11.0 * cx + 9.0 * cy;
        *spread = 2.0 * r + cx + cy;
        *bad = (4.0 * r + cx + cy > 1.0 + 1e-12) ? 1.0 : 0.0;
        return;
    }
    double dx = cell_dx(d, n);
    double r = (d->workload == WORKLOAD_HEAT) ? HEAT_KAPPA * dt / (dx * dx) : 0.25;
    *gam = 1.0 + 35.0 * r;
    *spread = 2.0 * r;
    *bad = (d->workload != WORKLOAD_HEAT || r > 0.25 + 1e-12) ? 1.0 : 0.0;
}

/* The update runs over every block id as before, but only this rank's own
   blocks and a ring of BX_R(substeps) blocks around them hold current data
   (D-086). An own block's new bound depends on the bounds within substeps + 1
   blocks and on table entries within substeps + 2 (the 5 x 5 window of block
   maxima), so its arithmetic and result are exactly those of the replicated
   update; the values computed elsewhere are never used. Quantities over all
   blocks come from own blocks and one MAX reduction. */
static void bound_update(const Domain *d, double dt, int substeps, int workload_heat, int step) {
    const double u32 = 5.9604644775390625e-8, u64 = 1.1102230246251565e-16;
    int nb = d->nb, M = d->M;
    double *nw = malloc((size_t)nb * sizeof(double));
    double mg = 0.0, bad = 0.0;
    for (int id = 0; id < nb; id++) {
        if (d->owner[id] != d->rank) continue;
        const double *e = g_eb_tab + 1 + BT_W * (size_t)id;
        if (e[6] > 0.5) bad = 1.0;
        if (e[4] > mg) mg = e[4];
    }
    g_tol_d32 = 0.0;
    for (int s = 0; s < substeps; s++) {
        for (int id = 0; id < nb; id++) {
            const double *e = g_eb_tab + 1 + BT_W * (size_t)id;
            int bx = id % M, by = id / M;
            double Mb = 0.0;                                  /* 5 x 5 window max */
            for (int dy = -2; dy <= 2; dy++)
                for (int dx = -2; dx <= 2; dx++) {
                    int x = bx + dx, y = by + dy;
                    if (x < 0 || y < 0 || x >= M || y >= M) continue;
                    double v = g_eb_tab[1 + BT_W * (size_t)(y * M + x) + 4];
                    if (v > Mb) Mb = v;
                }
            double m = g_eb[id];
            if (bx > 0 && g_eb[id - 1] > m) m = g_eb[id - 1];
            if (bx < M - 1 && g_eb[id + 1] > m) m = g_eb[id + 1];
            if (by > 0 && g_eb[id - M] > m) m = g_eb[id - M];
            if (by < M - 1 && g_eb[id + M] > m) m = g_eb[id + M];
            double gam = e[1], wg = e[5];
            double spread = wg < 1.0 ? wg : 1.0;                /* edge-cell weight */
            double delta = (e[0] > 0.5 ? gam * u32 : 2.0 * gam * u64) * Mb;
            /* FTZ / DAZ (D-069): a flushed input or result is off by less than
               the smallest normal number, 2^-126 (FP32) / 2^-1022 (FP64); the
               kernels have <= 17 operations per cell, weighted at most gamma */
            if (g_ftz) delta += gam * 17.0 * (e[0] > 0.5 ? 1.1754943508222875e-38 : 2.0 * 2.2250738585072014e-308);
            /* compressed ghosts (D-068): the error actually received, from the
               run ranges the receiver decoded (D-073); a ghost enters an edge
               (corner) cell with weight at most wg */
            if (g_halo_compress != HALO_RAW) delta += wg * e[7];
            if (s == 0) delta += e[3] * u32 * Mb;           /* conversions of this step */
            if (s == 0 && g_tol > 0.0) {                    /* growth per step if this block ran FP32 */
                double d32 = gam * u32 * Mb + (g_ftz ? gam * 17.0 * 1.1754943508222875e-38 : 0.0)
                           + (g_halo_compress != HALO_RAW ? wg * e[7] : 0.0);
                double dg = substeps * d32 + u32 * Mb;
                if (d->owner[id] == d->rank && dg > g_tol_d32) g_tol_d32 = dg;
            }
            nw[id] = g_eb[id] + spread * (m - g_eb[id]) + delta;
        }
        memcpy(g_eb, nw, (size_t)nb * sizeof(double));
    }
    double pre = 0.0, post = 0.0, refd = 0.0;
    for (int id = 0; id < nb; id++) if (d->owner[id] == d->rank && g_eb[id] > pre) pre = g_eb[id];
    for (int id = 0; id < nb; id++) {                     /* refinement after the solve */
        if (g_eb_tab[1 + BT_W * (size_t)id + 2] < 0.5) { nw[id] = g_eb[id]; continue; }
        if (d->owner[id] == d->rank) refd = 1.0;
        int bx = id % M, by = id / M;
        double m = g_eb[id];
        if (bx > 0 && g_eb[id - 1] > m) m = g_eb[id - 1];
        if (bx < M - 1 && g_eb[id + 1] > m) m = g_eb[id + 1];
        if (by > 0 && g_eb[id - M] > m) m = g_eb[id - M];
        if (by < M - 1 && g_eb[id + M] > m) m = g_eb[id + M];
        nw[id] = 1.5 * g_eb[id] + 0.5 * m;
    }
    memcpy(g_eb, nw, (size_t)nb * sizeof(double));
    for (int id = 0; id < nb; id++) if (d->owner[id] == d->rank && g_eb[id] > post) post = g_eb[id];
    /* The global quantities steer decisions only for the tolerance controller
       and --bound-limit (identical on every rank, so every rank takes the
       same branch); a plain --bound run needs them for M0 (step 0) and the
       final report, so it keeps local maxima and reduces them once at the
       end (bound_finalize): the same values, no per-step global sync (D-086). */
    if (!(g_tol > 0.0 || g_bound_limit > 0.0 || step == 0)) {
        if (mg > g_bound_Mmax) g_bound_Mmax = mg;
        if (bad > 0.5) g_bound_rmax_bad = 1;
        g_bound_refined_now = refd > 0.5;
        g_bound_now = post;                               /* own blocks; global in bound_finalize */
        free(nw);
        (void)dt; (void)workload_heat;
        return;
    }
    /* one small reduction for the global quantities (was: the whole table) */
    double gl[7] = {mg, bad, g_tol_d32, pre, post, refd, (double)g_bound_coarse};
    MPI_Allreduce(MPI_IN_PLACE, gl, 7, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    g_eb_tab[0] = gl[0];
    if (step == 0) g_bound_M0 = gl[0];
    if (gl[0] > g_bound_Mmax) g_bound_Mmax = gl[0];
    if (gl[1] > 0.5) g_bound_rmax_bad = 1;
    g_tol_d32 = gl[2];
    pre = gl[3]; post = gl[4];
    g_bound_refined_now = gl[5] > 0.5;
    if (gl[6] > 0.5) g_bound_coarse = 1;
    g_bound_now = post;
    if (pre > 0.0 && post > pre) g_tol_amp_log += log(post / pre);
    free(nw);
    (void)dt; (void)workload_heat;
}

/* Final global bound quantities (every rank, after the loop; D-086). In the
   per-step mode the values are global already and MAX leaves them unchanged. */
static void bound_finalize(void) {
    double gl[4] = {g_bound_Mmax, (double)g_bound_rmax_bad, (double)g_bound_coarse, g_bound_now};
    MPI_Allreduce(MPI_IN_PLACE, gl, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    g_bound_Mmax = gl[0]; g_bound_rmax_bad = gl[1] > 0.5; g_bound_coarse = gl[2] > 0.5; g_bound_now = gl[3];
}

/* --- neighbour-only bound exchange (D-086) ---------------------------------
   Every step each rank sends, to every rank that owns a block within BX_R
   blocks (Chebyshev) of one of its own, the table entry and the bound of
   those own blocks; the relation is symmetric, so both sides derive the same
   ascending id lists from the owner table and the messages carry no ids.
   Lists are rebuilt when the owner table changes (migration, sync steps
   only); the bounds of blocks that changed owner are then shared once with a
   reduction, so a new owner has its block's bound. */
#define BX_R(s) ((s) + 2)
#define BX_W (BT_W + 1)
static MPI_Comm g_bx_comm = MPI_COMM_NULL;
static int *g_bx_owner = NULL, g_bx_np = 0, *g_bx_peer = NULL, *g_bx_cnt = NULL, **g_bx_ids = NULL, **g_bx_rids = NULL, *g_bx_rcnt = NULL;
static double **g_bx_sbuf = NULL, **g_bx_rbuf = NULL;
static long g_bx_msgs = 0;

static void bx_free(void) {
    for (int k = 0; k < g_bx_np; k++) { free(g_bx_ids[k]); free(g_bx_rids[k]); free(g_bx_sbuf[k]); free(g_bx_rbuf[k]); }
    free(g_bx_peer); free(g_bx_cnt); free(g_bx_rcnt); free(g_bx_ids); free(g_bx_rids); free(g_bx_sbuf); free(g_bx_rbuf);
    g_bx_peer = g_bx_cnt = g_bx_rcnt = NULL; g_bx_ids = g_bx_rids = NULL; g_bx_sbuf = g_bx_rbuf = NULL; g_bx_np = 0;
}

static void bx_build(const Domain *d, int R) {
    int nb = d->nb, M = d->M, me = d->rank, P = d->size;
    unsigned char *sm = calloc((size_t)P * nb, 1), *rm = calloc((size_t)P * nb, 1);
    for (int i = 0; i < nb; i++) {
        if (d->owner[i] != me) continue;
        int bx = i % M, by = i / M;
        for (int y = by - R; y <= by + R; y++)
            for (int x = bx - R; x <= bx + R; x++) {
                if (x < 0 || y < 0 || x >= M || y >= M) continue;
                int j = y * M + x, q = d->owner[j];
                if (q < 0 || q == me) continue;
                sm[(size_t)q * nb + i] = 1;     /* my block i goes to q */
                rm[(size_t)q * nb + j] = 1;     /* q's block j comes to me */
            }
    }
    bx_free();
    for (int q = 0; q < P; q++) {
        int ns = 0, nr = 0;
        for (int i = 0; i < nb; i++) { ns += sm[(size_t)q * nb + i]; nr += rm[(size_t)q * nb + i]; }
        if (!ns && !nr) continue;
        int k = g_bx_np++;
        g_bx_peer = realloc(g_bx_peer, g_bx_np * sizeof(int)); g_bx_cnt = realloc(g_bx_cnt, g_bx_np * sizeof(int));
        g_bx_rcnt = realloc(g_bx_rcnt, g_bx_np * sizeof(int));
        g_bx_ids = realloc(g_bx_ids, g_bx_np * sizeof(int *)); g_bx_rids = realloc(g_bx_rids, g_bx_np * sizeof(int *));
        g_bx_sbuf = realloc(g_bx_sbuf, g_bx_np * sizeof(double *)); g_bx_rbuf = realloc(g_bx_rbuf, g_bx_np * sizeof(double *));
        g_bx_peer[k] = q; g_bx_cnt[k] = ns; g_bx_rcnt[k] = nr;
        g_bx_ids[k] = malloc((ns ? ns : 1) * sizeof(int)); g_bx_rids[k] = malloc((nr ? nr : 1) * sizeof(int));
        ns = nr = 0;
        for (int i = 0; i < nb; i++) {
            if (sm[(size_t)q * nb + i]) g_bx_ids[k][ns++] = i;
            if (rm[(size_t)q * nb + i]) g_bx_rids[k][nr++] = i;
        }
        g_bx_sbuf[k] = malloc((size_t)(ns ? ns : 1) * BX_W * sizeof(double));
        g_bx_rbuf[k] = malloc((size_t)(nr ? nr : 1) * BX_W * sizeof(double));
    }
    free(sm); free(rm);
}

static void bound_exchange(const Domain *d, int substeps) {
    int nb = d->nb;
    if (g_bx_comm == MPI_COMM_NULL) MPI_Comm_dup(MPI_COMM_WORLD, &g_bx_comm);
    if (!g_bx_owner) {
        g_bx_owner = malloc((size_t)nb * sizeof(int));
        memcpy(g_bx_owner, d->owner, (size_t)nb * sizeof(int));
        bx_build(d, BX_R(substeps));
    } else if (memcmp(g_bx_owner, d->owner, (size_t)nb * sizeof(int)) != 0) {
        /* owners changed (same table on every rank): share the bounds once */
        double *v = calloc((size_t)nb, sizeof(double));
        for (int id = 0; id < nb; id++) if (g_bx_owner[id] == d->rank) v[id] = g_eb[id];
        MPI_Allreduce(MPI_IN_PLACE, v, nb, MPI_DOUBLE, MPI_SUM, g_bx_comm);
        for (int id = 0; id < nb; id++) if (d->owner[id] == d->rank) g_eb[id] = v[id];
        free(v);
        memcpy(g_bx_owner, d->owner, (size_t)nb * sizeof(int));
        bx_build(d, BX_R(substeps));
    }
    MPI_Request *rq = malloc((size_t)(2 * g_bx_np + 1) * sizeof(MPI_Request));
    int nr = 0;
    for (int k = 0; k < g_bx_np; k++)
        if (g_bx_rcnt[k] > 0) MPI_Irecv(g_bx_rbuf[k], g_bx_rcnt[k] * BX_W, MPI_DOUBLE, g_bx_peer[k], 86, g_bx_comm, &rq[nr++]);
    for (int k = 0; k < g_bx_np; k++) {
        if (g_bx_cnt[k] <= 0) continue;
        double *s = g_bx_sbuf[k];
        for (int q = 0; q < g_bx_cnt[k]; q++) {
            int id = g_bx_ids[k][q];
            memcpy(s + (size_t)q * BX_W, g_eb_tab + 1 + BT_W * (size_t)id, BT_W * sizeof(double));
            s[(size_t)q * BX_W + BT_W] = g_eb[id];
        }
        MPI_Isend(s, g_bx_cnt[k] * BX_W, MPI_DOUBLE, g_bx_peer[k], 86, g_bx_comm, &rq[nr++]);
        g_bx_msgs++;
    }
    MPI_Waitall(nr, rq, MPI_STATUSES_IGNORE);
    free(rq);
    for (int k = 0; k < g_bx_np; k++)
        for (int q = 0; q < g_bx_rcnt[k]; q++) {
            int id = g_bx_rids[k][q];
            const double *r = g_bx_rbuf[k] + (size_t)q * BX_W;
            memcpy(g_eb_tab + 1 + BT_W * (size_t)id, r, BT_W * sizeof(double));
            g_eb[id] = r[BT_W];
        }
}

/* Exchange the bound table and bounds with the neighbouring ranks (D-086;
   was: an Allreduce of the whole table every step) and update the bounds of
   this rank's blocks; M0 / Mmax from the per-block maxima. */
static void bound_reduce_update(const Domain *d, double dt, int substeps, int heat, int step) {
    bound_exchange(d, substeps);
    bound_update(d, dt, substeps, heat, step);
}

/* Guard (--bound-limit): half the limit reached -> every FP32 block back to
   FP64 and no new approximation; FP64 adds ~1e-16 per step, refinements can
   still scale the bound by up to 1.5x per event (D-065). */
static int g_bound_tripped_fwd(void) { return g_bound_tripped; }
static void bound_guard(const Domain *d, Block *blocks, int step) {
    double now = bound_rel_now();
    int trip = 0;
    static int trace = -1;                                  /* SLHLB_BOUND_TRACE=1: per-step bound */
    if (trace < 0) trace = getenv("SLHLB_BOUND_TRACE") ? 1 : 0;
    if (trace && d->rank == 0) {
        int n32 = 0;
        for (int id = 0; id < d->nb; id++) if (g_eb_tab[1 + BT_W * (size_t)id] > 0.5) n32++;
        printf("BOUND_TRACE step=%d rel=%.6e refined=%d fp32_blocks=%d M=%.4e\n", step, now, g_bound_refined_now, n32, g_eb_tab[0]);
    }
    if (g_tol > 0.0) {
        int left = g_steps_left_now - 1;                    /* steps after this one */
        if (left < 0) left = 0;
        double g = g_tol_amp_log / (step + 1 > 8 ? step + 1 : 8);
        double ex = g * left, rate = g_bound_M0 > 0.0 ? g_tol_d32 / g_bound_M0 : 0.0;
        g_tol_proj = (now + left * rate) * exp(ex < 700.0 ? ex : 700.0) * g_tol_head;
        if (trace && d->rank == 0) printf("TOL_TRACE step=%d proj=%.4e rate=%.3e g=%.4f off=%d\n", step, g_tol_proj, rate, g, g_tol_off);
        if (!g_tol_off && g_tol_proj >= g_tol) { trip = 1; g_tol_off = 1; }
        else if (g_tol_off && g_tol_proj < 0.8 * g_tol && g_bound_limit <= 0.0) {  /* FP32 from the next step */
            g_tol_off = 0; g_bound_tripped = -1; g_tol_switches++;
            if (g_tol_first_on < 0) g_tol_first_on = step + 1;
            return;
        }
    }
    if (g_bound_limit > 0.0 && g_bound_tripped < 0 && now >= 0.5 * g_bound_limit) trip = 1;
    if (!trip) return;
    if (g_tol > 0.0) g_tol_switches++;
    g_bound_tripped = step;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++)
        if (blocks[i].active && blocks[i].approx) {
            blocks[i].approx = 0; blocks[i].err_measured = 0;
            block_apply_resolution(d, &blocks[i]);
            blocks[i].cost_ema /= approx_ratio(blocks[i].approx_kind);
        }
}

/* Test hook (D-061): SLHLB_EMULATE_SLOW=k makes the upper half of each node's
   ranks compute k times slower (busy wait after every kernel pass), standing
   in for the E-cores when testing on a machine without them. Never set on the
   cluster. */
static double g_slow = 1.0;
static void emulate_slow(double t0) {
    if (g_slow <= 1.0) return;
    double until = t0 + g_slow * (MPI_Wtime() - t0);
    while (MPI_Wtime() < until) { }
}

/* Halo exchange of the first nfx fields with the interior cells of every
   block computed while the messages are in flight. The block data is not
   modified (results stay in the scratch buffers) until finish_stage(). */
static void exchange_overlapped(Domain *d, Block *blocks, double dt, PerfState *ps, double *block_time,
                                SolverStats *st, int nfx, int stage, PartUpdate fn) {
    HaloExchange hx;
    double tc = MPI_Wtime();
    ps->halo_bytes += domain_exchange_begin(d, blocks, MAX_LOCAL_BLOCKS, nfx, stage, &hx);
    ps->comm_time += MPI_Wtime() - tc;
    if (g_overlap)
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
            Block *b = &blocks[i];
            if (!b->active) continue;
            double t0 = MPI_Wtime();
            fn(d, b, dt, st, scratch_for(i, b), PART_INTERIOR);
            emulate_slow(t0);
            block_time[i] += MPI_Wtime() - t0;
            tc = MPI_Wtime();
            domain_exchange_progress(&hx);
            ps->comm_time += MPI_Wtime() - tc;
        }
    tc = MPI_Wtime();
    domain_exchange_end(d, blocks, MAX_LOCAL_BLOCKS, &hx);
    ps->comm_time += MPI_Wtime() - tc;
}

/* D-078: scalar workloads swap the result buffer in instead of copying it
   back (SLHLB_NOSWAP=1 restores the copy, for the bit-identity check). */
static int g_kswap = 1;

/* D-080: Navier-Stokes error study.
   --series-every K  every K steps, the sampled fields are appended to
                     <ref-out>.series, or compared with <ref-in>.series
                     (line SERIES step linf l2 rmax);
   --perturb S:delta at the start of step S, delta * xi is added to every
                     interior value, xi in [-1, 1] a hash of block id,
                     field and cell (the same in every decomposition). */
static int g_series_every = 0, g_perturb_step = -1;
static double g_perturb_delta = 0.0;
static int g_perturb_uniform = 0;        /* --perturb S:delta:u adds delta everywhere */
extern double g_shadow_dmax;
static double xi_hash(unsigned id, unsigned f, unsigned i, unsigned j) {
    unsigned long long x = ((unsigned long long)id << 40) ^ ((unsigned long long)f << 32) ^ ((unsigned long long)j << 16) ^ i;
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return (double)(x >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}
static void apply_perturbation(Block *blocks, double delta) {
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active) continue;
        block_sync64(b);
        int n = b->n;
        size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
        for (int k = 0; k < b->nf; k++)
            for (int j = 1; j <= n; j++)
                for (int q = 1; q <= n; q++)
                    b->f[k * fs + (size_t)j * FSTRIDE(n) + q] += delta * (g_perturb_uniform ? 1.0 : xi_hash((unsigned)b->id, k, q, j));
        block_sync32(b);
    }
}
static void finish_block(Domain *d, Block *b, int i, double dt, double *block_time, SolverStats *st, PartUpdate fn) {
    double t0 = MPI_Wtime();
    int swap = g_kswap && d->workload != WORKLOAD_NAVIER;
    fn(d, b, dt, st, scratch_for(i, b), (g_overlap ? PART_RING : PART_ALL) | (swap ? PART_NOPUT : 0));
    if (swap) solver_commit_swap(b, &g_scratch[i], &g_scratch_len[i]);
    emulate_slow(t0);
    block_time[i] += MPI_Wtime() - t0;
}

static void solve_substep(Domain *d, Block *blocks, double dt, PerfState *ps,
                          double *block_time, int do_shadow, SolverStats *st) {
    PartUpdate first = (d->workload == WORKLOAD_NAVIER) ? ns_velocity_update_part
                     : (d->workload == WORKLOAD_ADVDIFF) ? adv_update_part : heat_update_part;
    exchange_overlapped(d, blocks, dt, ps, block_time, st, d->nf, 0, first);

    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active) continue;
        /* do_shadow: 0 none, 1 unmeasured blocks only, 2 + coarse blocks, 3 + FP32 blocks */
        int sample = (do_shadow >= 1 && !b->err_measured) || do_shadow == 3
                  || (do_shadow == 2 && b->approx_kind != APPROX_FP32);
        if (b->approx && sample) {
            double ts = MPI_Wtime();
            int mode = (!b->err_measured && b->fine0) ? SHADOW_FINE0 : SHADOW_LINEAR;
            if (g_shadow_debug) {                     /* all variants, for D-038 */
                for (int m = 0; m < 3; m++) {
                    b->shadow = NULL;
                    if (block_make_shadow(b, m) == 0) shadow_step(d, b, dt);
                    dbg_shadow[i][m] = b->shadow; dbg_n[i] = b->shadow_n;
                }
                b->shadow = dbg_shadow[i][mode]; dbg_shadow[i][mode] = NULL;
            } else if (block_make_shadow(b, mode) == 0) {
                /* FP32 block (D-063): also one coarse step from the same FP64
                   state, compared with the FP64 reference below */
                double *probe = NULL;
                int nc = b->n / 2;
                if (b->f32 && nc >= 4) probe = restrict_with_ghosts(b->shadow, b->n, b->nf);
                shadow_step(d, b, dt);
                if (probe) {
                    Block pb = *b; pb.f = probe; pb.n = nc; pb.f32 = NULL; pb.shadow = NULL; pb.fine0 = NULL;
                    step_copy(d, &pb, dt);
                    size_t cnt = (size_t)b->nf * FSTRIDE(b->n) * FSTRIDE(b->n);
                    pb.shadow = malloc(cnt * sizeof(double));
                    if (pb.shadow) {
                        memcpy(pb.shadow, b->shadow, cnt * sizeof(double));
                        pb.shadow_n = b->n;
                        double e = block_shadow_error(&pb, d->workload != WORKLOAD_NAVIER ? 1 : 2);   /* frees pb.shadow */
                        if (e >= 0.0) {
                            b->err_probe = e;
                            ps->err_k_sum[APPROX_COARSE] += e; ps->err_k_n[APPROX_COARSE] += 1.0;
                            ps->probes++;
                        }
                    }
                    free(probe);
                }
            }
            dbg_first[i] = !b->err_measured;
            free(b->fine0); b->fine0 = NULL;           /* used once */
            ps->shadow_time += MPI_Wtime() - ts;
            b->shadow_t += MPI_Wtime() - ts;
        }
        finish_block(d, b, i, dt, block_time, st, first);
    }
    if (d->workload == WORKLOAD_NAVIER) {
        exchange_overlapped(d, blocks, dt, ps, block_time, st, 2, 1, ns_pressure_update_part);
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++)
            if (blocks[i].active) finish_block(d, &blocks[i], i, dt, block_time, st, ns_pressure_update_part);
    }
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active) continue;
        if (b->approx) { ps->approx_block_steps += 1.0; ps->apx_band[ps->carbon_band] += 1.0; ps->apx_kind_steps[b->approx_kind] += 1.0; }
        if (b->shadow && g_shadow_debug) {
            int nfc = d->workload != WORKLOAD_NAVIER ? 1 : 2;
            double em[3];
            double *keep = b->shadow;
            for (int m = 0; m < 3; m++) {
                if (dbg_shadow[i][m]) { b->shadow = dbg_shadow[i][m]; b->shadow_n = dbg_n[i]; em[m] = block_shadow_error(b, nfc); dbg_shadow[i][m] = NULL; }
                else em[m] = -1.0;
            }
            b->shadow = keep; b->shadow_n = dbg_n[i];
            double ek = -1.0;
            {   /* the kept one is not freed yet: measure without freeing */
                double *cp = malloc((size_t)b->nf * FSTRIDE(dbg_n[i]) * FSTRIDE(dbg_n[i]) * sizeof(double));
                memcpy(cp, keep, (size_t)b->nf * FSTRIDE(dbg_n[i]) * FSTRIDE(dbg_n[i]) * sizeof(double));
                b->shadow = cp; ek = block_shadow_error(b, nfc); b->shadow = keep;
                printf("SHADOW_NORM block=%d cells=%d rms_ref=%.4e rms_diff=%.4e\n", b->id, b->n * b->n,
                       sqrt(g_shadow_last_den / (b->n * b->n)), sqrt(g_shadow_last_num / (b->n * b->n)));
            }
            for (int m = 0; m < 3; m++) if (em[m] < 0.0) em[m] = ek;
            printf("SHADOW_DEBUG rank=%d block=%d first=%d inject=%.4e linear=%.4e fine0=%.4e\n",
                   d->rank, b->id, dbg_first[i], em[0], em[1], em[2]);
        }
        if (b->shadow) {
            double e = block_shadow_error(b, d->workload != WORKLOAD_NAVIER ? 1 : 2);
            if (e >= 0.0) {
                ps->err_sum += e; ps->err_samples++; if (e > ps->err_max) ps->err_max = e;
                ps->err_k_sum[b->approx_kind] += e; ps->err_k_n[b->approx_kind] += 1.0;
                b->err_measured = 1; b->err_last = e;
                if (ps->err_limit > 0.0 && e > ps->err_limit) ps->err_over_limit += 1.0;
            }
        }
    }
}

/* ============================================================ validation */
/* Ghia, Ghia & Shin (1982), J. Comput. Phys. 48:387-411, Re = 100:
   u along the vertical centreline x = 0.5, v along the horizontal y = 0.5. */
static const double GHIA_Y[] = {0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547};
static const double GHIA_U[] = {0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717};
static const double GHIA_X[] = {0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625};
static const double GHIA_V[] = {-0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454, 0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233};
#define GHIA_N 15

/* Gather field k of all (uniform-resolution) blocks into a G x G array on rank 0. */
static double *gather_field(const Domain *d, Block *blocks, int k, int rank) {
    int n = d->base_n, G = d->M * n;
    double *g = NULL;
    if (rank == 0) g = calloc((size_t)G * G, sizeof(double));
    double *buf = malloc((size_t)n * n * sizeof(double));
    for (int id = 0; id < d->nb; id++) {
        int owner = d->owner[id];
        if (rank == owner && rank != 0) {
            int li = local_index_of(blocks, MAX_LOCAL_BLOCKS, id);
            for (int j = 1; j <= n; j++) for (int i = 1; i <= n; i++) buf[(j - 1) * n + i - 1] = FAT(&blocks[li], k, i, j);
            MPI_Send(buf, n * n, MPI_DOUBLE, 0, 500 + id, MPI_COMM_WORLD);
        } else if (rank == 0) {
            if (owner == 0) {
                int li = local_index_of(blocks, MAX_LOCAL_BLOCKS, id);
                for (int j = 1; j <= n; j++) for (int i = 1; i <= n; i++) buf[(j - 1) * n + i - 1] = FAT(&blocks[li], k, i, j);
            } else {
                MPI_Recv(buf, n * n, MPI_DOUBLE, owner, 500 + id, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            int bx = id % d->M, by = id / d->M;
            for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) g[(size_t)(by * n + j) * G + bx * n + i] = buf[j * n + i];
        }
    }
    free(buf);
    return g;
}

/* Bilinear interpolation of a cell-centred G x G field at (x, y). */
static double sample(const double *g, int G, double x, double y) {
    double fx = x * G - 0.5, fy = y * G - 0.5;
    int i = (int)floor(fx), j = (int)floor(fy);
    if (i < 0) i = 0;
    if (j < 0) j = 0;
    if (i > G - 2) i = G - 2;
    if (j > G - 2) j = G - 2;
    double ax = fx - i, ay = fy - j;
    return (1 - ax) * (1 - ay) * g[(size_t)j * G + i] + ax * (1 - ay) * g[(size_t)j * G + i + 1]
         + (1 - ax) * ay * g[(size_t)(j + 1) * G + i] + ax * ay * g[(size_t)(j + 1) * G + i + 1];
}

/* Final fields for the end-to-end accuracy check (D-044): every block's
   heat T or Navier (u, v) on a common grid of c x c cells per block
   (restricted average from finer blocks, conservative linear prolongation
   from coarser ones; ghosts must be current), gathered on rank 0 as
   [block id][field][c][c]. Returns the array on rank 0, NULL elsewhere. */
static double *final_fields(const Domain *d, Block *blocks, int rank, int size, int c, int nfc) {
    int per = 1 + nfc * c * c, cnt = 0;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) cnt++;
    double *buf = malloc((size_t)(cnt > 0 ? cnt : 1) * per * sizeof(double));
    double *tmp = malloc((size_t)FSTRIDE(c) * FSTRIDE(c) * sizeof(double));
    int k = 0;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active) continue;
        double *o = buf + (size_t)k * per;
        o[0] = b->id;
        int n = b->n;
        size_t fsn = (size_t)FSTRIDE(n) * FSTRIDE(n);
        double *f64 = NULL;
        if (b->f32) {                     /* D-080: mid-run samples of FP32 blocks */
            f64 = malloc((size_t)nfc * fsn * sizeof(double));
            for (size_t q = 0; q < (size_t)nfc * fsn; q++) f64[q] = b->f32[q];
        }
        for (int f = 0; f < nfc; f++) {
            const double *src = (f64 ? f64 : b->f) + (size_t)f * fsn;
            double *dst = o + 1 + (size_t)f * c * c;
            if (n >= c) {
                int r = n / c;
                for (int j = 0; j < c; j++)
                    for (int q = 0; q < c; q++) {
                        double s = 0.0;
                        for (int jj = 0; jj < r; jj++)
                            for (int ii = 0; ii < r; ii++) s += src[(size_t)(j * r + jj + 1) * FSTRIDE(n) + q * r + ii + 1];
                        dst[j * c + q] = s / (r * r);
                    }
            } else {
                prolong_field(src, n, tmp, c / n, 1);
                for (int j = 0; j < c; j++) memcpy(dst + (size_t)j * c, tmp + (size_t)(j + 1) * FSTRIDE(c) + 1, (size_t)c * sizeof(double));
            }
        }
        free(f64);
        k++;
    }
    free(tmp);
    int mine = cnt * per;
    int *counts = NULL, *displs = NULL;
    double *all = NULL;
    if (rank == 0) { counts = malloc(size * sizeof(int)); displs = malloc(size * sizeof(int)); }
    MPI_Gather(&mine, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        long tot = 0;
        for (int r = 0; r < size; r++) { displs[r] = (int)tot; tot += counts[r]; }
        all = malloc((size_t)(tot > 0 ? tot : 1) * sizeof(double));
    }
    MPI_Gatherv(buf, mine, MPI_DOUBLE, all, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    free(buf);
    double *grid = NULL;
    if (rank == 0) {
        grid = calloc((size_t)d->nb * nfc * c * c, sizeof(double));
        long tot = displs[size - 1] + counts[size - 1];
        for (long q = 0; q + per <= tot; q += per) {
            int id = (int)all[q];
            if (id >= 0 && id < d->nb) memcpy(grid + (size_t)id * nfc * c * c, all + q + 1, (size_t)nfc * c * c * sizeof(double));
        }
        free(all); free(counts); free(displs);
    }
    return grid;
}

static int run_validation(const char *which, int M, int base_n, double t_end, int rank, int size) {
    int ghia = (strcmp(which, "ghia") == 0), adv = (strcmp(which, "advdiff") == 0);
    Domain d;
    domain_init(&d, M, base_n, 0, ghia ? WORKLOAD_NAVIER : adv ? WORKLOAD_ADVDIFF : WORKLOAD_HEAT, rank, size);
    /* advdiff (D-072): the Gaussian starts at (0.3, 0.3) and is carried by
       (ADV_U, ADV_V); the exact solution of the PDE is the advected, diffused
       Gaussian. First-order upwind adds numerical diffusion ~ |a| dx / 2, so
       the error falls ~linearly with dx (checked at several grids). */
    const double xc0 = adv ? 0.3 : 0.5, yc0 = adv ? 0.3 : 0.5;
    Block *blocks = calloc(MAX_LOCAL_BLOCKS, sizeof(Block));
    if (domain_create_blocks(&d, blocks, MAX_LOCAL_BLOCKS) < 0) { if (rank == 0) fprintf(stderr, "too many blocks per rank\n"); return 1; }
    const double s0 = 0.05;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        Block *b = &blocks[i];
        if (!b->active) continue;
        solver_init_block(&d, b);
        if (!ghia) {                                     /* Gaussian, amplitude 1, centred */
            for (int j = 1; j <= b->n; j++) for (int q = 1; q <= b->n; q++) {
                double x = (b->bx + (q - 0.5) / b->n) / M, y = (b->by + (j - 0.5) / b->n) / M;
                FAT(b, 0, q, j) = exp(-((x - xc0) * (x - xc0) + (y - yc0) * (y - yc0)) / (2 * s0 * s0));
            }
        }
    }
    domain_sync_tables(&d, blocks, MAX_LOCAL_BLOCKS, NULL);
    double dt = solver_dt(&d, base_n), t = 0.0, t0 = MPI_Wtime();
    long steps = 0;
    PerfState ps; memset(&ps, 0, sizeof(ps));
    double *bt = calloc(MAX_LOCAL_BLOCKS, sizeof(double));
    if (rank == 0) printf("  [validate %s] grid %dx%d (%d blocks/side x %d), dt=%.3e, t_end=%.4f\n", which, M * base_n, M * base_n, M, base_n, dt, t_end);
    while (t < t_end - 1e-15) {
        double h = (t + dt > t_end) ? t_end - t : dt;
        solve_substep(&d, blocks, h, &ps, bt, 0, NULL);
        t += h; steps++;
        if (ghia && rank == 0 && steps % 5000 == 0) { printf("    t=%.2f\n", t); fflush(stdout); }
    }
    domain_exchange(&d, blocks, MAX_LOCAL_BLOCKS, d.nf, 0);
    double wall = MPI_Wtime() - t0;
    int G = M * base_n;
    if (ghia) {
        double *U = gather_field(&d, blocks, 0, rank), *V = gather_field(&d, blocks, 1, rank);
        double ds = 0.0, dc = 0.0;
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) ns_divergence(&d, &blocks[i], &ds, &dc);
        double gds = 0.0, gdc = 0.0;
        MPI_Reduce(&ds, &gds, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&dc, &gdc, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            mkdir("results", 0755);
            FILE *fp = fopen("results/ghia_validation.csv", "w");
            if (fp) fprintf(fp, "profile,coord,ghia,simulated\n");
            double su = 0, mu = 0, sv = 0, mv = 0;
            for (int k = 0; k < GHIA_N; k++) {
                double u = sample(U, G, 0.5, GHIA_Y[k]), v = sample(V, G, GHIA_X[k], 0.5);
                double eu = fabs(u - GHIA_U[k]), ev = fabs(v - GHIA_V[k]);
                su += eu * eu; sv += ev * ev;
                if (eu > mu) mu = eu;
                if (ev > mv) mv = ev;
                if (fp) fprintf(fp, "u(x=0.5),%.4f,%.5f,%.5f\nv(y=0.5),%.4f,%.5f,%.5f\n", GHIA_Y[k], GHIA_U[k], u, GHIA_X[k], GHIA_V[k], v);
            }
            if (fp) fclose(fp);
            printf("METRIC_VALIDATION: ghia\nMETRIC_GRID: %d\nMETRIC_SIM_TIME: %.3f\nMETRIC_STEPS: %ld\nMETRIC_WALL_TIME: %.3f\n", G, t, steps, wall);
            printf("METRIC_GHIA_U_RMS_ERR: %.5f\nMETRIC_GHIA_U_MAX_ERR: %.5f\n", sqrt(su / GHIA_N), mu);
            printf("METRIC_GHIA_V_RMS_ERR: %.5f\nMETRIC_GHIA_V_MAX_ERR: %.5f\n", sqrt(sv / GHIA_N), mv);
            printf("METRIC_WORKLOAD_DIVERGENCE: %.6e\n", gdc > 0 ? gds / gdc : 0.0);
            printf("  wrote results/ghia_validation.csv\n");
        }
        free(U); free(V);
    } else {
        double *T = gather_field(&d, blocks, 0, rank);
        if (rank == 0) {
            double kap = adv ? ADV_KAPPA : HEAT_KAPPA;
            double s2 = s0 * s0 + 2.0 * kap * t, num = 0, den = 0, mx = 0;
            double xc = xc0 + (adv ? ADV_U * t : 0.0), yc = yc0 + (adv ? ADV_V * t : 0.0);
            for (int j = 0; j < G; j++) for (int i = 0; i < G; i++) {
                double x = (i + 0.5) / G, y = (j + 0.5) / G;
                double ex = (s0 * s0 / s2) * exp(-((x - xc) * (x - xc) + (y - yc) * (y - yc)) / (2 * s2));
                double e = T[(size_t)j * G + i] - ex;
                num += e * e; den += ex * ex;
                if (fabs(e) > mx) mx = fabs(e);
            }
            printf("METRIC_VALIDATION: %s\nMETRIC_GRID: %d\nMETRIC_SIM_TIME: %.6f\nMETRIC_STEPS: %ld\nMETRIC_WALL_TIME: %.3f\n", adv ? "advdiff" : "heat", G, t, steps, wall);
            printf("METRIC_%s_L2_REL_ERR: %.6e\nMETRIC_%s_MAX_ABS_ERR: %.6e\n", adv ? "ADVDIFF" : "HEAT", sqrt(num / den), adv ? "ADVDIFF" : "HEAT", mx);
        }
        free(T);
    }
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) block_free(&blocks[i]);
    free(blocks); free(bt); domain_free(&d);
    return 0;
}

/* ================================================================== main */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm node_comm;
    int node_rank = 0;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &node_rank);
    {
        int node_size = 1;
        MPI_Comm_size(node_comm, &node_size);
        const char *es = getenv("SLHLB_EMULATE_SLOW");
        if (es && atof(es) > 1.0 && node_rank >= node_size / 2) g_slow = atof(es);
    }

    enum Balancer balancer = BALANCER_PROPOSED;
    enum Workload workload = WORKLOAD_HEAT;
    int num_steps = 40, substeps = STEPS_PER_CYCLE, zoltan_interval = 1;
    int M = 0, base_n = 128, base_n_given = 0, lmax = 2, lock_alpha = 0, seed_given = 0;
    int hysteresis = 1;
    double err_budget = 0.01;
    const char *ref_out = NULL, *ref_in = NULL;
    unsigned seed = 0;
    double alpha_override = -1.0, err_limit = 0.02, val_t_end = -1.0;
    const char *trace_path = DEFAULT_TRACE, *validate = NULL;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int more = (i + 1 < argc);
        if (!strcmp(a, "--balancer") && more) {
            const char *m = argv[++i];
            for (int k = 0; k < 6; k++) if (!strcmp(m, balancer_names[k])) balancer = (enum Balancer)k;
        } else if (!strcmp(a, "--workload") && more) {
            const char *w = argv[++i];
            workload = (!strcmp(w, "navier") || !strcmp(w, "navier-stokes") || !strcmp(w, "ns")) ? WORKLOAD_NAVIER
                     : (!strcmp(w, "advdiff") || !strcmp(w, "advection-diffusion")) ? WORKLOAD_ADVDIFF : WORKLOAD_HEAT;
        } else if (!strcmp(a, "--steps") && more) num_steps = atoi(argv[++i]);
        else if (!strcmp(a, "--substeps") && more) { substeps = atoi(argv[++i]); if (substeps < 1) substeps = 1; }
        else if (!strcmp(a, "--alpha") && more) alpha_override = atof(argv[++i]);
        else if (!strcmp(a, "--lock-alpha")) lock_alpha = 1;
        else if (!strcmp(a, "--seed") && more) { seed = (unsigned)strtoul(argv[++i], NULL, 10); seed_given = 1; }
        else if (!strcmp(a, "--zoltan-interval") && more) { zoltan_interval = atoi(argv[++i]); if (zoltan_interval < 1) zoltan_interval = 1; }
        else if (!strcmp(a, "--blocks-per-side") && more) M = atoi(argv[++i]);
        else if (!strcmp(a, "--block-cells") && more) { base_n = atoi(argv[++i]); base_n_given = 1; }
        else if (!strcmp(a, "--max-level") && more) lmax = atoi(argv[++i]);
        else if (!strcmp(a, "--error-limit") && more) err_limit = atof(argv[++i]);
        else if (!strcmp(a, "--carbon-trace") && more) trace_path = argv[++i];
        else if (!strcmp(a, "--validate") && more) validate = argv[++i];
        else if (!strcmp(a, "--t-end") && more) val_t_end = atof(argv[++i]);
        else if (!strcmp(a, "--hysteresis") && more) hysteresis = atoi(argv[++i]);
        else if (!strcmp(a, "--error-budget") && more) err_budget = atof(argv[++i]);
        else if (!strcmp(a, "--noise-gate") && more) g_noise_k = atof(argv[++i]);
        else if (!strcmp(a, "--overlap") && more) g_overlap = atoi(argv[++i]) != 0;
        else if (!strcmp(a, "--aggregate") && more) g_halo_aggregate = atoi(argv[++i]) != 0;
        else if (!strcmp(a, "--halo-compress") && more) {
            const char *v = argv[++i];
            g_halo_compress = !strcmp(v, "fp32") ? HALO_FP32 : (!strcmp(v, "q16") ? HALO_Q16 : HALO_RAW);
        }
        else if (!strcmp(a, "--fused-collectives") && more) g_fused = atoi(argv[++i]) != 0;
        else if (!strcmp(a, "--sync-every") && more) { g_sync_every = atoi(argv[++i]) > 1 ? atoi(argv[i]) : 1; g_sync_given = 1; }   /* D-085 */
        else if (!strcmp(a, "--learner") && more) {
            const char *v = argv[++i];
            g_learner = !strcmp(v, "ac") ? LEARNER_AC : (!strcmp(v, "model") ? LEARNER_MODEL : LEARNER_SELECT);
        }
        else if (!strcmp(a, "--bound")) g_bound = 1;
        else if (!strcmp(a, "--tolerance") && more) { g_tol = atof(argv[++i]); g_bound = 1; g_tol_off = 1; g_bound_tripped = 0; }
        else if (!strcmp(a, "--tolerance-headroom") && more) { g_tol_head = atof(argv[++i]); if (g_tol_head <= 0.0) g_tol_head = 1.0; }
        else if (!strcmp(a, "--placement") && more) g_placement_speed = !strcmp(argv[++i], "speed");
        else if (!strcmp(a, "--carbon-fidelity") && more) {
            if (!parse_cfid(argv[++i])) { fprintf(stderr, "--carbon-fidelity needs K_clean,K_mid,K_dirty\n"); MPI_Abort(MPI_COMM_WORLD, 4); }
            g_cfid_on = 1; g_approx_kind = APPROX_AUTO;   /* coarse items, reserve and demotion of auto */
        }
        else if (!strcmp(a, "--bound-limit") && more) { g_bound_limit = atof(argv[++i]); g_bound = 1; }
        else if (!strcmp(a, "--plan-model") && more) g_plan_legacy = !strcmp(argv[++i], "legacy");
        else if (!strcmp(a, "--approx-kind") && more) {
            const char *v = argv[++i];
            g_approx_kind = !strcmp(v, "coarse") ? APPROX_COARSE : (!strcmp(v, "auto") ? APPROX_AUTO : APPROX_FP32);
        }
        else if (!strcmp(a, "--ref-out") && more) ref_out = argv[++i];
        else if (!strcmp(a, "--ref-in") && more) ref_in = argv[++i];
        else if (!strcmp(a, "--series-every") && more) g_series_every = atoi(argv[++i]);
        else if (!strcmp(a, "--perturb") && more) {
            char md = 'r';
            if (sscanf(argv[++i], "%d:%lf:%c", &g_perturb_step, &g_perturb_delta, &md) < 2) { fprintf(stderr, "--perturb needs STEP:DELTA[:u]\n"); MPI_Abort(MPI_COMM_WORLD, 4); }
            g_perturb_uniform = (md == 'u');
        }
        else if (!strcmp(a, "--ablation") && more) {
            const char *v = argv[++i];
            for (int q = 0; q < N_ABLATIONS; q++) if (!strcmp(v, ablation_names[q])) g_ablation = q;
        }
    }
    const char *ve = getenv("SLHLB_VERBOSE");
    g_verbose = (ve && atoi(ve) == 1);
    const char *ha = getenv("SLHLB_HALO_ALL");              /* test hook (D-068): never on the cluster */
    g_halo_all = (ha && atoi(ha) == 1);
    /* Denormals (D-069): flushed to zero in hardware by default (MXCSR FTZ +
       DAZ), the usual HPC setting: Navier's decaying far field makes them,
       and they ran E-core kernels up to 4.4x slower. SLHLB_FTZ=0 restores
       IEEE gradual underflow (runs before D-069). Diagnosis switches (D-068):
       SLHLB_HALO_NOSNAP=1 no zero snap; SLHLB_DENORM_SAMPLE=1 count
       denormals per block every 8 steps. */
    const char *hn = getenv("SLHLB_HALO_NOSNAP");
    g_halo_nosnap = (hn && atoi(hn) == 1);
    { const char *ns = getenv("SLHLB_NOSWAP"); if (ns && atoi(ns) == 1) g_kswap = 0; }
    { const char *se = getenv("SLHLB_SYNC_EVERY"); if (se && atoi(se) >= 1) { g_sync_every = atoi(se); g_sync_given = 1; } }
    const char *fz = getenv("SLHLB_FTZ");
    int ftz = !(fz && atoi(fz) == 0);
    g_ftz = ftz;
#if defined(__SSE__) || defined(__x86_64__)
    if (ftz) _mm_setcsr(_mm_getcsr() | 0x8040);
#else
    ftz = 0;
#endif
    const char *dsm = getenv("SLHLB_DENORM_SAMPLE");
    int denorm_sample = (dsm && atoi(dsm) == 1);
    const char *sd = getenv("SLHLB_SHADOW_DEBUG");
    g_shadow_debug = (sd && atoi(sd) == 1);

    if (validate) {
        if (M <= 0) M = 4;
        int n = base_n_given ? base_n : 32;               /* default validation grid 128x128 */
        double t_end = val_t_end > 0 ? val_t_end : (!strcmp(validate, "ghia") ? 25.0 : !strcmp(validate, "advdiff") ? 0.2 : 0.002);
        int rc = run_validation(validate, M, n, t_end, rank, size);
        MPI_Finalize();
        return rc;
    }

    if (!seed_given) {
        const char *se = getenv("SLHLB_SEED");
        seed = se ? (unsigned)strtoul(se, NULL, 10) : (unsigned)time(NULL);
    }
    MPI_Bcast(&seed, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    srand(seed + 1000003u * (unsigned)rank);

    /* Domain: about 3 blocks per rank on a square block grid. */
    if (M <= 0) { M = (int)ceil(sqrt(3.0 * size)); if (M < 2) M = 2; }
    Domain dom;
    domain_init(&dom, M, base_n, lmax, workload, rank, size);
    Block *blocks = calloc(MAX_LOCAL_BLOCKS, sizeof(Block));
    double t_cal = MPI_Wtime();
    double *place_w = g_placement_speed ? calibrate_speed(&dom, size) : NULL;   /* D-067 */
    t_cal = g_placement_speed ? MPI_Wtime() - t_cal : 0.0;
    if (domain_create_blocks_w(&dom, blocks, MAX_LOCAL_BLOCKS, place_w) < 0) {
        if (rank == 0) fprintf(stderr, "ERROR: more than %d blocks per rank\n", MAX_LOCAL_BLOCKS);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    if (place_w && rank == 0) {
        double wmin = 1e30, wmax = 0.0;
        for (int r = 0; r < size; r++) { if (place_w[r] < wmin) wmin = place_w[r]; if (place_w[r] > wmax) wmax = place_w[r]; }
        printf("  [placement] speed: slowest rank = %.2f x the fastest\n", wmax > 0.0 ? wmin / wmax : 0.0);
        printf("PLACEMENT_WEIGHTS");
        for (int r = 0; r < size; r++) printf(" %.3f", wmax > 0.0 ? place_w[r] / wmax : 0.0);
        printf("\n");
    }
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) solver_init_block(&dom, &blocks[i]);
    domain_sync_tables(&dom, blocks, MAX_LOCAL_BLOCKS, NULL);
    /* Characteristic scale for the error floor (D-038): lid speed for the
       cavity; global RMS of the initial temperature for heat / advdiff. */
    if (workload != WORKLOAD_NAVIER) {
        double s2[2] = {0.0, 0.0}, g2[2];
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
            Block *b = &blocks[i];
            if (!b->active) continue;
            for (int j = 1; j <= b->n; j++) for (int q = 1; q <= b->n; q++) s2[0] += FAT(b, 0, q, j) * FAT(b, 0, q, j);
            s2[1] += (double)b->n * b->n;
        }
        MPI_Allreduce(s2, g2, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        solver_set_error_scale(g2[1] > 0 ? sqrt(g2[0] / g2[1]) : 1.0);
    } else {
        solver_set_error_scale(1.0);
    }

    CarbonTrace trace;
    if (carbon_load(&trace, trace_path, rank) != 0) {
        if (rank == 0) fprintf(stderr, "ERROR: cannot read carbon trace %s (real data required)\n", trace_path);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    /* Trace window per seed, spread over the whole trace (seeds 1000+trial
       used to give neighbouring windows with the same grid conditions). Every
       balancer of a trial sees the same window. */
    int trace_offset = (int)((seed * 7919u) % (unsigned)trace.n);

    if (rank == 0) {
        printf("SL-HLB v6 | balancer=%-10s | workload=%-6s | ranks=%d | steps=%d | seed=%u\n",
               balancer_names[balancer], workload_names[workload], size, num_steps, seed);
        printf("  [domain] %dx%d blocks, %d cells/block at level 0, max level %d (finest grid %d^2)\n",
               M, M, base_n, lmax, M * (base_n << lmax));
        printf("  [approx] kind %s\n", approx_kind_names[g_approx_kind]);
        printf("  [carbon] %s: %d points, quartiles %.0f / %.0f / %.0f gCO2/kWh, start index %d\n",
               trace_path, trace.n, trace.p25, trace.p50, trace.p75, trace_offset);
        fflush(stdout);
    }
    init_topology(size, rank, node_comm);

    EnergyMeter meter;
    int rapl_domains = (node_rank == 0) ? energy_init(&meter) : 0;
    double carbon_g = 0.0;

    if (balancer == BALANCER_HYBRID_AI && rank == 0) {
        if (g_learner == LEARNER_AC) ai_engine_init(RL_MODEL_PATH);
        else if (g_learner == LEARNER_MODEL) calib_init(CALIB_STATE_PATH, CALIB_EXPLORE);
    }
    if (balancer == BALANCER_HYBRID_AI && g_learner == LEARNER_SELECT)    /* collective */
        select_init(rank, SELECT_STATE_PATH, workload, size, M, g_net_bw > 30e6);   /* fast/slow network */

    PerfState ps;
    memset(&ps, 0, sizeof(ps));
    ps.alpha = 1.0; ps.alpha_min = 1.0; ps.alpha_max = 3.5; ps.err_limit = err_limit;
    ps.budget_factor = 1.0;
    g_load_var = calloc(size, sizeof(double));
    int imb_streak = 0;
    if (alpha_override > 0.0) {
        ps.alpha = alpha_override;
        if (lock_alpha) { ps.alpha_min = ps.alpha_max = alpha_override; ps.alpha_locked = 1; }
    }

    double heat_initial = 0.0, heat_injected = 0.0;
    if (workload == WORKLOAD_HEAT)
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) heat_initial += heat_total(&dom, &blocks[i]);

    FILE *telemetry = NULL;
    if (rank == 0) {
        mkdir("results", 0755);
        telemetry = fopen("results/telemetry.csv", "w");
        if (telemetry) fprintf(telemetry, "step,carbon_intensity,state,alpha,approx_err,migrations,approximations,max_cells\n");
    }

    RankInfo *info = malloc((size_t)size * sizeof(RankInfo));
    double *bt = malloc(((size_t)2 * dom.nb + 1 + BT_W * (size_t)dom.nb) * sizeof(double));   /* block table (D-061) + bound (D-065) */
    g_bt_cost = malloc((size_t)dom.nb * sizeof(double));
    g_bt_n = malloc((size_t)dom.nb * sizeof(int));
    g_bt_dom = &dom;
    g_free_blocks = calloc((size_t)size, sizeof(double));
    g_eb = calloc((size_t)dom.nb, sizeof(double));                    /* D-065 */
    g_eb_tab = calloc(1 + BT_W * (size_t)dom.nb, sizeof(double));
    g_err_kind[APPROX_COARSE] = 0.5 * err_limit;
    g_face_bytes = 8.0 * substeps * (workload == WORKLOAD_NAVIER ? 5.0 : 1.0);   /* (u,v,p) + (u,v) per substep */
    double *ext = malloc((size_t)size * EXT * sizeof(double));
    long gathered_migrations = 0;
    int *nblocks_int = malloc((size_t)size * sizeof(int));
    double *pressures = malloc((size_t)size * sizeof(double));
    double *block_time = calloc(MAX_LOCAL_BLOCKS, sizeof(double));
    ZoltanContext *zctx = NULL;
    if (balancer == BALANCER_ZOLTAN && zoltan_available())
        if (zoltan_context_create(&zctx, rank, size) != 0) zctx = NULL;

    double wall_start = 0.0, cycle_mark = MPI_Wtime(), ci_sum = 0.0;
    int ci_steps = 0, warmup_migrations = 0;
    SolverStats sstats = {0.0, 0.0};

    FILE *series_f = NULL;
    if (g_series_every > 0 && rank == 0 && (ref_out || ref_in)) {
        char sp[1024];
        snprintf(sp, sizeof sp, "%s.series", ref_out ? ref_out : ref_in);
        series_f = fopen(sp, ref_out ? "wb" : "rb");
        if (!series_f) printf("SERIES file %s cannot be opened\n", sp);
    }
    if (g_sync_every > 1 && (balancer == BALANCER_HYBRID_AI || (g_approx_kind == APPROX_AUTO && !g_cfid_on) || !g_fused)) {
        if (rank == 0 && g_sync_given) printf("[!] --sync-every is not supported with hybrid-ai, --approx-kind auto or unfused collectives; using 1\n");
        g_sync_every = 1;
    }
    if (rank == 0) printf("METRIC_SYNC_EVERY: %d\n", g_sync_every);
    for (int step = 0; step < num_steps; step++) {
        if (!g_fused || step == WARMUP_STEPS) MPI_Barrier(MPI_COMM_WORLD);   /* fused: only to align the timer */
        /* D-085: decisions, regrid and the table sync on sync steps only (every step during warm-up) */
        int sync_now = g_sync_every <= 1 || step < WARMUP_STEPS || step % g_sync_every == 0;
        if (step == WARMUP_STEPS) {
            wall_start = MPI_Wtime();
            g_tm_on = 1; g_tm_last = wall_start; g_tm_cur = TM_LOOP;
            warmup_migrations = ps.migrations;
            ps.compute_time = ps.comm_time = ps.shadow_time = ps.cell_updates = 0.0;
            ps.halo_bytes = ps.total_bytes = ps.approx_block_steps = 0.0;
            ps.migrations = ps.approximations = 0;
            ps.approx_refused = ps.approx_reverts = ps.budget_restores = 0; ps.err_over_limit = 0.0;
            ps.apx_band[0] = ps.apx_band[1] = ps.apx_band[2] = 0.0;
            ps.apx_kind_steps[0] = ps.apx_kind_steps[1] = 0.0;
            ps.apx_kind_count[0] = ps.apx_kind_count[1] = ps.apx_kind_count[2] = 0;
            ps.carbon_held = 0;
            ps.e_band[0] = ps.e_band[1] = ps.e_band[2] = 0.0; ps.cfid_conversions = 0;
            g_gated = 0;
            g_halo_messages = 0;
            ps.err_sum = ps.err_max = 0.0; ps.err_samples = 0;
            sstats.cells = sstats.residual_sum = 0.0;
            if (rapl_domains > 0) energy_reset(&meter);
            carbon_g = 0.0;
        }

        /* --- carbon-elastic fidelity for this step (D-066) */
        if (g_cfid_on) {
            double ci0 = carbon_at(&trace, trace_offset + step);
            int band0 = (ci0 > trace.p75) ? 2 : (ci0 < trace.p25 ? 0 : 1);
            g_knob = (g_cfid[band0] == CFID_FP64) ? APPROX_FP32 : g_cfid[band0];
            apply_fidelity(&dom, blocks, g_cfid[band0], step, &ps);
            /* coarsening / restoring changes block sizes: neighbours must know
               them before the halo exchange (collective, every rank here) */
            if (g_cfid[0] == APPROX_COARSE || g_cfid[1] == APPROX_COARSE || g_cfid[2] == APPROX_COARSE)
                domain_sync_tables(&dom, blocks, MAX_LOCAL_BLOCKS, NULL);
        }

        if (step == g_perturb_step) apply_perturbation(blocks, g_perturb_delta);   /* D-080 */
        /* --- perturbation event (scenario input, decomposition-independent) */
        tm_mark(TM_SOLVE);
        if (step > 0 && step % INJECT_INTERVAL == 0) {
            int id = event_block(step / INJECT_INTERVAL, dom.nb);
            int li = local_index_of(blocks, MAX_LOCAL_BLOCKS, id);
            if (li >= 0) {
                block_sync64(&blocks[li]);                                 /* FP32 block (D-060) */
                double before = workload == WORKLOAD_HEAT ? heat_total(&dom, &blocks[li]) : 0.0;
                solver_inject_event(&dom, &blocks[li]);
                if (workload == WORKLOAD_HEAT) heat_injected += heat_total(&dom, &blocks[li]) - before;
                block_sync32(&blocks[li]);
                if (blocks[li].f32) blocks[li].bound_pending += 1.0;          /* D-065 */
                blocks[li].bound_m_ok = 0;                                    /* new peak */
                if (blocks[li].fine0) {          /* keep the saved fine reference in step (D-041) */
                    Block fb = blocks[li];
                    fb.f = blocks[li].fine0; fb.n = blocks[li].fine0_n;
                    solver_inject_event(&dom, &fb);
                }
            }
        }

        /* --- PDE sub-steps (measured per block) */
        double dt = solver_dt(&dom, max_res(&dom));
        double bound_m_local = 0.0;                       /* D-065: max |field| at the step start */
        if (g_bound)
            for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
                Block *b = &blocks[i];
                if (!b->active) continue;
                b->solve_fp32 = (b->f32 != NULL); b->solve_n = b->n; b->bound_m = 0.0;
                /* the max from the previous step's AMR pass still bounds every
                   value: the max principle, and averaging / minmod prolongation
                   create no new extrema (D-065) */
                if (b->bound_m_ok) { b->bound_m = b->bound_m_next; if (b->bound_m > bound_m_local) bound_m_local = b->bound_m; continue; }
                size_t fs = (size_t)FSTRIDE(b->n) * FSTRIDE(b->n);
                for (int k = 0; k < b->nf; k++)
                    for (int j = 1; j <= b->n; j++)
                        for (int q = 1; q <= b->n; q++) {
                            size_t o = k * fs + (size_t)j * FSTRIDE(b->n) + q;
                            double v = fabs(b->f32 ? (double)b->f32[o] : b->f[o]);
                            if (v > b->bound_m) b->bound_m = v;
                        }
                if (b->bound_m > bound_m_local) bound_m_local = b->bound_m;
            }
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) block_time[i] = 0.0;
        double cells_before = sstats.cells;
        for (int s = 0; s < substeps; s++)
            solve_substep(&dom, blocks, dt, &ps, block_time,
                          s != 0 ? 0 : (step % SHADOW_INTERVAL_FP32 == 0 ? 3 : (step % SHADOW_INTERVAL == 0 ? 2 : 1)), &sstats);
        ps.cell_updates += sstats.cells - cells_before;
        if (denorm_sample && step >= WARMUP_STEPS) {
            for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
                Block *b = &blocks[i];
                if (!b->active) continue;
                b->diag_kt += block_time[i];
                b->diag_cells += (double)b->n * b->n * substeps;
                if (step % 8 != 0) continue;
                int n = b->n;
                size_t fs = (size_t)FSTRIDE(n) * FSTRIDE(n);
                double di = 0.0, dg = 0.0;
                for (int k = 0; k < b->nf; k++)
                    for (int j = 0; j <= n + 1; j++)
                        for (int q = 0; q <= n + 1; q++) {
                            size_t o = k * fs + (size_t)j * FSTRIDE(n) + q;
                            double v = fabs(b->f32 ? (double)b->f32[o] : b->f[o]);
                            int dn = b->f32 ? (v > 0.0 && v < 1.1754943508222875e-38) : (v > 0.0 && v < 2.2250738585072014e-308);
                            if (!dn) continue;
                            if (j == 0 || q == 0 || j == n + 1 || q == n + 1) dg += 1.0; else di += 1.0;
                        }
                if (di > b->diag_dn_int) b->diag_dn_int = di;
                if (dg > b->diag_dn_gh) b->diag_dn_gh = dg;
            }
        }
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
            if (!blocks[i].active) continue;
            ps.compute_time += block_time[i];
            Block *bb = &blocks[i];
            /* measured effective cost ratio of approximated blocks (D-063):
               (kernel + shadow/probe time) / FP64 full cost before approximating */
            if (bb->approx && bb->cost_full > 0.0) {
                double r = (block_time[i] + bb->shadow_t + bb->amr_t) / bb->cost_full;
                if (r < 4.0) { ps.eff_k_sum[bb->approx_kind] += r; ps.eff_k_n[bb->approx_kind] += 1.0; }
            }
            bb->shadow_t = 0.0;
            if (bb->cost_ema > 0.0) {
                double dv = block_time[i] - bb->cost_ema;           /* deviation from the previous mean */
                bb->cost_var = (1.0 - COST_VAR_BETA) * (bb->cost_var + COST_VAR_BETA * dv * dv);
                bb->cost_ema = 0.5 * bb->cost_ema + 0.5 * block_time[i];
            } else {
                bb->cost_ema = block_time[i];
            }
        }

        tm_mark(TM_AMR);
        /* --- AMR on measured gradients (coarse-approximated blocks keep their
               level; FP32 blocks refine and coarsen as full ones, D-060) */
        double thr = solver_refine_threshold(&dom);
        g_steps_left = num_steps - step;
        g_steps_left_now = num_steps - step;
        int refined_ids[MAX_LOCAL_BLOCKS], nref = 0;
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
            Block *b = &blocks[i];
            if (!b->active) continue;
            b->amr_t = 0.0;                              /* coarse blocks skip the indicator */
            if (b->approx && b->approx_kind != APPROX_FP32) { b->bound_m_ok = 0; continue; }
            if (dom.lmax == 0 && b->level == 0 && !g_bound) continue;   /* uniform grid: nothing to decide (D-078) */
            if (!sync_now && !g_bound) continue;         /* regrid on sync steps only (D-085) */
            double ta = MPI_Wtime();                     /* indicator time per block (D-063) */
            double ind, mabs = 0.0;
            if (g_bound) {                               /* max |field| in the same pass (D-065) */
                ind = solver_indicator_max(&dom, b, &mabs);
                b->bound_m_next = mabs * (1.0 + 4.0 * 5.9604644775390625e-8);   /* + FP32 rounding */
                b->bound_m_ok = 1;
            } else ind = solver_indicator(&dom, b);
            b->amr_t = MPI_Wtime() - ta;
            b->amr_ema = b->amr_ema > 0.0 ? 0.5 * b->amr_ema + 0.5 * b->amr_t : b->amr_t;
            if (!sync_now) continue;                     /* bound runs: max |u| every step, regrid on sync steps */
            int old_n = b->n;
            if (ind > thr && b->level < dom.lmax) { b->level++; refined_ids[nref++] = b->id; }
            else if (ind < thr / 8.0 && b->level > 0) b->level--;
            else continue;
            g_amr_hash += 1000003ULL * (unsigned long long)(step + 1) + 131ULL * (unsigned long long)b->id + (unsigned long long)b->level;
            block_apply_resolution(&dom, b);
            b->cost_ema *= ((double)b->n * b->n) / ((double)old_n * old_n);   /* until re-measured */
            b->cost_full *= ((double)b->n * b->n) / ((double)old_n * old_n);
        }

        /* --- accumulated-error budget (D-046): every step a block is coarse it
               adds its latest measured per-step error; once the sum exceeds
               --error-budget the block returns to full resolution for the rest
               of the run. Final accuracy follows time spent coarse, which a
               per-step limit cannot bound. */
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
            Block *b = &blocks[i];
            if (!b->active || !b->approx || !b->err_measured) continue;
            b->err_acc += b->err_last;
            /* Forced restore at a fixed cap; the carbon factor only decides which
               blocks may START an approximation (pick_costliest), so a drifting
               intensity does not make blocks flip between coarse and fine. */
            double cap = err_budget * (ps.carbon_budget ? BUDGET_FACTOR_DIRTY : 1.0);
            /* auto (D-063): a coarse block goes back to FP32, not FP64, as soon as
               its next coarse step would eat into the reserve that keeps it in
               FP32 to the end of the run within the budget */
            double reserve = g_err_kind[APPROX_FP32] * (num_steps - step);
            if (g_approx_kind == APPROX_AUTO && b->approx_kind == APPROX_COARSE && err_budget > 0.0
                && g_ablation != ABL_NOGUARD && b->err_acc + b->err_last > cap - reserve && b->err_acc <= cap) {
                demote_to_fp32(&dom, b);
                ps.demotions++;
                continue;
            }
            if (err_budget > 0.0 && g_ablation != ABL_NOGUARD && b->err_acc > cap
                && (sync_now || b->approx_kind != APPROX_COARSE)) {      /* size changes wait for a sync step (D-085) */
                b->approx = 0; b->err_measured = 0;                      /* budget spent for now */
                block_apply_resolution(&dom, b);
                b->cost_ema /= approx_ratio(b->approx_kind);             /* until re-measured */
                ps.budget_restores++;
            }
        }

        /* --- hard error limit (D-036): a block whose measured error exceeds
               the limit returns to full resolution and may not be approximated
               again for APPROX_BAN_STEPS steps. */
        if (err_limit > 0.0 && g_ablation != ABL_NOGUARD)
            for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
                Block *b = &blocks[i];
                if (!b->active || !b->approx || !b->err_measured || b->err_last <= err_limit) continue;
                if (!sync_now && b->approx_kind == APPROX_COARSE) continue;   /* size change waits (D-085) */
                b->approx_ban_until = step + APPROX_BAN_STEPS;
                if (g_approx_kind == APPROX_AUTO && b->approx_kind == APPROX_COARSE) {   /* D-063 */
                    demote_to_fp32(&dom, b);
                    ps.demotions++;
                    continue;
                }
                b->approx = 0; b->err_measured = 0;
                block_apply_resolution(&dom, b);
                b->cost_ema /= approx_ratio(b->approx_kind);             /* until re-measured */
                ps.approx_reverts++;
            }

        /* --- measured error of approximate blocks this step (rank 0) */
        double now = MPI_Wtime(), cycle_t = now - cycle_mark;
        cycle_mark = now;

        /* --- error bound bookkeeping (D-065): one Allreduce of the block table */
        if (g_bound) {
            size_t tl = 1 + BT_W * (size_t)dom.nb;
            memset(g_eb_tab, 0, tl * sizeof(double));
            g_eb_tab[0] = bound_m_local;
            for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
                Block *b = &blocks[i];
                if (!b->active) continue;
                double *e = g_eb_tab + 1 + BT_W * (size_t)b->id;
                e[0] = b->solve_fp32 ? 1.0 : 0.0;
                bound_scheme(&dom, b->solve_n > 0 ? b->solve_n : b->n, dt, &e[1], &e[5], &e[6]);
                e[3] = b->bound_pending;
                e[4] = b->bound_m;
                e[7] = b->ghost_err;
                b->bound_pending = 0.0;
                b->ghost_err = 0.0;
                if (b->approx && b->approx_kind == APPROX_COARSE) g_bound_coarse = 1;
            }
            for (int q = 0; q < nref; q++) g_eb_tab[1 + BT_W * (size_t)refined_ids[q] + 2] = 1.0;
            g_eb_tab[0] = 0.0;                    /* every entry has one owner: SUM = MAX */
            /* with SL-HLB the table rides on the block-table Allreduce below */
            bound_reduce_update(&dom, dt, substeps, workload == WORKLOAD_HEAT, step);   /* neighbours only (D-086) */
        }
        if (g_bound) bound_guard(&dom, blocks, step);

        tm_mark(TM_GATHER);
        /* --- measured per-rank load */
        RankInfo mine = {0.0, 0.0, 0.0, 0.0, 0.0, ps.mig_step, 0.0, 0.0};  /* moves of the previous step */
        double free_blocks = 0.0;                                /* not approximated, may be (D-062) */
        double work = 0.0;                                       /* cell updates per step, FP64-equivalent */
        ps.mig_step = 0.0;
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
            if (!blocks[i].active) continue;
            mine.load += blocks[i].cost_ema; mine.nblocks += 1.0; mine.load_var += blocks[i].cost_var;
            double nfull = (double)block_req_n(&dom, &blocks[i]);              /* full-resolution work */
            mine.equiv += nfull * nfull * substeps;
            mine.bytes += block_payload_bytes(&blocks[i]);
            if (blocks[i].n > mine.max_n) mine.max_n = blocks[i].n;
            double fp = (blocks[i].approx && blocks[i].approx_kind == APPROX_FP32) ? FP32_COST_RATIO : 1.0;
            if (!blocks[i].approx && blocks[i].approx_ban_until <= step && !(g_budget_now > 0.0 && blocks[i].err_acc >= g_budget_now))
                free_blocks += 1.0;
            work += (double)blocks[i].n * blocks[i].n * fp;
        }
        mine.tpc = work > 0.0 ? mine.load / work : 0.0;   /* measured speed of this rank's core (D-061) */
        if (g_fused) {
            double my[EXT] = {mine.load, mine.nblocks, mine.bytes, mine.max_n,
                              ps.err_sum, (double)ps.err_samples, (double)ps.migrations, cycle_t, mine.load_var, mine.mig_time, mine.equiv, mine.tpc,
                              ps.err_k_sum[0], ps.err_k_n[0], ps.err_k_sum[1], ps.err_k_n[1], free_blocks,
                              ps.eff_k_sum[0], ps.eff_k_n[0], ps.eff_k_sum[1], ps.eff_k_n[1]};
            if (sync_now) MPI_Allgather(my, EXT, MPI_DOUBLE, ext, EXT, MPI_DOUBLE, MPI_COMM_WORLD);
            else memcpy(ext + rank * EXT, my, sizeof my);   /* D-084: others' entries stay as last gathered */
            double es = 0.0, en = 0.0;
            gathered_migrations = 0;
            for (int r = 0; r < size; r++) {
                info[r].load = ext[r * EXT]; info[r].nblocks = ext[r * EXT + 1];
                info[r].bytes = ext[r * EXT + 2]; info[r].max_n = ext[r * EXT + 3]; info[r].load_var = ext[r * EXT + 8]; info[r].mig_time = ext[r * EXT + 9]; info[r].equiv = ext[r * EXT + 10]; info[r].tpc = ext[r * EXT + 11];
                es += ext[r * EXT + 4]; en += ext[r * EXT + 5]; gathered_migrations += (long)ext[r * EXT + 6];
            }
            if (en > 0) ps.err_est = es / en;
            double ks[4] = {0.0, 0.0, 0.0, 0.0};
            for (int r = 0; r < size; r++) {
                for (int q = 0; q < 4; q++) ks[q] += ext[r * EXT + 12 + q];
                g_free_blocks[r] = ext[r * EXT + 16];
            }
            g_err_kind[APPROX_COARSE] = ks[1] > 0 ? ks[0] / ks[1] : 0.5 * ps.err_limit;   /* prior: half the limit */
            g_err_kind[APPROX_FP32] = ks[3] > 0 ? ks[2] / ks[3] : ERR_PRIOR_FP32;
            double rs[4] = {0.0, 0.0, 0.0, 0.0};
            for (int r = 0; r < size; r++) for (int q = 0; q < 4; q++) rs[q] += ext[r * EXT + 17 + q];
            g_eff[APPROX_COARSE] = rs[1] >= EFF_MIN_SAMPLES ? rs[0] / rs[1] : EFF_RATIO_COARSE;
            g_eff[APPROX_FP32] = rs[3] >= EFF_MIN_SAMPLES ? rs[2] / rs[3] : EFF_RATIO_FP32;
            cycle_t = ext[7];              /* rank 0's cycle time: identical alpha on every rank */
            if (g_approx_kind == APPROX_AUTO && !g_cfid_on && step >= WARMUP_STEPS) {      /* knob epochs (D-064) */
                double eq = 0.0;
                for (int r = 0; r < size; r++) eq += ext[r * EXT + 10];
                int pos = (step - WARMUP_STEPS) % KNOB_EPOCH;
                if (pos >= KNOB_SKIP && eq > 0.0) { g_ep_sum += cycle_t / eq; g_ep_n++; }
                if (pos == KNOB_EPOCH - 1) {
                    if (g_ep_n > 0) { g_knob_sum[g_knob] += g_ep_sum / g_ep_n; g_knob_n[g_knob]++; }
                    g_ep_sum = 0.0; g_ep_n = 0; g_ep_index++;
                    int nk = next_knob(g_ep_index);
                    if (nk != g_knob) { g_knob = nk; convert_to_knob(&dom, blocks, &ps); }
                }
            }
        } else {
            double el[2] = {ps.err_sum, (double)ps.err_samples}, eg[2] = {0, 0};
            MPI_Reduce(el, eg, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            if (rank == 0 && eg[1] > 0) ps.err_est = eg[0] / eg[1];
            MPI_Allgather(&mine, 8, MPI_DOUBLE, info, 8, MPI_DOUBLE, MPI_COMM_WORLD);
            if (balancer == BALANCER_HYBRID_AI && g_learner == LEARNER_SELECT)
                MPI_Bcast(&cycle_t, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);       /* same selector input everywhere */
        }
        double total_p = 0.0;
        for (int r = 0; r < size; r++) { pressures[r] = info[r].load; nblocks_int[r] = (int)info[r].nblocks; total_p += pressures[r]; }
        double avg_p = total_p / size;
        for (int r = 0; r < size; r++) g_load_var[r] = info[r].load_var;   /* measured timing noise (D-053) */

        /* Approximate blocks return to full resolution once the rank is no longer hot. */
        if (sync_now && (balancer == BALANCER_PROPOSED || balancer == BALANCER_HYBRID_AI) && !g_cfid_on && pressures[rank] < avg_p * 0.9)
            for (int i = 0; i < MAX_LOCAL_BLOCKS; i++)
                if (blocks[i].active && blocks[i].approx) { blocks[i].approx = 0; blocks[i].err_measured = 0; block_apply_resolution(&dom, &blocks[i]); }

        tm_mark(TM_CONTROL);
        /* --- feedback loop, real carbon trace, measured energy */
        double ci = carbon_at(&trace, trace_offset + step);
        if (sync_now) {                     /* cycle_t is rank 0's only on sync steps (D-085) */
            if ((balancer == BALANCER_PROPOSED || balancer == BALANCER_HYBRID_AI) && step > 0) tune_alpha(&ps, cycle_t - ps.t_prev);
            ps.t_prev = cycle_t;
        }
        apply_carbon_policy(&ps, &trace, ci, balancer == BALANCER_PROPOSED || balancer == BALANCER_HYBRID_AI);
        if (step >= WARMUP_STEPS) { ps.budget_factor_sum += ps.budget_factor; ps.budget_factor_n++; ps.band_steps[ps.carbon_band] += 1.0; }
        g_budget_now = (err_budget > 0.0 && g_ablation != ABL_NOGUARD) ? err_budget * ps.budget_factor : 0.0;
        if (step >= WARMUP_STEPS) {
            ci_sum += ci; ci_steps++;
            if (rapl_domains > 0) {
                double ej = energy_sample(&meter);
                carbon_g += ej * ci / 3.6e6;
                ps.e_band[ps.carbon_band] += ej;           /* D-066 */
            }
        }

        /* --- online learning (hybrid-ai, master node) */
        if (balancer == BALANCER_HYBRID_AI && rank == 0 && g_learner == LEARNER_MODEL) {
            double pmax = 0.0, mmax = 0.0;
            for (int r = 0; r < size; r++) {
                if (info[r].load > pmax) pmax = info[r].load;
                if (info[r].mig_time > mmax) mmax = info[r].mig_time;
            }
            calib_observe(step, pmax, mmax);       /* measured outcomes of earlier actions */
        }
        if (balancer == BALANCER_HYBRID_AI && rank == 0 && g_learner == LEARNER_AC) {
            ai_report_outcome(cycle_t, ps.err_limit > 0 ? ps.err_est / ps.err_limit : 0.0);
            if (step > 0 && step % 20 == 0) {
                ps.online_train_triggers++;
                printf("  [Online Learning] Step %d: triggering online trainer\n", step);
                fflush(stdout);
                int rc = system("PY=venv/bin/python3; [ -x \"$PY\" ] || PY=python3; "
                                "(flock -n results/.online_trainer.lock nice -n 19 \"$PY\" scripts/online_trainer.py "
                                ">> results/online_trainer.log 2>&1 &)");
                (void)rc;
            }
            if (step > 0 && step % 5 == 0) ps.onnx_reloads += ai_engine_reload(RL_MODEL_PATH);
        }

        /* --- hysteresis (D-043): migration balancers (greedy, diffusion, Zoltan,
               proposed's migrations) act only on an imbalance that has lasted
               `hysteresis` consecutive cycles; the streak restarts after a move.
               Every rank computes the same streak from the same gathered loads. */
        {
            double pmax = 0.0, th = IMBALANCE_THRESH;
            for (int r = 0; r < size; r++) if (pressures[r] > pmax) pmax = pressures[r];
            if (size >= HIGH_RANK_THRESH) th = IMBALANCE_THRESH / log2((double)size + 1.0);
            if (sync_now) imb_streak = (avg_p > 0.0 && pmax > avg_p * (1.0 + th)) ? imb_streak + 1 : 0;   /* counts sync cycles */
        }
        int persist_ok = (hysteresis <= 1) || (imb_streak >= hysteresis);

        tm_mark(TM_DECIDE);
        /* --- block table for the plan valuation (D-061): one Allreduce */
        if ((balancer == BALANCER_PROPOSED || balancer == BALANCER_HYBRID_AI) && !g_plan_legacy && sync_now) {
            memset(bt, 0, (size_t)2 * dom.nb * sizeof(double));
            for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
                const Block *b = &blocks[i];
                if (!b->active) continue;
                double c = b->cost_ema > 1e-9 ? b->cost_ema : 1e-9;
                bt[b->id] = (b->locked_until > step) ? -c : c;
                bt[dom.nb + b->id] = b->n;
            }
            MPI_Allreduce(MPI_IN_PLACE, bt, 2 * dom.nb, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);   /* bound: D-086 */
            for (int id = 0; id < dom.nb; id++) { g_bt_cost[id] = bt[id]; g_bt_n[id] = (int)bt[dom.nb + id]; }
        }

        /* --- decision: list of moves + optional approximation (same order on all ranks) */
        MigrationPair plan[MAX_PLAN_SL];
        int nplan = 0, approx_src = -1, zoltan_idx = -1, strategy = STRAT_NONE;
        /* SL-HLB-RL strategy selection (D-058): the selected arm decides which
           balancer runs this step; identical on every rank. */
        int bal_eff = balancer, abl_saved = g_ablation;
        if (balancer == BALANCER_HYBRID_AI && g_learner == LEARNER_SELECT) {
            double equiv = 0.0;
            for (int r = 0; r < size; r++) equiv += info[r].equiv;
            int arm = (step >= WARMUP_STEPS) ? select_step(step, cycle_t, equiv) : select_run_arm();
            switch (arm) {
                case ARM_MIGONLY:   bal_eff = BALANCER_PROPOSED; g_ablation = ABL_MIGONLY; break;
                case ARM_APXONLY:   bal_eff = BALANCER_PROPOSED; g_ablation = ABL_APXONLY; break;
                case ARM_DIFFUSION: bal_eff = BALANCER_DIFFUSION; break;
                case ARM_GREEDY:    bal_eff = BALANCER_GREEDY; break;
                case ARM_NONE:      bal_eff = BALANCER_BASELINE; break;
                default:            bal_eff = BALANCER_PROPOSED; break;
            }
        }
        if (!sync_now) {
            /* decisions only on sync steps (D-085) */
        } else if (balancer == BALANCER_ZOLTAN && zctx) {
            if (step % zoltan_interval == 0 && !persist_ok && imb_streak > 0) ps.deferred++;
            if (step % zoltan_interval == 0 && persist_ok) {
                int cnt = 0;
                for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) cnt++;
                int n = cnt > 0 ? cnt : 1, k = 0;
                int *gids = malloc(n * sizeof(int)), *dest = malloc(n * sizeof(int)), *perm = malloc(n * sizeof(int)), *lidx = malloc(n * sizeof(int));
                double *xs = malloc(n * sizeof(double)), *ys = malloc(n * sizeof(double)), *ws = malloc(n * sizeof(double));
                for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) {
                    gids[k] = blocks[i].id; xs[k] = (blocks[i].bx + 0.5) / M; ys[k] = (blocks[i].by + 0.5) / M;
                    ws[k] = blocks[i].cost_ema > 0 ? blocks[i].cost_ema : 1e-6; lidx[k] = i; k++;
                }
                struct { double w; int r; } my = {0.0, rank}, best;
                int my_dest = -1;
                if (zoltan_partition_from_arrays(zctx, gids, xs, ys, ws, cnt, dest, perm) == 0)
                    for (int q = 0; q < cnt; q++)
                        if (dest[q] != rank && dest[q] >= 0 && dest[q] < size && blocks[lidx[q]].locked_until <= step && ws[q] > my.w) {
                            my.w = ws[q]; my_dest = dest[q]; zoltan_idx = lidx[q];
                        }
                MPI_Allreduce(&my, &best, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
                if (best.w > 0.0) {
                    int zd = (rank == best.r) ? my_dest : -1;
                    MPI_Bcast(&zd, 1, MPI_INT, best.r, MPI_COMM_WORLD);
                    plan[0].src = best.r; plan[0].dest = zd; plan[0].id = -1; nplan = 1;
                }
                if (rank != best.r) zoltan_idx = -1;
                free(gids); free(dest); free(perm); free(lidx); free(xs); free(ys); free(ws);
            }
        } else if (bal_eff != BALANCER_BASELINE) {
            int msg[3 + 3 * MAX_PLAN_SL];
            int replicate = g_fused && bal_eff != BALANCER_HYBRID_AI;    /* same inputs on every rank */
            if (rank == 0 || replicate) {
                if (bal_eff == BALANCER_GREEDY || bal_eff == BALANCER_DIFFUSION) {
                    if (!persist_ok) { if (imb_streak > 0) ps.deferred++; }
                    else if (bal_eff == BALANCER_GREEDY) nplan = greedy_plan(pressures, nblocks_int, size, plan, MAX_PLAN);
                    else nplan = diffusion_plan(pressures, nblocks_int, size, plan, MAX_PLAN);
                }
                else if (bal_eff == BALANCER_PROPOSED) {
                    PlanEval pe;
                    evaluate_plans(info, size, ps.alpha, ci, &trace, &pe);
                    strategy = choose_proposed(&pe);
                    if (g_verbose && rank == 0)
                        printf("  [plans] step %d persist=%d imb=%d hot=%d avg=%.2e | greedy n=%d net=%.2e g=%d | diff n=%d net=%.2e g=%d"
                               " | single net=%.2e g=%d | apx gain=%.2e benefit=%.2e | -> %s\n",
                               step, g_persist, pe.imbalanced, pe.hot, pe.avg, pe.nmv[0], pe.net[0], pe.gated[0], pe.nmv[1],
                               pe.net[1], pe.gated[1], pe.net[2], pe.gated[2], pe.gain[STRAT_APPROX], pe.apx_benefit,
                               strat_names[strategy]);
                    if (strategy <= STRAT_SINGLE) {
                        if (persist_ok) {
                            /* moves the valuation dropped (no block helps) are skipped (D-061) */
                            nplan = 0;
                            for (int k = 0; k < pe.nmv[strategy]; k++)
                                if (g_plan_legacy || pe.mv[strategy][k].id >= 0) plan[nplan++] = pe.mv[strategy][k];
                        } else { ps.deferred++; strategy = STRAT_NONE; }
                    } else if (strategy == STRAT_APPROX) {
                        /* D-048: no new approximation while the grid is clean */
                        if (ps.carbon_band == 0 && g_ablation != ABL_NOCARBON && g_ablation != ABL_OLDCARBON) {
                            ps.carbon_held++; strategy = STRAT_NONE;
                        } else approx_src = pe.hot;
                    }
                } else if (bal_eff == BALANCER_HYBRID_AI) {
                    int hot = 0;
                    for (int r = 1; r < size; r++) if (pressures[r] > pressures[hot]) hot = r;
                    double thresh = IMBALANCE_THRESH;
                    if (size >= HIGH_RANK_THRESH) thresh = IMBALANCE_THRESH / log2((double)size + 1.0);
                    if (pressures[hot] > avg_p * (1.0 + thresh) || ps.state == 2) {
                        double nb = info[hot].nblocks > 0 ? info[hot].nblocks : 1.0;
                        double transfer = g_net_lat + (info[hot].bytes / nb) / g_net_bw;
                        PlanEval pe;
                        evaluate_plans(info, size, ps.alpha, ci, &trace, &pe);
                        double st[RL_STATE_DIM];
                        rl_state(&pe, pressures[hot] / (avg_p > 0 ? avg_p : 1.0), transfer,
                                 ps.err_limit > 0 ? ps.err_est / ps.err_limit : 0.0,
                                 info[hot].max_n / (double)(base_n << lmax), st);
                        int action;
                        if (g_learner == LEARNER_MODEL) {
                            /* decide with the cost model corrected by the learned
                               calibration (UCB on the gain ratios) */
                            PlanEval pc = pe;
                            double fc = calib_factor(CALIB_COST, st, 0);
                            for (int s = STRAT_GREEDY; s <= STRAT_SINGLE; s++) {
                                if (pe.nmv[s] <= 0) continue;
                                pc.gain[s] = pe.gain[s] * calib_factor(s, st, 1);
                                pc.net[s] = MIGRATION_HORIZON * pc.gain[s] - pe.cost[s] * fc;
                                pc.gated[s] = pc.gain[s] <= pe.noise[s];
                            }
                            double fa = calib_factor(STRAT_APPROX, st, 1);
                            pc.gain[STRAT_APPROX] = pe.gain[STRAT_APPROX] * fa;
                            pc.apx_benefit = pe.apx_benefit * fa;
                            pc.gated[STRAT_APPROX] = pc.gain[STRAT_APPROX] <= pe.noise[STRAT_APPROX];
                            action = choose_proposed(&pc);
                            calib_record(step, action <= STRAT_APPROX ? action : -1, st,
                                         action <= STRAT_APPROX ? pe.gain[action] : 0.0,
                                         action <= STRAT_SINGLE ? pe.cost[action] : 0.0, info[pe.hot].load);
                        } else {
                            action = ai_get_action(st);   /* 0 greedy, 1 diffusion, 2 single, 3 approx, 4 none */
                            /* Guided exploration (D-054): sometimes execute the analytic
                               engine's choice, so the policy learns from good actions
                               early; the probability decays with online updates. */
                            if ((double)rand() / RAND_MAX < ai_guidance_eps()) {
                                action = choose_proposed(&pe);
                                ai_override_action(action);
                                ps.rl_guided++;
                            }
                        }
                        strategy = action;
                        if ((action == STRAT_GREEDY || action == STRAT_DIFFUSION) && pe.nmv[action] > 0) {
                            ps.act_mig++;
                            nplan = 0;
                            for (int k = 0; k < pe.nmv[action]; k++)
                                if (g_plan_legacy || pe.mv[action][k].id >= 0) plan[nplan++] = pe.mv[action][k];
                        } else if (action == STRAT_GREEDY || action == STRAT_DIFFUSION) {
                            ps.act_none++; strategy = STRAT_NONE;           /* empty plan */
                        } else if (action == STRAT_SINGLE) {
                            ps.act_mig++;
                            /* Placement-aware target: the least-loaded rank on the hot
                               rank's node if it is below average (shared memory),
                               otherwise the least-loaded rank anywhere. */
                            int cold = (hot == 0) ? 1 : 0, local = -1;
                            for (int r = 0; r < size; r++) {
                                if (r == hot) continue;
                                if (pressures[r] < pressures[cold]) cold = r;
                                if (node_of[r] == node_of[hot] && (local < 0 || pressures[r] < pressures[local])) local = r;
                            }
                            if (local >= 0 && pressures[local] < avg_p) { cold = local; ps.act_mig_local++; }
                            if (size > 1) { plan[0].src = hot; plan[0].dest = cold; plan[0].id = -1; nplan = 1; }
                        } else if (action == STRAT_APPROX) { ps.act_apx++; approx_src = hot; }
                        else ps.act_none++;
                    }
                }
                msg[0] = nplan; msg[1] = approx_src; msg[2] = strategy;
                for (int k = 0; k < nplan; k++) { msg[3 + 3 * k] = plan[k].src; msg[4 + 3 * k] = plan[k].dest; msg[5 + 3 * k] = plan[k].id; }
            }
            if (!replicate) MPI_Bcast(msg, 3 + 3 * MAX_PLAN_SL, MPI_INT, 0, MPI_COMM_WORLD);
            nplan = msg[0]; approx_src = msg[1]; strategy = msg[2];
            for (int k = 0; k < nplan; k++) { plan[k].src = msg[3 + 3 * k]; plan[k].dest = msg[4 + 3 * k]; plan[k].id = msg[5 + 3 * k]; }
            if (bal_eff == BALANCER_PROPOSED || bal_eff == BALANCER_HYBRID_AI) ps.strat[strategy]++;
        }

        g_ablation = abl_saved;

        /* --- execution */
        tm_mark(TM_EXEC);
        for (int k = 0; k < nplan; k++) {
            int idx = -1;
            if (rank == plan[k].src) {
                if (zoltan_idx >= 0) idx = zoltan_idx;
                else if (plan[k].id >= 0) idx = local_index_of(blocks, MAX_LOCAL_BLOCKS, plan[k].id);   /* valued block (D-061) */
                else if (bal_eff == BALANCER_PROPOSED && strategy == STRAT_SINGLE) idx = pick_hilbert_outlier(&dom, blocks, step);
                else idx = pick_costliest(blocks, step, 0);
            }
            migrate_block(blocks, plan[k].src, plan[k].dest, idx, step, &ps, rank);
        }
        int applied = 0;
        if (approx_src >= 0 && g_bound_tripped >= 0) approx_src = -1;   /* bound guard (D-065) */
        if (g_cfid_on) approx_src = -1;                                 /* fidelity is global (D-066) */
        if (approx_src >= 0) {
            if (rank == approx_src) {
                int kind = g_approx_kind, upgrade = 0, idx;
                if (g_approx_kind == APPROX_AUTO) idx = choose_approx_auto(&dom, blocks, step, &kind, &upgrade);
                else idx = pick_costliest(blocks, step, 1);
                int coarse = (kind == APPROX_COARSE);
                if (idx >= 0 && (!coarse || (block_req_n(&dom, &blocks[idx]) / 2) >= 4)) {
                    Block *ab = &blocks[idx];
                    if (coarse) make_coarse(&dom, ab);
                    else {
                        double before = ab->approx ? approx_ratio(ab->approx_kind) : 1.0;   /* cost now / full cost */
                        if (!ab->approx) { ab->cost_full = ab->cost_ema + ab->amr_ema; ab->err_probe = -1.0; }   /* D-063 */
                        ab->approx = 1; ab->approx_kind = kind; ab->err_measured = 0;
                        block_apply_resolution(&dom, ab);
                        ab->cost_ema *= approx_ratio(kind) / before;               /* until re-measured */
                    }
                    ps.apx_kind_count[upgrade ? 2 : kind]++;
                    applied = 1;
                }
            }
            if (!g_fused) MPI_Bcast(&applied, 1, MPI_INT, approx_src, MPI_COMM_WORLD);
        }
        if (nplan > 0) imb_streak = 0;
        if (sync_now || nplan > 0 || approx_src >= 0)
            domain_sync_tables(&dom, blocks, MAX_LOCAL_BLOCKS, g_fused ? &applied : NULL);
        if (approx_src >= 0) { if (applied) ps.approximations++; else ps.approx_refused++; }

        /* --- telemetry */
        tm_mark(TM_LOOP);
        long sc[2] = {ps.migrations, ps.approximations}, gsc[2] = {gathered_migrations, 0};
        if (!g_fused) MPI_Reduce(sc, gsc, 2, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);   /* fused: count from this step's allgather */
        if (rank == 0 && step % 5 == 0) {
            const char *states[] = {"NORMAL", "APPROX", "CARBON-THRIFT"};
            printf("  [step %3d] ci=%3.0f state=%-13s alpha=%.2f err=%.2e mig=%ld approx=%ld finest=%d\n",
                   step, ci, states[ps.state], ps.alpha, ps.err_est, gsc[0], (long)ps.approximations, max_res(&dom));
            fflush(stdout);
            if (telemetry) {
                fprintf(telemetry, "%d,%.0f,%d,%.3f,%.4e,%ld,%d,%d\n", step, ci, ps.state, ps.alpha, ps.err_est, gsc[0], ps.approximations, max_res(&dom));
                fflush(telemetry);
            }
        }
        if (g_series_every > 0 && (ref_out || ref_in) && (step + 1) % g_series_every == 0) {   /* D-080 */
            int c = base_n / 2 < 4 ? 4 : base_n / 2, nfc = (workload == WORKLOAD_NAVIER) ? 2 : 1;
            double *g = final_fields(&dom, blocks, rank, size, c, nfc);
            if (rank == 0 && g && series_f) {
                size_t total = (size_t)dom.nb * nfc * c * c;
                int s1 = step + 1;
                if (ref_out) {
                    fwrite(&s1, sizeof(int), 1, series_f);
                    fwrite(g, sizeof(double), total, series_f);
                } else {
                    int rs = -1;
                    double *ref = malloc(total * sizeof(double));
                    if (ref && fread(&rs, sizeof(int), 1, series_f) == 1 && rs == s1 && fread(ref, sizeof(double), total, series_f) == total) {
                        double dmax = 0.0, rmax = 0.0, num = 0.0, den = 0.0;
                        for (size_t q = 0; q < total; q++) {
                            double e = g[q] - ref[q];
                            num += e * e; den += ref[q] * ref[q];
                            if (fabs(e) > dmax) dmax = fabs(e);
                            if (fabs(ref[q]) > rmax) rmax = fabs(ref[q]);
                        }
                        printf("SERIES %d %.6e %.6e %.6e\n", s1, rmax > 0.0 ? dmax / rmax : 0.0, den > 0.0 ? sqrt(num / den) : 0.0, rmax);
                    } else printf("SERIES %d missing\n", s1);
                    free(ref);
                }
            }
            free(g);
        }
    }
    if (series_f) fclose(series_f);

    double wall_time = MPI_Wtime() - wall_start;
    tm_mark(TM_LOOP);
    if (g_bound) bound_finalize();                 /* D-086, all ranks, untimed */
    if (denorm_sample) {                           /* one line per block (D-068 diagnosis) */
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
            const Block *b = &blocks[i];
            if (!b->active || b->diag_cells <= 0.0) continue;
            printf("BLOCKTAB rank %d node %d block %d n %d ns_per_cell %.3f denorm_int %.0f denorm_ghost %.0f\n",
                   rank, node_of[rank], b->id, b->n, 1e9 * b->diag_kt / b->diag_cells, b->diag_dn_int, b->diag_dn_gh);
        }
        fflush(stdout);
        MPI_Barrier(MPI_COMM_WORLD);
    }

    /* per-rank breakdown (D-061 diagnosis): phase timers, compute, comm,
       cell updates, blocks, time per cell, node, emulated slowdown */
    {
        enum { RT = N_TM + 8 };
        double mine[RT], *all = (rank == 0) ? malloc((size_t)size * RT * sizeof(double)) : NULL;
        double work = 0.0, load = 0.0, nbl = 0.0;
        for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
            if (!blocks[i].active) continue;
            load += blocks[i].cost_ema; nbl += 1.0;
            work += (double)blocks[i].n * blocks[i].n;
        }
        for (int k = 0; k < N_TM; k++) mine[k] = g_tm[k];
        mine[N_TM] = ps.compute_time; mine[N_TM + 1] = ps.comm_time; mine[N_TM + 2] = ps.shadow_time;
        mine[N_TM + 3] = sstats.cells; mine[N_TM + 4] = nbl; mine[N_TM + 5] = work > 0 ? load / work * 1e9 : 0.0;
        mine[N_TM + 6] = node_of[rank]; mine[N_TM + 7] = g_slow;
        MPI_Gather(mine, RT, MPI_DOUBLE, all, RT, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            printf("RANKTAB rank node");
            for (int k = 0; k < N_TM; k++) printf(" %s", tm_names[k]);
            printf(" compute comm shadow cells blocks ns_per_cell slow\n");
            for (int r = 0; r < size; r++) {
                const double *a = all + (size_t)r * RT;
                printf("RANKTAB %d %d", r, (int)a[N_TM + 6]);
                for (int k = 0; k < N_TM; k++) printf(" %.4f", a[k]);
                printf(" %.4f %.4f %.4f %.0f %.0f %.3f %.1f\n", a[N_TM], a[N_TM + 1], a[N_TM + 2], a[N_TM + 3], a[N_TM + 4], a[N_TM + 5], a[N_TM + 7]);
            }
            free(all);
        }
    }

    /* ---------------------------------------------------- final physics diagnostics */
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) block_sync64(&blocks[i]);   /* D-060 */
    domain_exchange(&dom, blocks, MAX_LOCAL_BLOCKS, dom.nf, 0);
    double div_s = 0.0, div_c = 0.0, heat_now = 0.0;
    int max_level = 0, refined = 0;
    /* denormal values in the final fields (D-068 diagnosis: they slow the
       kernels down, E-cores most) */
    double denorm_l = 0.0, denorm_g = 0.0;
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        const Block *b = &blocks[i];
        if (!b->active) continue;
        size_t fs = (size_t)FSTRIDE(b->n) * FSTRIDE(b->n);
        for (int k = 0; k < b->nf; k++)
            for (int j = 1; j <= b->n; j++)
                for (int q = 1; q <= b->n; q++) {
                    double v = fabs(b->f[k * fs + (size_t)j * FSTRIDE(b->n) + q]);
                    if (v > 0.0 && v < 2.2250738585072014e-308) denorm_l += 1.0;
                }
    }
    MPI_Reduce(&denorm_l, &denorm_g, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) {
        if (!blocks[i].active) continue;
        if (workload == WORKLOAD_NAVIER) ns_divergence(&dom, &blocks[i], &div_s, &div_c);
        else heat_now += heat_total(&dom, &blocks[i]);
        if (blocks[i].level > max_level) max_level = blocks[i].level;
        if (blocks[i].level > 0) refined++;
    }

    if (balancer == BALANCER_HYBRID_AI && g_learner == LEARNER_SELECT) select_finish(rank, SELECT_STATE_PATH);

    /* ---------------------------------------------------- reductions */
    double loc_d[16] = {ps.compute_time, ps.comm_time, ps.shadow_time, ps.cell_updates, ps.halo_bytes, ps.total_bytes,
                        ps.approx_block_steps, ps.err_sum, (double)ps.err_samples, sstats.residual_sum, sstats.cells,
                        div_s, div_c, heat_now, heat_initial, heat_injected};
    double glob_d[16];
    MPI_Reduce(loc_d, glob_d, 16, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double kind_l[20] = {ps.apx_kind_steps[0], ps.apx_kind_steps[1], ps.apx_kind_count[0], ps.apx_kind_count[1],
                         ps.apx_kind_count[2], ps.err_k_sum[0], ps.err_k_n[0], ps.err_k_sum[1], ps.err_k_n[1],
                         ps.eff_k_sum[0], ps.eff_k_n[0], ps.eff_k_sum[1], ps.eff_k_n[1], (double)ps.probes,
                         (double)ps.demotions, (double)ps.knob_conversions, (double)ps.cfid_conversions,
                         ps.e_band[0], ps.e_band[1], ps.e_band[2]}, kind_g[20];
    MPI_Reduce(kind_l, kind_g, 20, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double hc_l[2] = {g_halo_comp_errmax, g_halo_raw_bytes}, hc_g[2] = {0.0, 0.0};
    MPI_Reduce(&hc_l[0], &hc_g[0], 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&hc_l[1], &hc_g[1], 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double emax = 0.0;
    MPI_Reduce(&ps.err_max, &emax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    double lim_loc[3] = {(double)ps.approx_reverts, ps.err_over_limit, (double)ps.budget_restores}, lim_glob[3];
    MPI_Reduce(lim_loc, lim_glob, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double acc_loc[2] = {0.0, 0.0}, acc_glob[2];               /* max and sum of err_acc */
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) {
        if (blocks[i].err_acc > acc_loc[0]) acc_loc[0] = blocks[i].err_acc;
        acc_loc[1] += blocks[i].err_acc;
    }
    MPI_Reduce(&acc_loc[0], &acc_glob[0], 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&acc_loc[1], &acc_glob[1], 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double band_glob[3] = {0.0, 0.0, 0.0};
    MPI_Reduce(ps.apx_band, band_glob, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    long halo_msgs = 0;
    MPI_Reduce(&g_halo_messages, &halo_msgs, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    int loc_i[4] = {ps.migrations, warmup_migrations, refined, rapl_domains > 0 ? 1 : 0}, glob_i[4];
    MPI_Reduce(loc_i, glob_i, 4, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    int gmax_level = 0;
    MPI_Reduce(&max_level, &gmax_level, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    double e_loc[5] = {0, 0, 0, carbon_g, (rapl_domains > 0 && energy_has_psys(&meter)) ? 1.0 : 0.0}, e_glob[5];
    if (rapl_domains > 0) { e_loc[0] = meter.acc_j[0]; e_loc[1] = meter.acc_j[1]; e_loc[2] = meter.acc_j[2]; }
    MPI_Reduce(e_loc, e_glob, 5, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    /* End-to-end accuracy against a full-resolution reference run (D-044). */
    const char *ref_status = "none";
    double fin_l2 = 0.0, fin_linf = 0.0, fin_rmax = 0.0;
    unsigned long long amr_hash_g = 0;
    MPI_Reduce(&g_amr_hash, &amr_hash_g, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double shadow_dmax_g = 0.0;
    MPI_Reduce(&g_shadow_dmax, &shadow_dmax_g, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (ref_out || ref_in) {
        int c = base_n / 2 < 4 ? 4 : base_n / 2, nfc = (workload == WORKLOAD_NAVIER) ? 2 : 1;
        double *g = final_fields(&dom, blocks, rank, size, c, nfc);
        if (rank == 0 && g) {
            size_t total = (size_t)dom.nb * nfc * c * c;
            int hdr[4] = {0x534C5246, M, c, nfc};
            if (ref_out) {
                FILE *f = fopen(ref_out, "wb");
                if (f && fwrite(hdr, sizeof(int), 4, f) == 4 && fwrite(g, sizeof(double), total, f) == total) ref_status = "written";
                else ref_status = "write-failed";
                if (f) fclose(f);
            }
            if (ref_in) {
                FILE *f = fopen(ref_in, "rb");
                int rh[4] = {0, 0, 0, 0};
                double *ref = malloc(total * sizeof(double));
                if (!f) ref_status = "missing";
                else if (fread(rh, sizeof(int), 4, f) != 4 || memcmp(rh, hdr, sizeof(hdr)) != 0) ref_status = "mismatch";
                else if (!ref || fread(ref, sizeof(double), total, f) != total) ref_status = "short";
                else {
                    double num = 0.0, den = 0.0, dmax = 0.0, rmax = 0.0;
                    for (size_t q = 0; q < total; q++) {
                        double e = g[q] - ref[q];
                        num += e * e; den += ref[q] * ref[q];
                        if (fabs(e) > dmax) dmax = fabs(e);
                        if (fabs(ref[q]) > rmax) rmax = fabs(ref[q]);
                    }
                    fin_l2 = den > 0.0 ? sqrt(num / den) : 0.0;
                    fin_linf = rmax > 0.0 ? dmax / rmax : 0.0;
                    fin_rmax = rmax;
                    ref_status = "ok";
                }
                if (f) fclose(f);
                free(ref);
            }
        }
        free(g);
    }

    if (rank == 0) {
        double ci_mean = ci_steps > 0 ? ci_sum / ci_steps : 0.0;
        printf("\n=== SL-HLB v6 RESULTS (%s | %s | %d ranks) ===\n", balancer_names[balancer], workload_names[workload], size);
        printf("METRIC_WALL_TIME: %.6f\n", wall_time);
        printf("METRIC_CELL_UPDATES: %.0f\n", glob_d[3]);
        printf("METRIC_THROUGHPUT: %.2f cells/sec\n", wall_time > 0 ? glob_d[3] / wall_time : 0.0);
        printf("METRIC_AVG_CPU_UTIL: %.2f%%\n", wall_time > 0 ? glob_d[0] / (wall_time * size) * 100.0 : 0.0);
        printf("METRIC_COMPUTE_TIME: %.6f\n", glob_d[0]);
        printf("METRIC_COMM_TIME: %.6f\n", glob_d[1]);
        printf("METRIC_SHADOW_TIME: %.6f\n", glob_d[2]);
        printf("METRIC_HALO_BYTES: %.0f\n", glob_d[4]);
        printf("METRIC_TOTAL_BYTES: %.0f\n", glob_d[5]);
        printf("METRIC_MIGRATIONS: %d\n", glob_i[0]);
        printf("METRIC_MIGRATIONS_WARMUP: %d\n", glob_i[1]);
        printf("METRIC_APPROXIMATIONS: %d\n", ps.approximations);
        printf("METRIC_APPROX_BLOCK_STEPS: %.0f\n", glob_d[6]);
        printf("METRIC_APPROX_ERROR_MEAN: %.6e\n", glob_d[8] > 0 ? glob_d[7] / glob_d[8] : 0.0);
        printf("METRIC_APPROX_ERROR_MAX: %.6e\n", emax);
        printf("METRIC_APPROX_ERROR_SAMPLES: %.0f\n", glob_d[8]);
        printf("METRIC_ERROR_LIMIT: %.4f\n", err_limit);
        printf("METRIC_APPROX_KIND: %s\n", approx_kind_names[g_approx_kind]);
        printf("METRIC_APPROX_STEPS_COARSE: %.0f\n", kind_g[0]);
        printf("METRIC_APPROX_STEPS_FP32: %.0f\n", kind_g[1]);
        printf("METRIC_APPROX_N_COARSE: %.0f\n", kind_g[2]);
        printf("METRIC_APPROX_N_FP32: %.0f\n", kind_g[3]);
        printf("METRIC_APPROX_N_UPGRADE: %.0f\n", kind_g[4]);
        printf("METRIC_ERR_COARSE_MEAN: %.3e\n", kind_g[6] > 0 ? kind_g[5] / kind_g[6] : 0.0);
        printf("METRIC_ERR_FP32_MEAN: %.3e\n", kind_g[8] > 0 ? kind_g[7] / kind_g[8] : 0.0);
        printf("METRIC_EFF_RATIO_COARSE: %.3f\n", kind_g[10] > 0 ? kind_g[9] / kind_g[10] : 0.0);
        printf("METRIC_EFF_RATIO_FP32: %.3f\n", kind_g[12] > 0 ? kind_g[11] / kind_g[12] : 0.0);
        printf("METRIC_COARSE_PROBES: %.0f\n", kind_g[13]);
        printf("METRIC_APPROX_DEMOTIONS: %.0f\n", kind_g[14]);
        printf("METRIC_DENORMALS_FINAL: %.0f\n", denorm_g);
        printf("METRIC_FTZ: %d\n", ftz);
        printf("METRIC_CALIBRATION_S: %.4f\n", t_cal);
        printf("METRIC_HALO_NOSNAP: %d\n", g_halo_nosnap);
        printf("METRIC_HALO_COMPRESS: %s\n", g_halo_compress == HALO_FP32 ? "fp32" : (g_halo_compress == HALO_Q16 ? "q16" : "off"));
        printf("METRIC_HALO_COMPRESS_ERRMAX: %.3e\n", hc_g[0]);
        printf("METRIC_HALO_RAW_BYTES: %.0f\n", hc_g[1]);
        printf("METRIC_PLACEMENT: %s\n", !g_placement_speed ? "even" : (g_place_uniform ? "speed->even (equal cores)" : "speed"));
        printf("METRIC_CARBON_FIDELITY: %s\n", g_cfid_on ? "on" : "off");
        if (g_cfid_on) printf("METRIC_CARBON_FIDELITY_KNOBS: %s,%s,%s\n", cfid_name(g_cfid[0]), cfid_name(g_cfid[1]), cfid_name(g_cfid[2]));
        printf("METRIC_CFID_CONVERSIONS: %.0f\n", kind_g[16]);
        printf("METRIC_ENERGY_J_CLEAN: %.3f\n", kind_g[17]);
        printf("METRIC_ENERGY_J_MID: %.3f\n", kind_g[18]);
        printf("METRIC_ENERGY_J_DIRTY: %.3f\n", kind_g[19]);
        if (g_approx_kind == APPROX_AUTO) {
            printf("METRIC_KNOB_EPOCHS_FP32: %d\n", g_knob_n[APPROX_FP32]);
            printf("METRIC_KNOB_EPOCHS_COARSE: %d\n", g_knob_n[APPROX_COARSE]);
            printf("METRIC_KNOB_SCORE_FP32: %.4f\n", g_knob_n[APPROX_FP32] ? 1e9 * g_knob_sum[APPROX_FP32] / g_knob_n[APPROX_FP32] : 0.0);
            printf("METRIC_KNOB_SCORE_COARSE: %.4f\n", g_knob_n[APPROX_COARSE] ? 1e9 * g_knob_sum[APPROX_COARSE] / g_knob_n[APPROX_COARSE] : 0.0);
            printf("METRIC_KNOB_LAST: %s\n", approx_kind_names[g_knob]);
            printf("METRIC_KNOB_CONVERSIONS: %.0f\n", kind_g[15]);
        }
        printf("METRIC_PLAN_MODEL: %s\n", g_plan_legacy ? "legacy" : "blocks");
        printf("METRIC_ERROR_BUDGET: %.4f\n", err_budget);
        printf("METRIC_BUDGET_RESTORES: %.0f\n", lim_glob[2]);
        printf("METRIC_ERR_ACC_MAX: %.6e\n", acc_glob[0]);
        printf("METRIC_ERR_ACC_SUM: %.6e\n", acc_glob[1]);
        printf("METRIC_BUDGET_FACTOR_MEAN: %.4f\n", ps.budget_factor_n > 0 ? ps.budget_factor_sum / ps.budget_factor_n : 1.0);
        printf("METRIC_APPROX_BLOCK_STEPS_CLEAN: %.0f\n", band_glob[0]);
        printf("METRIC_APPROX_BLOCK_STEPS_MID: %.0f\n", band_glob[1]);
        printf("METRIC_APPROX_BLOCK_STEPS_DIRTY: %.0f\n", band_glob[2]);
        printf("METRIC_CARBON_STEPS_CLEAN: %.0f\n", ps.band_steps[0]);
        printf("METRIC_CARBON_STEPS_MID: %.0f\n", ps.band_steps[1]);
        printf("METRIC_CARBON_STEPS_DIRTY: %.0f\n", ps.band_steps[2]);
        printf("METRIC_APPROX_CARBON_HELD: %ld\n", ps.carbon_held);
        printf("METRIC_NOISE_GATE: %.2f\n", g_noise_k);
        printf("METRIC_NOISE_GATED: %ld\n", g_gated);
        printf("METRIC_APPROX_REFUSED: %d\n", ps.approx_refused);
        printf("METRIC_APPROX_REVERTS: %.0f\n", lim_glob[0]);
        printf("METRIC_APPROX_ERROR_OVER_LIMIT: %.0f\n", lim_glob[1]);
        printf("METRIC_MAX_LEVEL: %d\n", gmax_level);
        printf("METRIC_BLOCKS_REFINED: %d\n", glob_i[2]);
        if (workload == WORKLOAD_NAVIER) {
            printf("METRIC_WORKLOAD_DIVERGENCE: %.6e\n", glob_d[12] > 0 ? glob_d[11] / glob_d[12] : 0.0);
            printf("METRIC_WORKLOAD_RESIDUAL: %.6e\n", glob_d[10] > 0 ? glob_d[9] / glob_d[10] : 0.0);
        } else {
            double expect = glob_d[14] + glob_d[15];
            printf("METRIC_HEAT_TOTAL: %.6f\n", glob_d[13]);
            printf("METRIC_HEAT_INJECTED: %.6f\n", glob_d[15]);
            printf("METRIC_HEAT_CONSERVATION_ERR: %.6e\n", expect > 0 ? fabs(glob_d[13] - expect) / expect : 0.0);
        }
        printf("METRIC_STATE_CHANGES: %d\n", ps.state_changes);
        printf("METRIC_CARBON_THRIFT_STEPS: %d\n", ps.carbon_thrift_steps);
        printf("METRIC_ALPHA_FINAL: %.6f\n", ps.alpha);
        printf("METRIC_ALPHA_MIN: %.6f\n", ps.alpha_min);
        printf("METRIC_ALPHA_MAX: %.6f\n", ps.alpha_max);
        printf("METRIC_REAL_RAPL_ENERGY_JOULES: %.4f\n", e_glob[0]);
        printf("METRIC_RAPL_DRAM_JOULES: %.4f\n", e_glob[1]);
        printf("METRIC_RAPL_PSYS_JOULES: %.4f\n", e_glob[2]);
        printf("METRIC_REAL_RAPL_POWER_WATTS: %.2f\n", wall_time > 0 ? e_glob[0] / wall_time : 0.0);
        printf("METRIC_RAPL_NODES_SAMPLED: %d\n", glob_i[3]);
        printf("METRIC_CARBON_BASIS: %s\n", (e_glob[4] > 0 && e_glob[4] >= glob_i[3]) ? "psys" : "package+dram");
        printf("METRIC_CARBON_GRAMS_RAPL: %.6f\n", e_glob[3]);
        printf("METRIC_CARBON_INTENSITY_MEAN: %.2f\n", ci_mean);
        printf("METRIC_CARBON_TRACE: %s\n", trace_path);
        printf("METRIC_ONNX_RELOADS: %d\n", ps.onnx_reloads);
        printf("METRIC_ONLINE_TRAIN_TRIGGERS: %d\n", ps.online_train_triggers);
        printf("METRIC_ACTION_MIGRATIONS: %ld\n", ps.act_mig);
        printf("METRIC_ACTION_APPROX: %ld\n", ps.act_apx);
        printf("METRIC_ACTION_MIGRATIONS_LOCAL: %ld\n", ps.act_mig_local);
        printf("METRIC_ACTION_NONE: %ld\n", ps.act_none);
        for (int s = 0; s < N_STRAT; s++) printf("METRIC_STRATEGY_%s: %ld\n", strat_names[s], ps.strat[s]);
        printf("METRIC_RL_GUIDED: %ld\n", ps.rl_guided);
        printf("METRIC_LEARNER: %s\n", g_learner == LEARNER_AC ? "actor-critic"
               : (g_learner == LEARNER_MODEL ? "calibrated-model" : "strategy-selection"));
        if (balancer == BALANCER_HYBRID_AI && g_learner == LEARNER_SELECT) {
            printf("METRIC_SELECT_ARM: %s\n", select_arm_names[select_run_arm()]);
            printf("METRIC_SELECT_ABORTED: %d\n", select_aborted());
            printf("METRIC_SELECT_BEST: %s\n", select_arm_names[select_best_arm()]);
            printf("METRIC_SELECT_RUNS: %.0f\n", select_runs());
            printf("METRIC_SELECT_TIME: %.6f\n", select_run_time());
            printf("METRIC_SELECT_CELLS: %.6g\n", select_run_cells());
        }
        int model_on = balancer == BALANCER_HYBRID_AI && g_learner == LEARNER_MODEL;
        printf("METRIC_CALIB_SAMPLES: %ld\n", model_on ? calib_samples() : 0L);
        const char *ct[CALIB_TARGETS] = {"GREEDY", "DIFFUSION", "SINGLE", "APPROX", "COST"};
        for (int k = 0; k < CALIB_TARGETS; k++)
            printf("METRIC_CALIB_RATIO_%s: %.4f\n", ct[k], model_on ? calib_mean(k) : 0.0);
        printf("METRIC_SEED: %u\n", seed);
        printf("METRIC_NODES: %d\n", num_nodes);
        printf("METRIC_NET_LATENCY_US: %.2f\n", g_net_lat * 1e6);
        printf("METRIC_NET_BANDWIDTH_MBPS: %.2f\n", g_net_bw / 1e6);
        printf("METRIC_NET_INTRA_BANDWIDTH_MBPS: %.2f\n", g_intra_bw / 1e6);
        printf("METRIC_SUBSTEPS: %d\n", substeps);
        printf("METRIC_ZOLTAN_INTERVAL: %d\n", zoltan_interval);
        printf("METRIC_BLOCKS_PER_SIDE: %d\n", M);
        printf("METRIC_BLOCK_CELLS: %d\n", base_n);
        printf("METRIC_LMAX: %d\n", lmax);
        printf("METRIC_HALO_MESSAGES: %ld\n", halo_msgs);
        printf("METRIC_OVERLAP: %d\n", g_overlap);
        printf("METRIC_HALO_AGGREGATE: %d\n", g_halo_aggregate);
        printf("METRIC_FUSED_COLLECTIVES: %d\n", g_fused);
        printf("METRIC_HYSTERESIS: %d\n", hysteresis);
        printf("METRIC_DEFERRED_ACTIONS: %ld\n", ps.deferred);
        printf("METRIC_ABLATION: %s\n", ablation_names[g_ablation]);
        printf("METRIC_FINAL_REF: %s\n", ref_status);
        if (!strcmp(ref_status, "ok")) {
            printf("METRIC_FINAL_L2_ERR: %.6e\n", fin_l2);
            printf("METRIC_FINAL_LINF_ERR: %.6e\n", fin_linf);
        }
        printf("METRIC_AMR_HASH: %016llx\n", amr_hash_g);
        printf("METRIC_SHADOW_LINF_MAX: %.6e\n", shadow_dmax_g);
        if (!strcmp(ref_status, "ok") && fin_rmax > 0.0) printf("METRIC_SHADOW_LINF_REL: %.6e\n", shadow_dmax_g / fin_rmax);
        printf("METRIC_PERTURB: %d %.3e %s\n", g_perturb_step, g_perturb_delta, g_perturb_uniform ? "uniform" : "random");
        if (g_bound) {
            double bmax = g_bound_now;                    /* global, from the last reduction (D-086) */
            int valid = (workload != WORKLOAD_NAVIER) && !g_bound_coarse && !g_bound_rmax_bad;
            printf("METRIC_BOUND_VALID: %d\n", valid);
            printf("METRIC_BOUND_ABS: %.6e\n", bmax);
            printf("METRIC_BOUND_M0: %.6e\n", g_bound_M0);
            printf("METRIC_BOUND_EXCHANGE: neighbours %d messages %ld (rank 0, D-086)\n", g_bx_np, g_bx_msgs);
            printf("METRIC_BOUND_MMAX: %.6e\n", g_bound_Mmax);
            printf("METRIC_BOUND_LIMIT: %.3e\n", g_bound_limit);
            printf("METRIC_BOUND_TRIPPED_STEP: %d\n", g_bound_tripped);
            if (g_tol > 0.0) {
                printf("METRIC_TOLERANCE: %.3e\nMETRIC_TOL_HEADROOM: %.2f\n", g_tol, g_tol_head);
                printf("METRIC_TOL_BOUND_REL_M0: %.6e\n", g_bound_M0 > 0.0 ? bmax / g_bound_M0 : 0.0);
                printf("METRIC_TOL_MET: %d\n", (g_bound_M0 > 0.0 && bmax / g_bound_M0 <= g_tol) ? 1 : 0);
                printf("METRIC_TOL_D32_REL: %.6e\n", g_bound_M0 > 0.0 ? g_tol_d32 / g_bound_M0 : 0.0);
                printf("METRIC_TOL_FP32_ON_STEP: %d\nMETRIC_TOL_SWITCHES: %d\n", g_tol_first_on, g_tol_switches);
                printf("METRIC_TOL_AMP_LOG: %.4f\n", g_tol_amp_log);
            }
            if (!strcmp(ref_status, "ok") && fin_rmax > 0.0) {
                printf("METRIC_BOUND_REL: %.6e\n", bmax / fin_rmax);
                printf("METRIC_BOUND_HOLDS: %d\n", fin_linf <= bmax / fin_rmax ? 1 : 0);
            }
        }
        fflush(stdout);
    }

    if (telemetry) fclose(telemetry);
    if (zctx) zoltan_context_destroy(zctx);
    if (balancer == BALANCER_HYBRID_AI && rank == 0) {
        if (g_learner == LEARNER_AC) ai_engine_cleanup();
        else if (g_learner == LEARNER_MODEL) calib_save(CALIB_STATE_PATH);
    }
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) if (blocks[i].active) block_free(&blocks[i]);
    free(blocks); free(info); free(nblocks_int); free(pressures); free(block_time);
    free(lat_matrix); free(node_of); free(g_load_var); free(ext);
    for (int i = 0; i < MAX_LOCAL_BLOCKS; i++) free(g_scratch[i]);
    carbon_free(&trace);
    domain_free(&dom);
    MPI_Comm_free(&node_comm);
    MPI_Finalize();
    return 0;
}
