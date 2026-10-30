#ifndef SELECT_H
#define SELECT_H

/*
 * SL-HLB-RL strategy selection (D-058): online algorithm selection across
 * repeated runs of the same job.
 *
 * Arms are whole strategies (SL-HLB, migration-only SL-HLB,
 * approximation-only SL-HLB, diffusion, greedy, no balancing). A run follows
 * one arm; its reward is the measured full-resolution-equivalent cell updates
 * per second after warm-up (coarse blocks counted at full resolution, so
 * approximation cannot score by doing less work). Whole runs give clean
 * credit: an arm switched in mid-run would be credited with the balance its
 * predecessor left (measured in the first D-058 prototype, where every arm
 * scored alike).
 *
 * Statistics are kept per job context (workload, ranks, blocks per side,
 * network class) in a text file across the runs of a campaign. Unvisited arms
 * are tried first, in a safe order; afterwards the arm with the best mean
 * runs, and every run updates its mean (follow the leader: a lucky single
 * sample is corrected by the next runs). Safe exploration: when the running
 * throughput of a non-best arm falls below SELECT_ABORT x the best arm's mean
 * after SELECT_MIN_STEPS steps, the run records that partial reward and
 * switches to the best arm for the rest of the run.
 *
 * Every rank runs the same selector on the same gathered data (rank 0 reads
 * the file and broadcasts the context), so no extra communication is needed
 * per step.
 */

#define SELECT_ARMS 6
#define SELECT_ABORT 0.7
#define SELECT_MIN_STEPS 10

enum { ARM_SLHLB = 0, ARM_MIGONLY = 1, ARM_APXONLY = 2, ARM_DIFFUSION = 3, ARM_GREEDY = 4, ARM_NONE = 5 };
extern const char *select_arm_names[SELECT_ARMS];

/* Collective: all ranks call it. Context: workload id, ranks, blocks per side,
   network class. Rank 0 reads state_path. Chooses this run's arm. */
void select_init(int rank, const char *state_path, int workload, int size, int M, int net_class);
/* Every step after warm-up, all ranks, identical inputs: the cycle that just
   ended (seconds) and its global full-resolution-equivalent cell updates.
   Returns the arm for this step's decision. */
int  select_step(int step, double cycle_s, double equiv_cells);
/* All ranks: record the run's reward; rank 0 writes all contexts back. */
void select_finish(int rank, const char *state_path);
int  select_run_arm(void);            /* arm chosen at the start of this run */
int  select_aborted(void);            /* 1 if the run switched to the best arm */
int  select_best_arm(void);           /* best arm by mean, this context     */
double select_run_time(void);         /* timed seconds this run (reward)   */
double select_run_cells(void);        /* equivalent cell updates this run  */
double select_runs(void);             /* runs recorded in this context      */

#endif
