#ifndef CALIB_H
#define CALIB_H

/*
 * Online-learned calibration of the analytic cost model (D-056), rank 0.
 *
 * SL-HLB's plan evaluator predicts, for each strategy, the drop of the
 * maximum rank load (gain) and the one-off move time (cost). After an action
 * both are MEASURED and attributable to that action alone: the move time in
 * the step it ran (critical path over ranks), the load drop CALIB_LAG steps
 * later (EMA block costs have then re-measured). Per target a ridge
 * regression on the context x = [1, the 7 state features] learns the ratio
 *     measured / predicted       (prior 1: the uncorrected model)
 * Targets: gain of the greedy plan, the diffusion plan, the single move and
 * approximation, and move cost (shared by all migration strategies).
 * SL-HLB-RL decides with the corrected predictions (upper confidence bound
 * on the gain ratios, so rarely used strategies still get measured).
 *
 * A one-step contextual bandit on the end-to-end step time was tried first
 * and failed: decisions every cycle have overlapping outcome windows, so
 * "no action" collected the credit of earlier moves (DECISION_LOG D-056).
 */

#define CALIB_DIM 8
#define CALIB_GAIN_TARGETS 4      /* greedy, diffusion, single, approx */
#define CALIB_COST 4              /* index of the cost target          */
#define CALIB_TARGETS 5
#define CALIB_LAG 3

void   calib_init(const char *state_path, double explore);
/* Calibration factor (measured / predicted) for a target, with an optional
   upper-confidence bonus. */
double calib_factor(int target, const double *state, int optimistic);
/* Register the action executed this step (rank 0): target (gain index, or -1
   for no action), predicted max-load drop, predicted move cost (0 if none),
   max rank load before. */
void   calib_record(int step, int gain_target, const double *state, double pred_gain, double pred_cost,
                    double load_before);
/* Every step (rank 0): measured max rank load and the critical-path move time
   of the previous step's moves. */
void   calib_observe(int step, double max_load, double prev_move_time);
void   calib_save(const char *state_path);
long   calib_samples(void);
double calib_mean(int target);    /* mean measured ratio this run (diagnostic) */

#endif
