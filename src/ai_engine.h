#ifndef AI_ENGINE_H
#define AI_ENGINE_H

/*
 * RL policy for the hybrid-ai balancer (ONNX Runtime), rank 0 only.
 *
 * Actions (D-053): 0 = greedy migration plan, 1 = diffusion migration plan,
 * 2 = single move from the hot rank (same node first), 3 = approximate
 * (coarsen) a block on the hot rank, 4 = no action.
 * State (RL_STATE_DIM values in [-1, 1], all measured, built by the caller):
 * imbalance, block transfer time, approximation error / limit, resolution,
 * and the plan evaluator's predicted net benefit of the greedy plan, the
 * diffusion plan and approximation.
 * Experience rows log the state, action, next state and the measured outcome
 * (step time before / after, error), from which online_trainer.py computes
 * the reward. There is no PINN/GNN component (removed 2026-10-22, D-030).
 */

#ifdef __cplusplus
extern "C" {
#endif

int  ai_engine_init(const char* rl_model_path);
/* Reload only if the file's mtime changed; returns 1 if a new model loaded. */
int  ai_engine_reload(const char* rl_model_path);
#define RL_STATE_DIM 7
#define RL_ACTIONS 5
int  ai_get_action(const double *state);
/* Guided exploration (D-054): probability of executing the analytic engine's
   choice instead of the policy's, decaying with the number of online updates
   so far in the campaign (ai_models/rl_updates.txt, written by the trainer). */
double ai_guidance_eps(void);
/* The action actually executed (if the caller replaced the policy's choice),
   so the experience row records what produced the outcome. */
void ai_override_action(int action);
/* Every step on rank 0: measured cycle time and measured error ratio. */
void ai_report_outcome(double cycle_time_s, double err_ratio);
void ai_engine_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif
