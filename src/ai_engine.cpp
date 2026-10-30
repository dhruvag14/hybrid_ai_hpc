#include "ai_engine.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <onnxruntime_cxx_api.h>

/*
 * RL policy inference (ONNX Runtime) and experience logging for the
 * hybrid-ai balancer. See ai_engine.h for the state/action definitions.
 */

static std::string rl_path_cached;
static time_t rl_mtime = 0;
static int g_last_action = -1;          /* action of the pending experience row */
static long g_episode = 0;              /* one id per simulator run            */
static int g_updates = 0;               /* online updates so far (trainer)     */

static void read_updates(void) {
    FILE* f = fopen("ai_models/rl_updates.txt", "r");
    if (f) { if (fscanf(f, "%d", &g_updates) != 1) g_updates = 0; fclose(f); }
}
static std::unique_ptr<Ort::Env> ort_env;
static std::unique_ptr<Ort::Session> rl_session;
static int ai_initialized = 0;

/* Outcome accumulation between two decisions. */
static double out_ct_sum = 0.0, out_err_sum = 0.0, out_last_ct = 0.0;
static int out_count = 0;

static time_t file_mtime(const char* path) {
    struct stat st;
    if (path && stat(path, &st) == 0) return st.st_mtime;
    return 0;
}

static std::unique_ptr<Ort::Session> open_session(const char* path) {
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);  /* MPI ranks already fill every core */
    return std::make_unique<Ort::Session>(*ort_env, path, session_options);
}

extern "C" {

int ai_engine_init(const char* rl_model_path) {
    rl_path_cached = rl_model_path ? rl_model_path : "";
    try {
        if (!ort_env) ort_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "HybridAI");
        rl_session = open_session(rl_path_cached.c_str());
        rl_mtime = file_mtime(rl_path_cached.c_str());
        ai_initialized = 1;
        g_episode = (long)time(NULL);
        read_updates();
        std::cout << "[AI Engine] RL policy loaded via ONNX Runtime (" << rl_path_cached << ")" << std::endl;
        return 0;
    } catch (const Ort::Exception& e) {
        std::cerr << "[AI Engine] Error loading ONNX model " << rl_path_cached << ": " << e.what() << std::endl;
        return -1;
    }
}

int ai_engine_reload(const char* rl_model_path) {
    if (!ai_initialized) return 0;
    const char* path = (rl_model_path && *rl_model_path) ? rl_model_path : rl_path_cached.c_str();
    time_t m = file_mtime(path);
    if (m == 0 || m == rl_mtime) return 0;  /* unchanged: skip the session rebuild */
    try {
        /* The old session stays live if this throws; the trainer swaps files atomically. */
        auto fresh = open_session(path);
        rl_session = std::move(fresh);
        rl_mtime = m;
        read_updates();
        std::cout << "[AI Engine] Hot-reloaded RL model from " << path << std::endl;
        return 1;
    } catch (const Ort::Exception& e) {
        std::cerr << "[AI Engine] Error hot-reloading ONNX model: " << e.what() << std::endl;
        return 0;
    }
}

void ai_report_outcome(double cycle_time_s, double err_ratio) {
    out_ct_sum += cycle_time_s;
    out_err_sum += err_ratio;
    out_last_ct = cycle_time_s;
    out_count++;
}

int ai_get_action(const double *state) {
    if (!ai_initialized) return RL_ACTIONS - 1;              /* no action */

    float s[RL_STATE_DIM];
    for (int i = 0; i < RL_STATE_DIM; i++) s[i] = (float)state[i];

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> dims = {1, RL_STATE_DIM};
    Ort::Value input = Ort::Value::CreateTensor<float>(memory_info, s, RL_STATE_DIM, dims.data(), 2);
    const char* input_names[] = {"state"};
    const char* output_names[] = {"action"};
    auto out = rl_session->Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
    float* logits = out.front().GetTensorMutableData<float>();

    int action = 0;
    const char* eval_mode = getenv("SLHLB_EVAL_GREEDY");
    if (eval_mode && atoi(eval_mode) == 1) {
        for (int i = 1; i < RL_ACTIONS; i++) if (logits[i] > logits[action]) action = i;
    } else {
        /* Softmax sampling, temperature 0.8, for exploration. */
        float tau = 0.8f, mx = logits[0], sum = 0.0f, p[RL_ACTIONS];
        for (int i = 1; i < RL_ACTIONS; i++) mx = std::max(mx, logits[i]);
        for (int i = 0; i < RL_ACTIONS; i++) { p[i] = std::exp((logits[i] - mx) / tau); sum += p[i]; }
        float r = (float)rand() / (float)RAND_MAX * sum, cum = 0.0f;
        action = RL_ACTIONS - 1;
        for (int i = 0; i < RL_ACTIONS; i++) { cum += p[i]; if (r <= cum) { action = i; break; } }
    }

    /* Experience: previous state/action, this state, and the measured outcome
       between the two decisions (rank 0 only, master node's disk). */
    static float last_s[RL_STATE_DIM];
    static double t_at_last_decision = 0.0;
    double t_after = out_count > 0 ? out_ct_sum / out_count : 0.0;
    double err_after = out_count > 0 ? out_err_sum / out_count : 0.0;
    struct stat est;
    if (stat("results/experience.csv", &est) != 0 || est.st_size == 0) {   /* campaign start: header */
        FILE* f = fopen("results/experience.csv", "w");
        if (f) {
            for (int i = 0; i < RL_STATE_DIM; i++) fprintf(f, "s%d,", i);
            fprintf(f, "action,");
            for (int i = 0; i < RL_STATE_DIM; i++) fprintf(f, "n%d,", i);
            fprintf(f, "t_before,t_after,err_after,episode\n");
            fclose(f);
        }
    }
    if (g_last_action >= 0 && out_count > 0 && t_at_last_decision > 0.0) {
        FILE* f = fopen("results/experience.csv", "a");     /* accumulates over the campaign */
        if (f) {
            for (int i = 0; i < RL_STATE_DIM; i++) fprintf(f, "%f,", last_s[i]);
            fprintf(f, "%d,", g_last_action);
            for (int i = 0; i < RL_STATE_DIM; i++) fprintf(f, "%f,", s[i]);
            fprintf(f, "%.6f,%.6f,%.6f,%ld\n", t_at_last_decision, t_after, err_after, g_episode);
            fclose(f);
        }
    }
    for (int i = 0; i < RL_STATE_DIM; i++) last_s[i] = s[i];
    g_last_action = action;
    t_at_last_decision = out_last_ct;
    out_ct_sum = out_err_sum = 0.0;
    out_count = 0;
    return action;
}

double ai_guidance_eps(void) {
    double e = 0.5 * std::pow(0.97, (double)g_updates);
    return e > 0.05 ? e : 0.05;
}

void ai_override_action(int action) {
    g_last_action = action;
}

void ai_engine_cleanup(void) {
    rl_session.reset();
    ort_env.reset();
    ai_initialized = 0;
}

}
