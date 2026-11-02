# SL-HLB Framework — Makefile (bare-metal cluster build)
# Usage:
#   make                  — build the simulator (scripts/slhlb_sim) and scripts/bench_precision
#   make run-4            — local smoke run, proposed, heat, 4 ranks
#   make navier-4         — local smoke run, proposed, navier, 4 ranks
#   make validate-ghia    — Navier–Stokes vs Ghia et al. (1982), Re=100, 4 ranks
#   make validate-heat    — heat solver vs the exact Gaussian solution, 4 ranks
#   make zoltan-test      — Zoltan wrapper self-test (2 ranks)
#   make clean            — remove build artifacts ONLY (results are kept)
#   make clean-results    — delete results/*.csv|json and figures (explicit)
#
# Cluster runs go through run_cluster_suite.sh / test_cluster_network.sh, which
# add the hostfile and network pinning; the local targets are for one machine.

ONNX_PATH ?= $(CURDIR)/onnxruntime-linux-x64-1.18.0

CC       = mpicc
CXX      = g++
CFLAGS   = -O3 -march=native -fopenmp-simd -Wall -Wextra -std=c11 -DENABLE_ZOLTAN -I/usr/include/trilinos
CXXFLAGS = -O3 -march=native -Wall -Wextra -std=c++17 "-I$(ONNX_PATH)/include"
# rpath: the binary finds libonnxruntime.so on every node (same path everywhere)
# without depending on LD_LIBRARY_PATH reaching remote ranks.
LDFLAGS  = -lm -ltrilinos_zoltan -lstdc++ "-L$(ONNX_PATH)/lib" -lonnxruntime "-Wl,-rpath,$(ONNX_PATH)/lib"
CSRC     = src/slhlb_sim.c src/domain.c src/solvers.c src/energy.c \
           src/diffusion_balancer.c src/greedy_balancer.c src/zoltan_wrapper.c src/calib.c src/select.c
HDRS     = $(wildcard src/*.h)
AI_OBJ   = build/ai_engine.o
BIN      = scripts/slhlb_sim
BENCH    = scripts/bench_precision
STEPS    = 40

.PHONY: all run-4 navier-4 baseline-4 hybrid-ai-4 validate-ghia validate-heat
.PHONY: zoltan-test zoltan-real-test clean clean-results

all: $(BIN) $(BENCH)

# Phase 0 precision / core-type benchmark (D-059): plain C, no MPI; -O3
# -march=native because FP32 only pays off with vectorised loops.
$(BENCH): scripts/bench_precision.c
	gcc -O3 -march=native -Wall -Wextra -std=c11 $< -o $@ -lm

$(AI_OBJ): src/ai_engine.cpp src/ai_engine.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c src/ai_engine.cpp -o $@

$(BIN): $(CSRC) $(HDRS) $(AI_OBJ)
	$(CC) $(CFLAGS) $(CSRC) $(AI_OBJ) -o $@ $(LDFLAGS)
	@echo "Build OK -> $@"

run-4: $(BIN)
	mpirun --oversubscribe -n 4 $(BIN) --balancer proposed --workload heat --steps $(STEPS)

navier-4: $(BIN)
	mpirun --oversubscribe -n 4 $(BIN) --balancer proposed --workload navier --steps $(STEPS)

baseline-4: $(BIN)
	mpirun --oversubscribe -n 4 $(BIN) --balancer baseline --steps $(STEPS)

hybrid-ai-4: $(BIN)
	mpirun --oversubscribe -n 4 $(BIN) --balancer hybrid-ai --steps $(STEPS)

validate-ghia: $(BIN)
	mpirun --oversubscribe -n 4 $(BIN) --validate ghia

validate-heat: $(BIN)
	mpirun --oversubscribe -n 4 $(BIN) --validate heat

zoltan-test:
	mpicc -DENABLE_ZOLTAN -I/usr/include/trilinos scripts/test_zoltan_wrapper.c src/zoltan_wrapper.c -o scripts/test_zoltan_wrapper -ltrilinos_zoltan
	mpirun --oversubscribe -n 2 ./scripts/test_zoltan_wrapper

zoltan-real-test:
	mpicc -DENABLE_ZOLTAN -I/usr/include/trilinos scripts/test_zoltan_real.c -ltrilinos_zoltan -o scripts/test_zoltan_real
	mpirun --oversubscribe -n 2 ./scripts/test_zoltan_real

clean:
	rm -rf build
	rm -f $(BIN) $(BENCH) scripts/test_zoltan_wrapper scripts/test_zoltan_real

clean-results:
	rm -f results/*.csv results/*.json
	rm -f results/figures/*.png results/figures/*.txt
