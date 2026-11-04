# Charm++ heat baseline (D-082). CHARMC: path to charmc of the Charm++ build.
#   make CHARMC=$HOME/charm_src/charm/mpi-linux-x86_64/bin/charmc
CHARMC ?= $(HOME)/charm_src/charm/mpi-linux-x86_64/bin/charmc
OPTS = -O3 -march=native

all: charm_heat_fp64 charm_heat_fp32

heat.decl.h heat.def.h: heat.ci
	$(CHARMC) heat.ci

charm_heat_fp64: heat.C heat.decl.h
	$(CHARMC) $(OPTS) -c heat.C -o heat_fp64.o
	$(CHARMC) $(OPTS) -language charm++ -module CommonLBs -module MetisLB -module RecBipartLB heat_fp64.o -o $@

charm_heat_fp32: heat.C heat.decl.h
	$(CHARMC) $(OPTS) -DHEAT_FP32 -c heat.C -o heat_fp32.o
	$(CHARMC) $(OPTS) -language charm++ -module CommonLBs -module MetisLB -module RecBipartLB heat_fp32.o -o $@

clean:
	rm -f *.o heat.decl.h heat.def.h charm_heat_fp64 charm_heat_fp32 charmrun
