# AMReX heat baseline (D-077). make PRECISION=DOUBLE or PRECISION=FLOAT
AMREX_HOME ?= $(HOME)/amrex_src/amrex
DEBUG        = FALSE
DIM          = 2
COMP         = gnu
USE_MPI      = TRUE
USE_OMP      = FALSE
TINY_PROFILE = FALSE
PRECISION   ?= DOUBLE
# same optimisation as slhlb_sim (Makefile: -O3 -march=native)
XTRA_CXXFLAGS += -march=native

include $(AMREX_HOME)/Tools/GNUMake/Make.defs
include ./Make.package
include $(AMREX_HOME)/Src/Base/Make.package
include $(AMREX_HOME)/Tools/GNUMake/Make.rules
