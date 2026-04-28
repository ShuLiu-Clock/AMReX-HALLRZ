AMREX_HOME  ?= ../../..

DEBUG       = FALSE
TEST        = TRUE
USE_ASSERTION = TRUE

DIM         = 2

COMP        = gnu

USE_MPI     = TRUE
USE_OMP     = FALSE

USE_CUDA    = FALSE

BL_NO_FORT  = TRUE
USE_EB      = TRUE

TINY_PROFILE = FALSE

include $(AMREX_HOME)/Tools/GNUMake/Make.defs

include ./Make.package
include $(AMREX_HOME)/Src/Base/Make.package
include $(AMREX_HOME)/Src/Boundary/Make.package
include $(AMREX_HOME)/Src/AmrCore/Make.package
include $(AMREX_HOME)/Src/EB/Make.package
include $(AMREX_HOME)/Src/LinearSolvers/MLMG/Make.package

include $(AMREX_HOME)/Tools/GNUMake/Make.rules
