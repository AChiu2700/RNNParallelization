# Build the five RNN programs (serial + four parallel strategies).
#   make check      # first on new host: compiler + OpenMP level
#   make            # build all
#   make multi      # serial baseline only
#   make omp31      # only what compiles under OpenMP 3.1 (skips per-sequence hidden-dim)
#   make clean
#
# Toolchain is overridable:
#   make CC=$CC                       # conda gcc_linux-64 sets $CC
#   make CC=icx OMPFLAG=-qopenmp      # Intel oneAPI
#
# -std=gnu99 required: gcc 4.8 defaults to gnu90, which warns on
# declaration-after-statement.

CC      ?= gcc
STD     ?= -std=gnu99
OPT     ?= -O2
OMPFLAG ?= -fopenmp
WARN    ?= -Wall -Wextra

# ARCH: ISA to generate for.
#   broadwell = Xeon E5-2620 v4: AVX2 + FMA
#   native    = compiling host; avoid if login and compute nodes differ (SIGILL risk)
ARCH    ?= -march=broadwell

# CFLAGS uses ':=' so environment CFLAGS (e.g. from `conda activate`, which sets
# -march=nocona and drops -std/-Wall) cannot override it. Command-line
# `make CFLAGS=...` still wins. Environment value kept for `make check`.
CFLAGS_FROM_ENV := $(if $(filter environment,$(origin CFLAGS)),$(CFLAGS),<none>)
CFLAGS  := $(STD) $(OPT) $(WARN) $(ARCH) $(EXTRA_CFLAGS)
LDLIBS  ?= -lm

MULTI_DIR = MultilayerRNN
MHD_DIR = MultilayerHiddenDim
MTEMP_DIR = MultilayerTemporal
MPAR_DIR  = MultilayerParallel
MHDB_DIR   = MultilayerHiddenDimBatch

.PHONY: all omp31 multilayer multilayer31 multilayer-double multihd multitemporal multipar multi multihdb clean check gradcheck gradcheck-multi

all: multi multipar multitemporal multihd multihdb

# Everything that builds under OpenMP 3.1 (per-sequence hidden-dim excluded).
omp31: multi multipar multitemporal multihdb

# Same as all, kept for the cluster scripts.
multilayer: multi multipar multitemporal multihd multihdb
multilayer31: omp31

# Double-precision builds, separate binary names (*_dbl).
multilayer-double:
	cd "$(MULTI_DIR)"  && $(CC) $(CFLAGS) -DRNN_USE_DOUBLE RNN_main_multilayer.c RNN_seq_multilayer.c RNN_dataset.c -o rnn_multilayer_dbl $(LDLIBS)
	cd "$(MPAR_DIR)"   && $(CC) $(CFLAGS) $(OMPFLAG) -DRNN_USE_DOUBLE RNN_main_parallel_multilayer.c RNN_seq_parallel_multilayer.c RNN_dataset.c -o rnn_parallel_multilayer_dbl $(LDLIBS)
	cd "$(MHD_DIR)" && $(CC) $(CFLAGS) $(OMPFLAG) -DRNN_USE_DOUBLE RNN_main_hiddendim_multilayer.c RNN_seq_hiddendim_multilayer.c RNN_dataset.c -o rnn_hiddendim_multilayer_dbl $(LDLIBS)
	cd "$(MTEMP_DIR)"  && $(CC) $(CFLAGS) $(OMPFLAG) -DRNN_USE_DOUBLE RNN_main_temporal_multilayer.c RNN_seq_temporal_multilayer.c RNN_dataset.c -o rnn_temporal_multilayer_dbl $(LDLIBS)
	cd "$(MHDB_DIR)"    && $(CC) $(CFLAGS) $(OMPFLAG) -DRNN_USE_DOUBLE RNN_main_hiddendim_batch.c RNN_seq_hiddendim_batch.c RNN_dataset.c -o rnn_hiddendim_batch_dbl $(LDLIBS)

# Per-sequence hidden-dim (report App. B). OpenMP 4.5 for array-section reductions.
multihd:
	@echo "==> MultilayerHiddenDim (OpenMP 4.5 required)"
	cd "$(MHD_DIR)" && $(CC) $(CFLAGS) $(OMPFLAG) RNN_main_hiddendim_multilayer.c RNN_seq_hiddendim_multilayer.c RNN_dataset.c -o rnn_hiddendim_multilayer $(LDLIBS)

# Hidden-Dimension Batch: whole mini-batch per barrier, 2LT+3 syncs, no reductions.
# Bit-exact with rnn_multilayer at every thread count.
multihdb:
	@echo "==> MultilayerHiddenDimBatch (OpenMP, Hidden-Dimension Batch)"
	cd "$(MHDB_DIR)" && $(CC) $(CFLAGS) $(OMPFLAG) RNN_main_hiddendim_batch.c RNN_seq_hiddendim_batch.c RNN_dataset.c -o rnn_hiddendim_batch $(LDLIBS)

# Temporal: each stage owns a timestep range for all L layers. Barriers only.
multitemporal:
	@echo "==> MultilayerTemporal (OpenMP, temporal pipeline)"
	cd "$(MTEMP_DIR)" && $(CC) $(CFLAGS) $(OMPFLAG) RNN_main_temporal_multilayer.c RNN_seq_temporal_multilayer.c RNN_dataset.c -o rnn_temporal_multilayer $(LDLIBS)

# Batch: private gradient copy per thread, one ordered merge per mini-batch.
multipar:
	@echo "==> MultilayerParallel (OpenMP, batch partitioning)"
	cd "$(MPAR_DIR)" && $(CC) $(CFLAGS) $(OMPFLAG) RNN_main_parallel_multilayer.c RNN_seq_parallel_multilayer.c RNN_dataset.c -o rnn_parallel_multilayer $(LDLIBS)

# Serial baseline (no OpenMP).
multi:
	@echo "==> MultilayerRNN (serial)"
	cd "$(MULTI_DIR)" && $(CC) $(CFLAGS) RNN_main_multilayer.c RNN_seq_multilayer.c RNN_dataset.c -o rnn_multilayer $(LDLIBS)

# Host diagnostic: compiler, CFLAGS (incl. any from environment), vector ISA,
# OpenMP level (hidden-dim programs need >= 201511), core/NUMA layout.
check:
	@echo "compiler : $$($(CC) --version | head -1)"
	@echo "CFLAGS   : $(CFLAGS)"
	@echo "env CFLAGS wanted: $(CFLAGS_FROM_ENV)"
	@printf 'vector   : '; echo | $(CC) -dM -E -march=native - 2>/dev/null | grep -oE '__(AVX2|AVX|FMA|SSE4_2)__' | tr '\n' ' '; echo
	@printf 'openmp   : '; echo | $(CC) $(OMPFLAG) -dM -E - 2>/dev/null | grep '_OPENMP' || echo "NO OpenMP"
	@echo "           (need _OPENMP >= 201511 for both hidden-dim programs;"
	@echo "            201107 = OpenMP 3.1 -> use \"make omp31\")"
	@printf 'cores    : '; nproc --all | tr '\n' ' '; echo "logical"
	@lscpu 2>/dev/null | grep -E "Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|NUMA node\(s\)" || true

# Finite-difference check of every analytic gradient, L = 1..4. Built in double,
# float central differences too coarse. Exits nonzero on failure.
gradcheck: gradcheck-multi

gradcheck-multi:
	@echo "==> gradcheck: MultilayerRNN (double precision)"
	cd "$(MULTI_DIR)" && $(CC) $(CFLAGS) -DRNN_USE_DOUBLE gradcheck.c RNN_seq_multilayer.c RNN_dataset.c -o gradcheck $(LDLIBS) && ./gradcheck

clean:
	rm -f "$(MULTI_DIR)/rnn_multilayer" "$(MULTI_DIR)/gradcheck" \
	      "$(MPAR_DIR)/rnn_parallel_multilayer" \
	      "$(MHD_DIR)/rnn_hiddendim_multilayer" \
	      "$(MTEMP_DIR)/rnn_temporal_multilayer" \
	      "$(MHDB_DIR)/rnn_hiddendim_batch" \
	      "$(MULTI_DIR)/rnn_multilayer_dbl" "$(MPAR_DIR)/rnn_parallel_multilayer_dbl" \
	      "$(MHD_DIR)/rnn_hiddendim_multilayer_dbl" "$(MTEMP_DIR)/rnn_temporal_multilayer_dbl" \
	      "$(MHDB_DIR)/rnn_hiddendim_batch_dbl"
