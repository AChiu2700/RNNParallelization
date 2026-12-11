# Parallel Training of a Vanilla RNN on One Shared-Memory Node

A vanilla (Elman) RNN written from scratch in C, with a hand-written forward pass and
backpropagation through time (BPTT) and no ML library, trained for binary network-intrusion
detection (benign 0 / attack 1). The same model is parallelized with OpenMP in three ways, so the
only difference between runs is which part of the RNN the threads split.

| Folder | Strategy | What the threads split |
|---|---|---|
| `MultilayerRNN/` | serial baseline | nothing |
| `MultilayerParallel/` | batch partitioning | whole sequences of the mini-batch |
| `MultilayerTemporal/` | temporal partitioning | blocks of timesteps (pipeline stages) |
| `MultilayerHiddenDimBatch/` | Hidden-Dimension Batch partitioning | hidden units, whole mini-batch per barrier |
| `MultilayerHiddenDim/` | hidden-dimension, per sequence (first version) | hidden units, one sequence per barrier |

Every program supports 1 to L stacked layers (`--layers`). Each parallel program at one thread
gives the same confusion matrix as the serial program every epoch, and Hidden-Dimension Batch
partitioning trains weights byte-identical to serial at every thread count.

## Build

```bash
make check       # compiler, OpenMP level, core layout
make             # all five programs
make omp31       # OpenMP 3.1 hosts (skips the per-sequence hidden-dim program)
make gradcheck   # finite-difference check of every BPTT gradient, L = 1..4
```

Needs GCC with OpenMP (`-std=gnu99`). The per-sequence hidden-dim program needs OpenMP 4.5.
`make multilayer-double` builds double-precision versions (`*_dbl`).

## Data

Public datasets, not included: KDD Cup 1999 and CIC-IDS2017.

```bash
cd KDD_Dataset && python ExtractData.py && python preprocessData.py   # -> KDD_processed_dataset.csv
cd CIC_Dataset && python combine.py                                   # -> combined.csv (8 daily captures)
```

Pipeline, the same in every program: chronological 80/20 split of raw rows, sliding windows of T rows
inside each split, training windows balanced 1:1 (seed 42) and shuffled, features normalized with
training statistics.

## Run

```bash
cd MultilayerRNN && ./rnn_multilayer ../KDD_Dataset/KDD_processed_dataset.csv out.txt
cd MultilayerParallel && OMP_NUM_THREADS=16 ./rnn_parallel_multilayer ../CIC_Dataset/combined.csv out.txt --epochs 10
```

Defaults: H = 64, T = 8, B = 16, L = 1, 10 epochs, learning rate 0.001, gradients clipped to ±5.
Common flags: `--hidden-size --seq-len --batch-size --layers --epochs --max-rows`,
`--sample-frac F` (seeded random fraction of windows), `--ckpt PATH --ckpt-every N --resume`.
Each run prints per-epoch time, loss, accuracy, precision, recall, F1 and the confusion matrix.

KDD opens with about 78,000 benign-only rows and CIC with about 541,000, so `--max-rows` below
125,000 (KDD) or 1,500,000 (CIC) leaves a single-class test set.
