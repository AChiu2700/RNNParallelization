/* Writes rnn_init weights (seed 42) as epoch-0 checkpoint for PyTorch same-start check.
 * Build: gcc -std=gnu99 -O2 -march=broadwell dump_init.c RNN_seq_multilayer.c RNN_dataset.c -o dump_init -lm
 * Usage: ./dump_init OUT INPUT_SIZE HIDDEN LAYERS SEQ_LEN BATCH TRAIN_SIZE TEST_SIZE SAMPLE_FRAC */

#include <stdio.h>
#include <stdlib.h>
#include "RNN_seq_multilayer.h"
#include "RNN_checkpoint.h"

int main(int argc, char **argv) {
    if (argc != 10) {
        fprintf(stderr, "usage: %s OUT INPUT HIDDEN LAYERS SEQ_LEN BATCH TRAIN_SIZE TEST_SIZE SAMPLE_FRAC\n", argv[0]);
        return 2;
    }
    RNNConfig cfg;
    init_default_config(&cfg);
    cfg.input_size = strtoul(argv[2], NULL, 10);
    cfg.hidden_size = strtoul(argv[3], NULL, 10);
    cfg.num_layers = strtoul(argv[4], NULL, 10);
    cfg.seq_len = strtoul(argv[5], NULL, 10);
    cfg.batch_size = strtoul(argv[6], NULL, 10);

    SequentialRNN rnn;
    if (!allocate_rnn(&rnn, &cfg)) { fprintf(stderr, "alloc failed\n"); return 1; }
    rnn_init(&rnn, &cfg, cfg.shuffle_seed);   // same call as RNN_main_multilayer.c
    int ok = rnn_ckpt_save(argv[1], &rnn, &cfg, strtoul(argv[7], NULL, 10), strtoul(argv[8], NULL, 10),
                           atof(argv[9]), 0, 0, 0, 0.0, 0.0);
    free_rnn(&rnn);
    return ok ? 0 : 1;
}
