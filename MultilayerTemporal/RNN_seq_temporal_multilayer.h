#ifndef RNN_SEQ_VERTICLE_MULTILAYER_H
#define RNN_SEQ_VERTICLE_MULTILAYER_H

#include <ctype.h>
#include <float.h>
#include <math.h>
#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef MAX_LINE
#define MAX_LINE 65536
#endif

#ifndef DEFAULT_MAX_ROWS
/* Load full datasets by default: CIC combined ~2.83M rows, KDD full ~4.9M.
 * 10M leaves headroom. Override with --max-rows. */
#define DEFAULT_MAX_ROWS 10000000UL
#endif

/* Default float. -DRNN_USE_DOUBLE switches whole model to double; macros
 * expand to same *f calls in default build. Static assert below checks `real`
 * matches build. */
#ifdef RNN_USE_DOUBLE
typedef double real;
#define RNN_TANH tanh
#define RNN_LOG  log
#define RNN_EXP  exp
#define RNN_MIN  fmin
#define RNN_MAX  fmax
_Static_assert(sizeof(real) == sizeof(double), "RNN_USE_DOUBLE must make real a double");
#else
typedef float real;
#define RNN_TANH tanhf
#define RNN_LOG  logf
#define RNN_EXP  expf
#define RNN_MIN  fminf
#define RNN_MAX  fmaxf
#endif

typedef struct {
    size_t input_size;
    size_t hidden_size;
    size_t output_size;
    size_t num_layers;  // L. 1 = single-layer model (default).
    size_t seq_len;
    size_t batch_size;
    real learning_rate;
    real grad_clip;
    real epsilon;
    int num_epochs;
    unsigned int shuffle_seed;
} RNNConfig;

typedef struct {
    int has_header;
    char delimiter;
    int label_col;
    int *feature_cols;
    size_t feature_count;
    int *drop_cols;
    size_t drop_count;
    int positive_label_numeric;
    double positive_label_value;
    char positive_label_text[128];
    char negative_label_text[128];
    int allow_text_labels;
    int infer_label_col;
} DatasetSchema;

typedef struct {
    real *features;
    int label;
} RawSample;

typedef struct {
    real *x;
    int label;
} SequenceSample;

typedef struct {
    real *Wxh;
    real *Whh;
    real *Why;
    real *bh;
    real *by;
} SequentialRNN;

typedef struct {
    real *mean;
    real *std;
} NormalizationStats;

typedef struct {
    real *dWxh;
    real *dWhh;
    real *dWhy;
    real *dbh;
    real *dby;
} RNNGradients;

typedef struct {
    int pred_label;
    real pred_score;
    double loss;
} RNNPrediction;

typedef struct {
    size_t total_lines;
    size_t valid_rows;
    size_t skipped_lines;
    size_t total_sequences;
} DatasetStats;

/* Temporal partitioning, each thread is stage owning contiguous timesteps, all L layers.
 * Sequences stream GPipe-style, stages capped at seq_len.
 * Only recurrent gradient crosses stages, L*hidden_size wide. */
typedef struct {
    size_t ts_lo;  // first owned timestep (inclusive)
    size_t ts_hi;  // one past last owned timestep (exclusive)
} StageRange;

/* Pipeline scratch shared by all stages, allocated before parallel region.
 * H_trace holds each sequence's per-layer hidden trace, dh_carry per-layer gradient handed down. */
typedef struct {
    size_t capacity;  // == batch_size: max sequences in flight
    real *H_trace;     // capacity * rnn_h_total(cfg): per-sequence forward hidden trace, all layers
    real *dh_carry;    // capacity * rnn_bh_total(cfg): per-sequence, per-layer backprop signal handed between stages
    real *logit;  // capacity: final-timestep logit per sequence
    real *score;  // capacity: sigmoid(logit) per sequence
    double *loss;  // capacity: per-sequence loss (weighted in training, plain in eval)
    int *pred_label;  // capacity: predicted label per sequence
} TemporalScratch;

/* Weights are flat buffers plus per-layer offset table, batch merge and array reductions need contiguity.
 * Wxh layer 0 is H x I, layers above H x H, Whh/bh per layer, Why/by top layer only.
 * At L=1 layout and init order match single-layer program. */

// Input width of layer l: raw features for layer 0, hidden size above it.
static inline size_t rnn_layer_in_size(const RNNConfig *cfg, size_t l) {
    return (l == 0) ? cfg->input_size : cfg->hidden_size;
}
static inline size_t rnn_wxh_off(const RNNConfig *cfg, size_t l) {
    return (l == 0) ? 0
                    : cfg->hidden_size * cfg->input_size
                      + (l - 1) * cfg->hidden_size * cfg->hidden_size;
}
static inline size_t rnn_wxh_total(const RNNConfig *cfg) {
    return cfg->hidden_size * cfg->input_size
         + (cfg->num_layers - 1) * cfg->hidden_size * cfg->hidden_size;
}
static inline size_t rnn_whh_off(const RNNConfig *cfg, size_t l) {
    return l * cfg->hidden_size * cfg->hidden_size;
}
static inline size_t rnn_whh_total(const RNNConfig *cfg) {
    return cfg->num_layers * cfg->hidden_size * cfg->hidden_size;
}
static inline size_t rnn_bh_off(const RNNConfig *cfg, size_t l) {
    return l * cfg->hidden_size;
}
static inline size_t rnn_bh_total(const RNNConfig *cfg) {
    return cfg->num_layers * cfg->hidden_size;
}
// hidden trace, indexed [layer][timestep 0..seq_len][hidden], one sequence
static inline size_t rnn_h_off(const RNNConfig *cfg, size_t l, size_t t) {
    return (l * (cfg->seq_len + 1) + t) * cfg->hidden_size;
}
static inline size_t rnn_h_total(const RNNConfig *cfg) {
    return cfg->num_layers * (cfg->seq_len + 1) * cfg->hidden_size;
}

void init_default_config(RNNConfig *cfg);
void init_default_schema(DatasetSchema *schema);
void free_schema(DatasetSchema *schema);

int parse_int_list(const char *text, int **values_out, size_t *count_out);
int split_csv_line(char *line, char delimiter, char ***fields_out, int *count_out);
int detect_header_row(char *line, char delimiter);
int infer_label_column(char **fields, int count);
int infer_feature_columns(char **fields, int count, int label_col, const int *drop_cols, size_t drop_count, int **feature_cols_out, size_t *feature_count_out);
int encode_label(const char *text, const DatasetSchema *schema, int *label_out);
int parse_row_with_schema(char *line, const DatasetSchema *schema, real *features, int *label);

int allocate_rnn(SequentialRNN *rnn, const RNNConfig *cfg);
void free_rnn(SequentialRNN *rnn);
int allocate_gradients(RNNGradients *grads, const RNNConfig *cfg);
void free_gradients(RNNGradients *grads);
int allocate_stats(NormalizationStats *stats, const RNNConfig *cfg);
void free_stats(NormalizationStats *stats);
int allocate_temporal_scratch(TemporalScratch *scratch, const RNNConfig *cfg);
void free_temporal_scratch(TemporalScratch *scratch);
/* Split seq_len timesteps contiguously across up to num_threads stages.
 * Writes ranges, sets *num_stages_out = min(num_threads, seq_len). */
void compute_stage_ranges(StageRange *ranges, int num_threads, const RNNConfig *cfg, int *num_stages_out);
void rnn_init(SequentialRNN *rnn, const RNNConfig *cfg, unsigned int seed);
real rnn_sigmoid(real x);
void rnn_zero_gradients(RNNGradients *grads, const RNNConfig *cfg);

/* Cooperative drivers, all threads call together, tid >= num_stages idle but join barriers.
 * forward_batch fills H_trace and outputs, backward_batch must follow on same batch.
 * Caller merges stage buffers in stage order, bit-exact vs serial at one stage. */
void rnn_pipeline_forward_batch(SequentialRNN *rnn, const SequenceSample *batch, int batch_count,
                                const RNNConfig *cfg, real pos_weight, int weighted_loss,
                                const StageRange *ranges, int num_stages,
                                int tid, TemporalScratch *scratch);
void rnn_pipeline_backward_batch(SequentialRNN *rnn, const SequenceSample *batch, int batch_count,
                                 const RNNConfig *cfg, real pos_weight,
                                 const StageRange *ranges, int num_stages,
                                 int tid, TemporalScratch *scratch, RNNGradients *stage_grads_tid);
void rnn_add_gradients(RNNGradients *dst, const RNNGradients *src, const RNNConfig *cfg);

void rnn_apply_gradients(SequentialRNN *rnn, const RNNGradients *grads, const RNNConfig *cfg, int batch_count);
void compute_normalization_stats(const SequenceSample *data, size_t n_samples, const RNNConfig *cfg, NormalizationStats *stats);
void apply_normalization(SequenceSample *data, size_t n_samples, const RNNConfig *cfg, const NormalizationStats *stats);

size_t balance_binary_rows(const RawSample *rows, size_t n_rows, RawSample **balanced_rows_out, real benign_to_attack_ratio, unsigned int seed);
/* Sequence-level 1:1 balancing: undersamples benign windows, not raw rows,
 * so kept windows stay consecutive in time. Consumes seqs: moves kept windows
 * to *out_seqs (caller owns), frees dropped windows + input array. */
size_t balance_binary_sequences(SequenceSample *seqs, size_t n, SequenceSample **out_seqs, real benign_to_attack_ratio, unsigned int seed);
void free_row_array(RawSample *rows, size_t count);
void free_raw_samples(RawSample *rows, size_t count);
void free_sequences(SequenceSample *seqs, size_t count);
size_t build_sequences(const RawSample *rows, size_t n_rows, SequenceSample *seqs, size_t max_seqs, const RNNConfig *cfg);
void shuffle_raw_samples(RawSample *data, size_t n, unsigned int seed);
void shuffle_sequences(SequenceSample *data, size_t n, unsigned int seed);
// Keeps seeded uniform random fraction of windows (0 < frac <= 1), frees rest,
// returns new count. frac >= 1 is no-op.
size_t sample_sequences(SequenceSample *data, size_t n, double frac, unsigned int seed);
void compute_class_counts(const SequenceSample *data, size_t n, int *neg_count, int *pos_count);
void log_both(FILE *out, const char *fmt, ...);

int load_numeric_dataset(const char *dataset_path,
                         RNNConfig *cfg,
                         DatasetSchema *schema,
                         size_t max_rows,
                         FILE *log,
                         RawSample **rows_out,
                         DatasetStats *stats_out);

#endif
