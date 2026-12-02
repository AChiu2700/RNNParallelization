#include "RNN_seq_hiddendim_batch.h"
#include <omp.h>
#include <stdint.h>

static real rand_weight(void) {
    return ((real)rand() / (real)RAND_MAX) * 0.2f - 0.1f;
}

static real clip_grad(real x, real grad_clip) {
    if (x > grad_clip) return grad_clip;
    if (x < -grad_clip) return -grad_clip;
    return x;
}

void init_default_config(RNNConfig *cfg) {
    cfg->input_size = 0;
    cfg->hidden_size = 64;
    cfg->output_size = 1;
    cfg->num_layers = 1;
    cfg->seq_len = 8;
    cfg->batch_size = 16;
    cfg->learning_rate = 0.001f;
    cfg->grad_clip = 5.0f;
    cfg->epsilon = 1e-7f;
    cfg->num_epochs = 10;
    cfg->shuffle_seed = 42u;
}

void init_default_schema(DatasetSchema *schema) {
    memset(schema, 0, sizeof(DatasetSchema));
    schema->has_header = 1;
    schema->delimiter = ',';
    schema->label_col = -1;
    schema->allow_text_labels = 1;
    schema->infer_label_col = 1;
}

void free_schema(DatasetSchema *schema) {
    free(schema->feature_cols);
    free(schema->drop_cols);
    schema->feature_cols = NULL;
    schema->drop_cols = NULL;
    schema->feature_count = 0;
    schema->drop_count = 0;
}

int allocate_rnn(SequentialRNN *rnn, const RNNConfig *cfg) {
    rnn->Wxh = (real *)calloc(rnn_wxh_total(cfg), sizeof(real));
    rnn->Whh = (real *)calloc(rnn_whh_total(cfg), sizeof(real));
    rnn->Why = (real *)calloc(cfg->output_size * cfg->hidden_size, sizeof(real));
    rnn->bh = (real *)calloc(rnn_bh_total(cfg), sizeof(real));
    rnn->by = (real *)calloc(cfg->output_size, sizeof(real));

    return rnn->Wxh && rnn->Whh && rnn->Why && rnn->bh && rnn->by;
}

void free_rnn(SequentialRNN *rnn) {
    free(rnn->Wxh);
    free(rnn->Whh);
    free(rnn->Why);
    free(rnn->bh);
    free(rnn->by);
    rnn->Wxh = rnn->Whh = rnn->Why = rnn->bh = rnn->by = NULL;
}

int allocate_gradients(RNNGradients *grads, const RNNConfig *cfg) {
    grads->dWxh = (real *)calloc(rnn_wxh_total(cfg), sizeof(real));
    grads->dWhh = (real *)calloc(rnn_whh_total(cfg), sizeof(real));
    grads->dWhy = (real *)calloc(cfg->output_size * cfg->hidden_size, sizeof(real));
    grads->dbh = (real *)calloc(rnn_bh_total(cfg), sizeof(real));
    grads->dby = (real *)calloc(cfg->output_size, sizeof(real));

    return grads->dWxh && grads->dWhh && grads->dWhy && grads->dbh && grads->dby;
}

void free_gradients(RNNGradients *grads) {
    free(grads->dWxh);
    free(grads->dWhh);
    free(grads->dWhy);
    free(grads->dbh);
    free(grads->dby);
    grads->dWxh = grads->dWhh = grads->dWhy = grads->dbh = grads->dby = NULL;
}

int allocate_stats(NormalizationStats *stats, const RNNConfig *cfg) {
    stats->mean = (real *)calloc(cfg->input_size, sizeof(real));
    stats->std = (real *)calloc(cfg->input_size, sizeof(real));
    return stats->mean && stats->std;
}

void free_stats(NormalizationStats *stats) {
    free(stats->mean);
    free(stats->std);
    stats->mean = stats->std = NULL;
}

int allocate_batched_scratch(BatchedScratch *scratch, const RNNConfig *cfg, size_t cap) {
    const size_t H = cfg->hidden_size, L = cfg->num_layers, T = cfg->seq_len;
    if (cap < 1) cap = 1;
    scratch->cap = cap;
    scratch->h     = (real *)calloc(cap * rnn_h_total(cfg), sizeof(real));
    scratch->dz    = (real *)calloc(cap * L * T * H, sizeof(real));
    scratch->dh_a  = (real *)calloc(cap * L * H, sizeof(real));
    scratch->dh_b  = (real *)calloc(cap * L * H, sizeof(real));
    scratch->dh_up = (real *)calloc(cap * L * H, sizeof(real));
    scratch->dy    = (real *)calloc(cap, sizeof(real));
    scratch->pred  = (RNNPrediction *)calloc(cap, sizeof(RNNPrediction));
    return scratch->h && scratch->dz && scratch->dh_a && scratch->dh_b && scratch->dh_up && scratch->dy && scratch->pred;
}

void free_batched_scratch(BatchedScratch *scratch) {
    free(scratch->h);
    free(scratch->dz);
    free(scratch->dh_a);
    free(scratch->dh_b);
    free(scratch->dh_up);
    free(scratch->dy);
    free(scratch->pred);
    scratch->h = scratch->dz = scratch->dh_a = scratch->dh_b = scratch->dh_up = scratch->dy = NULL;
    scratch->pred = NULL;
}

void rnn_init(SequentialRNN *rnn, const RNNConfig *cfg, unsigned int seed) {
    srand(seed);

    for (size_t i = 0; i < rnn_wxh_total(cfg); i++) rnn->Wxh[i] = rand_weight();
    for (size_t i = 0; i < rnn_whh_total(cfg); i++) rnn->Whh[i] = rand_weight();
    for (size_t i = 0; i < cfg->output_size * cfg->hidden_size; i++) rnn->Why[i] = rand_weight();
    for (size_t i = 0; i < rnn_bh_total(cfg); i++) rnn->bh[i] = 0.0f;
    for (size_t i = 0; i < cfg->output_size; i++) rnn->by[i] = 0.0f;
}

real rnn_sigmoid(real x) {
    if (x >= 0.0f) {
        real z = RNN_EXP(-x);
        return 1.0f / (1.0f + z);
    }
    real z = RNN_EXP(x);
    return z / (1.0f + z);
}

void rnn_zero_gradients(RNNGradients *grads, const RNNConfig *cfg) {
    memset(grads->dWxh, 0, rnn_wxh_total(cfg) * sizeof(real));
    memset(grads->dWhh, 0, rnn_whh_total(cfg) * sizeof(real));
    memset(grads->dWhy, 0, cfg->output_size * cfg->hidden_size * sizeof(real));
    memset(grads->dbh, 0, rnn_bh_total(cfg) * sizeof(real));
    memset(grads->dby, 0, cfg->output_size * sizeof(real));
}

/* Hidden-Dimension Batch, thread p owns hidden units [j0, j1) of every layer for all sequences in block.
 * One barrier per (timestep, layer) each way plus three, about 2*T*L + 3 per block.
 * No reductions, every sum in serial order, so bit-exact with serial at every thread count. */

static inline void hd_block(size_t n, size_t *lo, size_t *hi) {
    size_t p = (size_t)omp_get_num_threads();
    size_t tid = (size_t)omp_get_thread_num();
    *lo = n * tid / p;
    *hi = n * (tid + 1) / p;
}

static inline real *blk_h(const BatchedScratch *s, const RNNConfig *cfg, size_t b, size_t l, size_t t) {
    return s->h + b * rnn_h_total(cfg) + rnn_h_off(cfg, l, t);
}
static inline real *blk_dz(const BatchedScratch *s, const RNNConfig *cfg, size_t b, size_t l, size_t t) {
    return s->dz + ((b * cfg->num_layers + l) * cfg->seq_len + t) * cfg->hidden_size;
}
static inline size_t blk_dh(const RNNConfig *cfg, size_t b, size_t l) {
    return (b * cfg->num_layers + l) * cfg->hidden_size;
}

// Forward sweep for n sequences. Ends with barrier: full trace visible to all.
static void forward_trace_block(const SequentialRNN *rnn, const SequenceSample *samples, size_t n,
                                const RNNConfig *cfg, BatchedScratch *s) {
    const size_t H = cfg->hidden_size;
    size_t j0, j1;
    hd_block(H, &j0, &j1);
    const size_t nj = j1 - j0;
    real *loc = (real *)malloc((n * nj + 1) * sizeof(real));
    if (!loc) { fprintf(stderr, "forward_trace_block: out of memory\n"); exit(1); }

    for (size_t t = 0; t < cfg->seq_len; t++) {
        for (size_t l = 0; l < cfg->num_layers; l++) {
            const size_t in_size = rnn_layer_in_size(cfg, l);
            const real *Wxh_l = rnn->Wxh + rnn_wxh_off(cfg, l);
            const real *Whh_l = rnn->Whh + rnn_whh_off(cfg, l);
            const real *bh_l  = rnn->bh  + rnn_bh_off(cfg, l);

            /* Row j stays in cache for every sequence.
             * Results go to thread-local loc first to avoid false sharing on h. */
            for (size_t j = j0; j < j1; j++) {
                for (size_t b = 0; b < n; b++) {
                    const real *in = (l == 0) ? &samples[b].x[t * cfg->input_size]
                                              : blk_h(s, cfg, b, l - 1, t + 1);
                    const real *h_prev = blk_h(s, cfg, b, l, t);
                    real z = bh_l[j];
                    for (size_t k = 0; k < in_size; k++) z += Wxh_l[j * in_size + k] * in[k];
                    for (size_t k = 0; k < H; k++)       z += Whh_l[j * H + k] * h_prev[k];
                    loc[b * nj + (j - j0)] = RNN_TANH(z);
                }
            }
            for (size_t b = 0; b < n; b++)
                if (nj) memcpy(blk_h(s, cfg, b, l, t + 1) + j0, &loc[b * nj], nj * sizeof(real));
            // AllGather: h[.][l][t+1] complete before next timestep or layer above reads it.
            #pragma omp barrier
        }
    }
    free(loc);
}

/* Logit, prediction and loss per sequence, one thread per sequence (dot
 * product in serial's order). Weighted loss and dy only when training. */
static void score_block(const SequentialRNN *rnn, const SequenceSample *samples, size_t n,
                        const RNNConfig *cfg, BatchedScratch *s, int training, real pos_weight) {
    const size_t H = cfg->hidden_size, L = cfg->num_layers;

    #pragma omp for schedule(static)
    for (size_t b = 0; b < n; b++) {
        const real *h_top = blk_h(s, cfg, b, L - 1, cfg->seq_len);
        real logit = rnn->by[0];
        for (size_t k = 0; k < H; k++) logit += rnn->Why[k] * h_top[k];

        real score = rnn_sigmoid(logit);
        real target = (real)samples[b].label;
        real clipped = RNN_MIN(RNN_MAX(score, cfg->epsilon), 1.0f - cfg->epsilon);
        real class_weight = (training && samples[b].label == 1) ? pos_weight : 1.0f;

        RNNPrediction pred;
        pred.pred_score = score;
        pred.pred_label = (score >= 0.5f) ? 1 : 0;
        if (training) {
            pred.loss = -class_weight * (target * RNN_LOG(clipped) + (1.0f - target) * RNN_LOG(1.0f - clipped));
            real dy = class_weight * (score - target);
            s->dy[b] = dy;
            // Seed BPTT: recurrent gradient zero except top layer's final state.
            real *dh = s->dh_a + blk_dh(cfg, b, 0);
            memset(dh, 0, L * H * sizeof(real));
            for (size_t k = 0; k < H; k++) dh[(L - 1) * H + k] = rnn->Why[k] * dy;
        } else {
            pred.loss = -(target * RNN_LOG(clipped) + (1.0f - target) * RNN_LOG(1.0f - clipped));
        }
        s->pred[b] = pred;
    }
    // Implicit barrier: dy and seeded dh visible to all.
}

void rnn_forward_block(const SequentialRNN *rnn, const SequenceSample *samples, size_t n, const RNNConfig *cfg, BatchedScratch *scratch) {
    forward_trace_block(rnn, samples, n, cfg, scratch);
    score_block(rnn, samples, n, cfg, scratch, 0, 1.0f);
}

void rnn_accumulate_block_gradients(const SequentialRNN *rnn, const SequenceSample *samples, size_t n,
                                    const RNNConfig *cfg, real pos_weight, RNNGradients *grads, BatchedScratch *s) {
    const size_t H = cfg->hidden_size, L = cfg->num_layers, T = cfg->seq_len;

    forward_trace_block(rnn, samples, n, cfg, s);
    score_block(rnn, samples, n, cfg, s, 1, pos_weight);

    size_t k0, k1;
    hd_block(H, &k0, &k1);

    // Local ping-pong pointers: each thread only touches own block of either buffer.
    real *dh_cur = s->dh_a;
    real *dh_prev = s->dh_b;
    real *accp = (real *)malloc((n * (k1 - k0) + 1) * sizeof(real));
    real *accd = (real *)malloc((n * (k1 - k0) + 1) * sizeof(real));
    if (!accp || !accd) { fprintf(stderr, "rnn_accumulate_block_gradients: out of memory\n"); exit(1); }

    for (size_t ti = T; ti-- > 0;) {
        for (size_t li = L; li-- > 0;) {
            /* Phase A, rows k in own block: dz for every sequence. Reads dh_cur and
             * dh_up of own rows only (written by this thread earlier). */
            for (size_t b = 0; b < n; b++) {
                const real *dhc = dh_cur + blk_dh(cfg, b, li);
                const real *dhu = s->dh_up + blk_dh(cfg, b, li);
                const real *h_cur = blk_h(s, cfg, b, li, ti + 1);
                real *dz = blk_dz(s, cfg, b, li, ti);
                for (size_t k = k0; k < k1; k++) {
                    real dh_k = dhc[k];
                    if (li + 1 < L) dh_k += dhu[k];
                    real h_tp1 = h_cur[k];
                    dz[k] = dh_k * (1.0f - h_tp1 * h_tp1);
                }
            }
            // All dz of this (timestep, layer) visible before transposed products.
            #pragma omp barrier

            /* Phase B, own columns j, dh_prev and dh_down summed over all k ascending (serial order).
             * k outer, sequences inner, so each weight row read once per block. */
            const real *Whh_l = rnn->Whh + rnn_whh_off(cfg, li);
            const real *Wxh_l = rnn->Wxh + rnn_wxh_off(cfg, li);
            const size_t in_size = rnn_layer_in_size(cfg, li);   // == H when li > 0

            /* Accumulate in thread-local buffers (sequence-major, own columns only),
             * copy out once: in-place += into shared dh_prev/dh_up would make
             * neighbouring threads write same cache line H times per sequence. */
            const size_t nk = k1 - k0;
            memset(accp, 0, n * nk * sizeof(real));
            if (li > 0) memset(accd, 0, n * nk * sizeof(real));
            for (size_t k = 0; k < H; k++) {
                const real *wrow = Whh_l + k * H + k0;
                const real *xrow = Wxh_l + k * in_size + k0;
                for (size_t b = 0; b < n; b++) {
                    const real dzk = blk_dz(s, cfg, b, li, ti)[k];
                    if (li > 0) {
                        real *dd = accd + b * nk;
                        for (size_t j = 0; j < nk; j++) dd[j] += xrow[j] * dzk;
                    }
                    real *dp = accp + b * nk;
                    for (size_t j = 0; j < nk; j++) dp[j] += wrow[j] * dzk;
                }
            }
            for (size_t b = 0; b < n && nk; b++) {
                memcpy(dh_prev + blk_dh(cfg, b, li) + k0, accp + b * nk, nk * sizeof(real));
                if (li > 0) memcpy(s->dh_up + blk_dh(cfg, b, li - 1) + k0, accd + b * nk, nk * sizeof(real));
            }
            /* No barrier: next phase A reads only own block of dh_up / dh_prev. Next
             * write to any dz slot is a different (timestep, layer), so no overwrite
             * of values others may still read. */
        }
        real *tmp = dh_cur; dh_cur = dh_prev; dh_prev = tmp;
    }
    free(accp);
    free(accd);

    /* Weight gradients, rows k in own block. Serial order per element: sequence by
     * sequence, timestep T-1 down to 0. dz of own rows written by this thread. */
    for (size_t li = 0; li < L; li++) {
        const size_t in_size = rnn_layer_in_size(cfg, li);
        real *dWxh_l = grads->dWxh + rnn_wxh_off(cfg, li);
        real *dWhh_l = grads->dWhh + rnn_whh_off(cfg, li);
        real *dbh_l  = grads->dbh  + rnn_bh_off(cfg, li);
        for (size_t k = k0; k < k1; k++) {
            real *gx = dWxh_l + k * in_size;
            real *gh = dWhh_l + k * H;
            for (size_t b = 0; b < n; b++) {
                for (size_t ti = T; ti-- > 0;) {
                    const real dz = blk_dz(s, cfg, b, li, ti)[k];
                    const real *in = (li == 0) ? &samples[b].x[ti * cfg->input_size]
                                               : blk_h(s, cfg, b, li - 1, ti + 1);
                    const real *h_old = blk_h(s, cfg, b, li, ti);
                    dbh_l[k] += dz;
                    for (size_t i = 0; i < in_size; i++) gx[i] += dz * in[i];
                    for (size_t j = 0; j < H; j++)       gh[j] += dz * h_old[j];
                }
            }
        }
    }
    for (size_t k = k0; k < k1; k++) {
        for (size_t b = 0; b < n; b++) {
            grads->dWhy[k] += s->dy[b] * blk_h(s, cfg, b, L - 1, T)[k];
        }
    }
    #pragma omp single
    for (size_t b = 0; b < n; b++) grads->dby[0] += s->dy[b];
    // Implicit barrier of single: every gradient row complete.
}

void rnn_apply_gradients(SequentialRNN *rnn, const RNNGradients *grads, const RNNConfig *cfg, int batch_count) {
    real scale = 1.0f / (real)batch_count;

    for (size_t i = 0; i < rnn_wxh_total(cfg); i++) {
        rnn->Wxh[i] -= cfg->learning_rate * clip_grad(grads->dWxh[i] * scale, cfg->grad_clip);
    }
    for (size_t i = 0; i < rnn_whh_total(cfg); i++) {
        rnn->Whh[i] -= cfg->learning_rate * clip_grad(grads->dWhh[i] * scale, cfg->grad_clip);
    }
    for (size_t i = 0; i < cfg->output_size * cfg->hidden_size; i++) {
        rnn->Why[i] -= cfg->learning_rate * clip_grad(grads->dWhy[i] * scale, cfg->grad_clip);
    }
    for (size_t i = 0; i < rnn_bh_total(cfg); i++) {
        rnn->bh[i] -= cfg->learning_rate * clip_grad(grads->dbh[i] * scale, cfg->grad_clip);
    }
    for (size_t i = 0; i < cfg->output_size; i++) {
        rnn->by[i] -= cfg->learning_rate * clip_grad(grads->dby[i] * scale, cfg->grad_clip);
    }
}

void compute_normalization_stats(const SequenceSample *data, size_t n_samples, const RNNConfig *cfg, NormalizationStats *stats) {
    const double total_steps = (double)n_samples * (double)cfg->seq_len;

    for (size_t d = 0; d < cfg->input_size; d++) {
        double sum = 0.0;
        double sq_sum = 0.0;

        for (size_t i = 0; i < n_samples; i++) {
            for (size_t t = 0; t < cfg->seq_len; t++) {
                double v = data[i].x[t * cfg->input_size + d];
                sum += v;
                sq_sum += v * v;
            }
        }

        double mean = sum / total_steps;
        double var = (sq_sum / total_steps) - (mean * mean);
        if (var < 1e-12) var = 1e-12;

        stats->mean[d] = (real)mean;
        stats->std[d] = (real)sqrt(var);
    }
}

void apply_normalization(SequenceSample *data, size_t n_samples, const RNNConfig *cfg, const NormalizationStats *stats) {
    for (size_t i = 0; i < n_samples; i++) {
        for (size_t t = 0; t < cfg->seq_len; t++) {
            for (size_t d = 0; d < cfg->input_size; d++) {
                real *v = &data[i].x[t * cfg->input_size + d];
                *v = (*v - stats->mean[d]) / (stats->std[d] + cfg->epsilon);
            }
        }
    }
}

// NumPy-compatible MT19937 for seeded balancing and training shuffle.
typedef struct {
    uint32_t mt[624];
    int index;
} NumpyMT19937;

static void np_mt_seed(NumpyMT19937 *rng, uint32_t seed) {
    rng->mt[0] = seed;
    for (int i = 1; i < 624; i++) rng->mt[i] = 1812433253u * (rng->mt[i - 1] ^ (rng->mt[i - 1] >> 30)) + (uint32_t)i;
    rng->index = 624;
}

static void np_mt_twist(NumpyMT19937 *rng) {
    for (int i = 0; i < 624; i++) {
        uint32_t y = (rng->mt[i] & 0x80000000u) | (rng->mt[(i + 1) % 624] & 0x7fffffffu);
        rng->mt[i] = rng->mt[(i + 397) % 624] ^ (y >> 1);
        if (y & 1u) rng->mt[i] ^= 0x9908b0dfu;
    }
    rng->index = 0;
}

static uint32_t np_mt_uint32(NumpyMT19937 *rng) {
    if (rng->index >= 624) np_mt_twist(rng);
    uint32_t y = rng->mt[rng->index++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= (y >> 18);
    return y;
}

static size_t np_mt_interval(NumpyMT19937 *rng, size_t bound) {
    if (bound <= 1) return 0;
    uint64_t threshold = ((uint64_t)0x100000000ULL - (uint64_t)bound) % (uint64_t)bound;
    for (;;) {
        uint32_t x = np_mt_uint32(rng);
        if ((uint64_t)x >= threshold) return (size_t)((uint64_t)x % (uint64_t)bound);
    }
}

void shuffle_raw_samples(RawSample *data, size_t n, unsigned int seed) {
    NumpyMT19937 rng;
    np_mt_seed(&rng, (uint32_t)seed);
    for (size_t i = n; i > 1; i--) {
        size_t j = np_mt_interval(&rng, i);
        RawSample tmp = data[i - 1];
        data[i - 1] = data[j];
        data[j] = tmp;
    }
}

void shuffle_sequences(SequenceSample *data, size_t n, unsigned int seed) {
    NumpyMT19937 rng;
    np_mt_seed(&rng, (uint32_t)seed);
    for (size_t i = n; i > 1; i--) {
        size_t j = np_mt_interval(&rng, i);
        SequenceSample tmp = data[i - 1];
        data[i - 1] = data[j];
        data[j] = tmp;
    }
}

size_t sample_sequences(SequenceSample *data, size_t n, double frac, unsigned int seed) {
    if (frac >= 1.0 || n == 0) return n;
    size_t keep = (size_t)(frac * (double)n + 0.5);
    if (keep < 1) keep = 1;
    if (keep > n) keep = n;
    shuffle_sequences(data, n, seed);   // random order, so first `keep` are uniform sample
    for (size_t k = keep; k < n; k++) {
        free(data[k].x);
        data[k].x = NULL;
    }
    return keep;
}

// Row-level analog of balance_binary_sequences. Unused: balancing is per sequence.
size_t balance_binary_rows(const RawSample *rows, size_t n_rows, RawSample **balanced_rows_out, real benign_to_attack_ratio, unsigned int seed) {
    size_t neg_count = 0, pos_count = 0;
    if (!rows || !balanced_rows_out || n_rows == 0) {
        *balanced_rows_out = NULL;
        return 0;
    }

    for (size_t i = 0; i < n_rows; i++) {
        if (rows[i].label == 1) pos_count++;
        else neg_count++;
    }

    if (pos_count == 0 || neg_count == 0) {
        RawSample *out = (RawSample *)malloc(n_rows * sizeof(RawSample));
        if (!out) return 0;
        memcpy(out, rows, n_rows * sizeof(RawSample));
        *balanced_rows_out = out;
        return n_rows;
    }

    size_t *neg_idx = (size_t *)malloc(neg_count * sizeof(size_t));
    size_t *pos_idx = (size_t *)malloc(pos_count * sizeof(size_t));
    if (!neg_idx || !pos_idx) {
        free(neg_idx);
        free(pos_idx);
        return 0;
    }

    size_t ni = 0, pi = 0;
    for (size_t i = 0; i < n_rows; i++) {
        if (rows[i].label == 1) pos_idx[pi++] = i;
        else neg_idx[ni++] = i;
    }

    size_t keep_neg = (size_t)(benign_to_attack_ratio * (real)pos_count);
    if (keep_neg > neg_count) keep_neg = neg_count;
    size_t keep_count = pos_count + keep_neg;

    NumpyMT19937 rng;
    np_mt_seed(&rng, (uint32_t)seed);
    for (size_t i = neg_count; i > 1; i--) {
        size_t j = np_mt_interval(&rng, i);
        size_t tmp = neg_idx[i - 1];
        neg_idx[i - 1] = neg_idx[j];
        neg_idx[j] = tmp;
    }

    size_t *keep_idx = (size_t *)malloc(keep_count * sizeof(size_t));
    if (!keep_idx) {
        free(neg_idx);
        free(pos_idx);
        return 0;
    }
    for (size_t i = 0; i < pos_count; i++) keep_idx[i] = pos_idx[i];
    for (size_t i = 0; i < keep_neg; i++) keep_idx[pos_count + i] = neg_idx[i];
    for (size_t i = keep_count; i > 1; i--) {
        size_t j = np_mt_interval(&rng, i);
        size_t tmp = keep_idx[i - 1];
        keep_idx[i - 1] = keep_idx[j];
        keep_idx[j] = tmp;
    }

    RawSample *out = (RawSample *)malloc(keep_count * sizeof(RawSample));
    if (!out) {
        free(neg_idx);
        free(pos_idx);
        free(keep_idx);
        return 0;
    }
    for (size_t i = 0; i < keep_count; i++) out[i] = rows[keep_idx[i]];

    free(neg_idx);
    free(pos_idx);
    free(keep_idx);
    *balanced_rows_out = out;
    return keep_count;
}

size_t balance_binary_sequences(SequenceSample *seqs, size_t n, SequenceSample **out_seqs, real benign_to_attack_ratio, unsigned int seed) {
    if (!seqs || !out_seqs) return 0;
    *out_seqs = NULL;

    size_t neg_count = 0, pos_count = 0;
    for (size_t i = 0; i < n; i++) {
        if (seqs[i].label == 1) pos_count++;
        else neg_count++;
    }

    if (n == 0 || pos_count == 0 || neg_count == 0) {
        SequenceSample *out = (SequenceSample *)malloc((n > 0 ? n : 0) * sizeof(SequenceSample));
        if (n > 0 && !out) {
            free_sequences(seqs, n);
            return 0;
        }
        for (size_t i = 0; i < n; i++) out[i] = seqs[i];
        free(seqs);
        *out_seqs = out;
        return n;
    }

    size_t *neg_idx = (size_t *)malloc(neg_count * sizeof(size_t));
    size_t *pos_idx = (size_t *)malloc(pos_count * sizeof(size_t));
    if (!neg_idx || !pos_idx) {
        free(neg_idx);
        free(pos_idx);
        free_sequences(seqs, n);
        return 0;
    }

    size_t ni = 0, pi = 0;
    for (size_t i = 0; i < n; i++) {
        if (seqs[i].label == 1) pos_idx[pi++] = i;
        else neg_idx[ni++] = i;
    }

    size_t keep_neg = (size_t)(benign_to_attack_ratio * (real)pos_count);
    if (keep_neg > neg_count) keep_neg = neg_count;
    size_t keep_count = pos_count + keep_neg;

    NumpyMT19937 rng;
    np_mt_seed(&rng, (uint32_t)seed);
    for (size_t i = neg_count; i > 1; i--) {
        size_t j = np_mt_interval(&rng, i);
        size_t tmp = neg_idx[i - 1];
        neg_idx[i - 1] = neg_idx[j];
        neg_idx[j] = tmp;
    }

    size_t *keep_idx = (size_t *)malloc(keep_count * sizeof(size_t));
    if (!keep_idx) {
        free(neg_idx);
        free(pos_idx);
        free_sequences(seqs, n);
        return 0;
    }
    for (size_t i = 0; i < pos_count; i++) keep_idx[i] = pos_idx[i];
    for (size_t i = 0; i < keep_neg; i++) keep_idx[pos_count + i] = neg_idx[i];
    for (size_t i = keep_count; i > 1; i--) {
        size_t j = np_mt_interval(&rng, i);
        size_t tmp = keep_idx[i - 1];
        keep_idx[i - 1] = keep_idx[j];
        keep_idx[j] = tmp;
    }

    // Mark kept slots so dropped feature buffers freed without touching kept
    // ones. Ownership of seqs[i].x moves to output array, no copy.
    char *keep_mask = (char *)calloc(n, 1);
    if (!keep_mask) {
        free(neg_idx);
        free(pos_idx);
        free(keep_idx);
        free_sequences(seqs, n);
        return 0;
    }
    for (size_t i = 0; i < keep_count; i++) keep_mask[keep_idx[i]] = 1;

    SequenceSample *out = (SequenceSample *)malloc(keep_count * sizeof(SequenceSample));
    if (!out) {
        free(neg_idx);
        free(pos_idx);
        free(keep_idx);
        free(keep_mask);
        free_sequences(seqs, n);
        return 0;
    }
    for (size_t i = 0; i < keep_count; i++) out[i] = seqs[keep_idx[i]];

    for (size_t i = 0; i < n; i++) {
        if (!keep_mask[i]) free(seqs[i].x);
    }

    free(neg_idx);
    free(pos_idx);
    free(keep_idx);
    free(keep_mask);
    free(seqs);

    *out_seqs = out;
    return keep_count;
}

void free_row_array(RawSample *rows, size_t count) {
    if (!rows) return;
    for (size_t i = 0; i < count; i++) free(rows[i].features);
    free(rows);
}

void free_raw_samples(RawSample *rows, size_t count) {
    free_row_array(rows, count);
}

void free_sequences(SequenceSample *seqs, size_t count) {
    if (!seqs) return;
    for (size_t i = 0; i < count; i++) free(seqs[i].x);
    free(seqs);
}

size_t build_sequences(const RawSample *rows, size_t n_rows, SequenceSample *seqs, size_t max_seqs, const RNNConfig *cfg) {
    size_t count = 0;

    if (n_rows < cfg->seq_len) return 0;

    for (size_t start = 0; start + cfg->seq_len <= n_rows && count < max_seqs; start++) {
        real *x = (real *)malloc(cfg->seq_len * cfg->input_size * sizeof(real));
        if (!x) break;

        for (size_t t = 0; t < cfg->seq_len; t++) {
            memcpy(&x[t * cfg->input_size], rows[start + t].features, cfg->input_size * sizeof(real));
        }

        seqs[count].x = x;
        seqs[count].label = rows[start + cfg->seq_len - 1].label;
        count++;
    }

    return count;
}

void compute_class_counts(const SequenceSample *data, size_t n, int *neg_count, int *pos_count) {
    *neg_count = 0;
    *pos_count = 0;

    for (size_t i = 0; i < n; i++) {
        if (data[i].label == 1) (*pos_count)++;
        else (*neg_count)++;
    }
}
