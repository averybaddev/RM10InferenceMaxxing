// Common C ABI for RM10 inference engines (see PLAN.md Section 3).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rm10_engine rm10_engine_t;

typedef struct {
  int max_ctx;           // KV cache capacity (e.g. 4096; 0 -> default 4096)
  int decode_threads;    // pinned threads for B=1 decode (0 -> default 2 prime cores)
  int prefill_threads;   // pinned threads for B>1 prefill (0 -> default 8 cores)
  int madvise_mode;      // 0 = default, 1 = WILLNEED, 2 = SEQUENTIAL
} rm10_engine_config_t;

typedef struct {
  int    n_tokens;
  double elapsed_s;
} rm10_step_stats_t;

typedef struct {
  long   pss_kb;
  long   rss_kb;
  int    ctx_used;
  int    max_ctx;
  int    vocab_size;
  int    decode_threads;
  int    prefill_threads;
  const char *backend;
} rm10_engine_stats_t;

typedef struct {
  int cycles;
  int drafted;
  int accepted;
  int emitted;
  int ngram_hits;
  int eagle3_loaded;
  int eagle3_enabled;
  int ngram_enabled;
  int spec_mode;
  int spec_k;
} rm10_spec_stats_t;

rm10_engine_t *rm10_engine_create(const rm10_engine_config_t *cfg);
int            rm10_engine_load(rm10_engine_t *e, const char *model_path);
int            rm10_engine_load_eagle3(rm10_engine_t *e, const char *eagle3_path);
void           rm10_engine_set_spec(rm10_engine_t *e, int enable_eagle3, int enable_ngram,
                                    int spec_mode, int spec_k);
void           rm10_engine_get_spec_stats(const rm10_engine_t *e, rm10_spec_stats_t *st);
void           rm10_engine_reset_spec_stats(rm10_engine_t *e);
// Process n tokens starting at current KV position; updates logits for the last token.
int            rm10_engine_prefill(rm10_engine_t *e, const int32_t *tokens, int n, rm10_step_stats_t *st);
// Process 1 token at current KV position, compute logits, and return greedy argmax token in *out_token.
int            rm10_engine_decode_step(rm10_engine_t *e, int32_t token, int32_t *out_token, rm10_step_stats_t *st);
// Process n tokens and compute logits for EVERY token into out_logits[n * vocab_size] (for KLD/PPL).
// If logits_from > 0, only computes LM head logits for positions [logits_from .. n-1] into
// out_logits[(i - logits_from) * vocab_size] (saves huge time on KLD scoring!).
int            rm10_engine_eval_logits(rm10_engine_t *e, const int32_t *tokens, int n,
                                       int logits_from, float *out_logits);
const float   *rm10_engine_logits(const rm10_engine_t *e);
int            rm10_engine_vocab_size(const rm10_engine_t *e);
void           rm10_engine_reset(rm10_engine_t *e);
void           rm10_engine_get_stats(const rm10_engine_t *e, rm10_engine_stats_t *st);
void           rm10_engine_destroy(rm10_engine_t *e);

#ifdef __cplusplus
}
#endif
