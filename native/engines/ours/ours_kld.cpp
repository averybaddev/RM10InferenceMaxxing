// ours_kld: perplexity + KL-divergence of our custom RM10 engine against the F16
// llama.cpp reference log-prob file (identical scoring math to genie_kld & llama-perplexity).
//
//   ours_kld <model.rm10> <kld_base.bin> [start_chunk] [n_chunks] [-tp 8]
#include "rm10_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct Kld {
  double sum_nll = 0, sum_nll2 = 0, sum_nll_base = 0, sum_nll_base2 = 0, sum_nll_nll_base = 0;
  double sum_kld = 0, sum_kld2 = 0, sum_p_diff = 0, sum_p_diff2 = 0;
  float max_p_diff = 0;
  size_t n_same_top = 0, count = 0;
};

void score(Kld &kld, int n_vocab, const float *logits, int tok, const uint16_t *base_log_prob) {
  float max_logit = logits[0];
  int imax = 0;
  for (int i = 1; i < n_vocab; ++i)
    if (logits[i] > max_logit) { max_logit = logits[i]; imax = i; }
  double sum_exp = 0.0;
  for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
  const float log_sum_exp = log(sum_exp);
  const float *d = (const float *)base_log_prob;
  const float scale = d[0], min_log_prob = d[1];
  base_log_prob += 4;

  const float nll = max_logit + log_sum_exp - logits[tok];
  kld.sum_nll += nll; kld.sum_nll2 += nll * nll;
  const float nll_base = -(scale * base_log_prob[tok] + min_log_prob);
  kld.sum_nll_base += nll_base; kld.sum_nll_base2 += nll_base * nll_base;
  kld.sum_nll_nll_base += nll * nll_base;

  max_logit += log_sum_exp;
  double sum = 0;
  int imax_base = -1;
  float p_log_base_max = 0;
  for (int i = 0; i < n_vocab; ++i) {
    const float p_log_base = scale * base_log_prob[i] + min_log_prob;
    if (i == 0 || p_log_base > p_log_base_max) { p_log_base_max = p_log_base; imax_base = i; }
    if (p_log_base > -16.f) sum += expf(p_log_base) * (p_log_base - logits[i] + max_logit);
  }
  kld.sum_kld += sum; kld.sum_kld2 += sum * sum;
  ++kld.count;
  if (imax == imax_base) ++kld.n_same_top;
  const float p_diff = expf(-nll) - expf(-nll_base);
  kld.sum_p_diff += p_diff; kld.sum_p_diff2 += p_diff * p_diff;
  kld.max_p_diff = std::max(kld.max_p_diff, std::fabs(p_diff));
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <model.rm10> <kld_base.bin> [start_chunk] [n_chunks] [-tp 8]\n", argv[0]);
    return 1;
  }
  FILE *in = fopen(argv[2], "rb");
  if (!in) { perror(argv[2]); return 1; }
  char magic[8];
  int32_t n_ctx, n_vocab, n_chunk;
  if (fread(magic, 1, 8, in) != 8 || memcmp(magic, "_logits_", 8) ||
      fread(&n_ctx, 4, 1, in) != 1 || fread(&n_vocab, 4, 1, in) != 1 || fread(&n_chunk, 4, 1, in) != 1) {
    fprintf(stderr, "%s: not a llama.cpp log-prob file\n", argv[2]);
    return 1;
  }
  std::vector<int32_t> toks((size_t)n_ctx * n_chunk);
  if (fread(toks.data(), 4, toks.size(), in) != toks.size()) { fprintf(stderr, "short read\n"); return 1; }
  int start_chunk = 0, use_chunks = n_chunk, tp = 8;
  if (argc > 3 && argv[3][0] != '-') start_chunk = std::min(n_chunk, atoi(argv[3]));
  if (argc > 4 && argv[4][0] != '-') use_chunks = std::min(n_chunk - start_chunk, atoi(argv[4]));
  for (int i = 3; i + 1 < argc; i++) {
    if (!strcmp(argv[i], "-tp")) tp = atoi(argv[i + 1]);
  }

  const int nv = 2 * ((n_vocab + 1) / 2) + 4;
  const int first = n_ctx / 2;
  const int n_steps = n_ctx - 1 - first;
  std::vector<uint16_t> base((size_t)n_steps * nv);
  fprintf(stderr, "n_ctx=%d n_vocab=%d chunks %d..%d of %d, scored/chunk=%d, prefill_threads=%d\n",
          n_ctx, n_vocab, start_chunk, start_chunk + use_chunks - 1, n_chunk, n_steps, tp);
  if (fseeko(in, (off_t)start_chunk * (off_t)(base.size() * 2), SEEK_CUR)) { perror("seek"); return 1; }

  rm10_engine_config_t cfg{};
  cfg.max_ctx = n_ctx;
  cfg.decode_threads = 2;
  cfg.prefill_threads = tp;
  rm10_engine_t *eng = rm10_engine_create(&cfg);
  if (!eng || rm10_engine_load(eng, argv[1]) != 0) {
    fprintf(stderr, "failed to load %s\n", argv[1]);
    return 1;
  }
  if (rm10_engine_vocab_size(eng) != n_vocab) {
    fprintf(stderr, "vocab mismatch: engine %d vs ref %d\n", rm10_engine_vocab_size(eng), n_vocab);
    return 1;
  }

  // Scored positions are [first .. n_ctx - 2] = n_steps positions; we only need to run up to n_ctx - 1 tokens.
  std::vector<float> chunk_logits((size_t)n_steps * n_vocab);
  Kld k;
  for (int c = 0; c < use_chunks; ++c) {
    if (fread(base.data(), 2, base.size(), in) != base.size()) { fprintf(stderr, "short read\n"); return 1; }
    const int32_t *ct = toks.data() + (size_t)(start_chunk + c) * n_ctx;
    rm10_engine_reset(eng);
    if (rm10_engine_eval_logits(eng, ct, n_ctx - 1, first, chunk_logits.data()) != 0) {
      fprintf(stderr, "chunk %d eval failed\n", c);
      return 1;
    }
    for (int s = 0; s < n_steps; ++s) {
      score(k, n_vocab, chunk_logits.data() + (size_t)s * n_vocab,
            ct[first + s + 1], base.data() + (size_t)s * nv);
    }
    fprintf(stderr, "[%d/%d] ppl=%.4f kld=%.5f same_top=%.2f%%\n",
            start_chunk + c + 1, start_chunk + use_chunks,
            exp(k.sum_nll / k.count), k.sum_kld / k.count, 100.0 * k.n_same_top / k.count);
  }

  const double n = (double)k.count;
  const double mean_nll = k.sum_nll / n, mean_nll_base = k.sum_nll_base / n;
  const double ppl = exp(mean_nll), ppl_base = exp(mean_nll_base);
  const double var_nll = std::max(0.0, k.sum_nll2 / n - mean_nll * mean_nll) / (n - 1);
  const double kld_mean = k.sum_kld / n;
  const double kld_err = sqrt(std::max(0.0, k.sum_kld2 / n - kld_mean * kld_mean) / (n - 1));
  const double same_top = 1.0 * k.n_same_top / n;
  const double p_diff_rms = sqrt(k.sum_p_diff2 / n);
  printf("{\"start_chunk\":%d,\"chunks\":%d,\"n_ctx\":%d,\"count\":%zu,\"ppl\":%.6f,\"ppl_err\":%.6f,\"ppl_base\":%.6f,"
         "\"ln_ppl_ratio\":%.6f,\"kld_mean\":%.6f,\"kld_err\":%.6f,\"same_top_pct\":%.4f,"
         "\"rms_p_diff_pct\":%.4f,\"max_p_diff_pct\":%.4f,"
         "\"sums\":{\"count\":%zu,\"nll\":%.12g,\"nll2\":%.12g,\"nll_base\":%.12g,\"nll_base2\":%.12g,"
         "\"kld\":%.12g,\"kld2\":%.12g,\"p_diff\":%.12g,\"p_diff2\":%.12g,\"max_p_diff\":%.9g,\"n_same_top\":%zu}}\n",
         start_chunk, use_chunks, n_ctx, k.count, ppl, ppl * sqrt(var_nll), ppl_base, mean_nll - mean_nll_base,
         kld_mean, kld_err, 100.0 * same_top, 100.0 * p_diff_rms, 100.0 * k.max_p_diff,
         k.count, k.sum_nll, k.sum_nll2, k.sum_nll_base, k.sum_nll_base2,
         k.sum_kld, k.sum_kld2, k.sum_p_diff, k.sum_p_diff2, k.max_p_diff, k.n_same_top);
  rm10_engine_destroy(eng);
  return 0;
}
