// genie_kld: perplexity + KL-divergence of a Genie (QNN HTP) model against a
// llama.cpp reference log-prob file (llama-perplexity --kl-divergence-base).
//
//   genie_kld <genie_config.json> <kld_base.bin> [start_chunk] [n_chunks]
//
// Prints one JSON line with the derived statistics and the raw sums, so runs over
// disjoint chunk ranges (with cooldowns in between) can be combined exactly.
//
// Same tokens, same scored positions and same statistics as
// llama-perplexity --kl-divergence, so the numbers compare 1:1 with llama.cpp:
// for each chunk of n_ctx tokens, positions first = n_ctx/2 .. n_ctx-2 are scored
// against tokens[j+1].
//
// Genie's public API exposes no per-position logits, so this uses a custom sampler
// (teacher forcing): the first first+1 tokens of the chunk are prefilled with
// GenieDialog_tokenQuery, then every "sampling" step receives the full logits of the
// current position, scores them, and returns the true next token. Scored logits after
// the first therefore come from the decode (AR-1) graph, i.e. what a user gets while
// generating.
#include <GenieCommon.h>
#include <GenieDialog.h>
#include <GenieSampler.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Kld {
  double sum_nll = 0, sum_nll2 = 0, sum_nll_base = 0, sum_nll_base2 = 0, sum_nll_nll_base = 0;
  double sum_kld = 0, sum_kld2 = 0, sum_p_diff = 0, sum_p_diff2 = 0;
  float max_p_diff = 0;
  size_t n_same_top = 0, count = 0;
};

struct State {
  int n_vocab = 0, nv = 0, first = 0;
  const int32_t* chunk_tokens = nullptr;  // n_ctx tokens of the current chunk
  const uint16_t* base = nullptr;         // reference records of the current chunk
  int step = 0, n_steps = 0;
  bool size_error = false;
  Kld kld;
};

// Same math as llama.cpp tools/perplexity/perplexity.cpp log_softmax(..., kld) (MIT).
void score(State& s, const float* logits, int tok, const uint16_t* base_log_prob) {
  const int n_vocab = s.n_vocab;
  Kld& kld = s.kld;
  float max_logit = logits[0];
  int imax = 0;
  for (int i = 1; i < n_vocab; ++i)
    if (logits[i] > max_logit) { max_logit = logits[i]; imax = i; }
  double sum_exp = 0.0;
  for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
  const float log_sum_exp = log(sum_exp);
  const float* d = (const float*)base_log_prob;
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

void sampler_cb(const uint32_t logitsSize, const void* logits, const uint32_t numTokens,
                int32_t* tokens, const void* userData) {
  State& s = *(State*)userData;
  // logitsSize is in bytes (float32 logits, dequantized by Genie)
  if (logitsSize != (uint32_t)s.n_vocab * sizeof(float)) s.size_error = true;
  const int pos = s.first + s.step;  // position whose logits these are
  const int next = s.chunk_tokens[pos + 1];
  if (!s.size_error && s.step < s.n_steps)
    score(s, (const float*)logits, next, s.base + (size_t)s.step * s.nv);
  for (uint32_t i = 0; i < numTokens; ++i) tokens[i] = next;  // teacher forcing
  ++s.step;
}

void token_cb(const uint32_t*, const uint32_t, const GenieDialog_SentenceCode_t, const void*) {}

std::string slurp(const char* p) {
  std::ifstream f(p);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <genie_config.json> <kld_base.bin> [start_chunk] [n_chunks]\n", argv[0]);
    return 1;
  }
  FILE* in = fopen(argv[2], "rb");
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
  const int start_chunk = std::min(n_chunk, argc > 3 ? atoi(argv[3]) : 0);
  const int use_chunks = std::min(n_chunk - start_chunk, argc > 4 ? atoi(argv[4]) : n_chunk);

  State s;
  s.n_vocab = n_vocab;
  s.nv = 2 * ((n_vocab + 1) / 2) + 4;
  s.first = n_ctx / 2;
  s.n_steps = n_ctx - 1 - s.first;
  std::vector<uint16_t> base((size_t)s.n_steps * s.nv);
  s.base = base.data();
  fprintf(stderr, "n_ctx=%d n_vocab=%d chunks %d..%d of %d, scored/chunk=%d\n", n_ctx, n_vocab, start_chunk,
          start_chunk + use_chunks - 1, n_chunk, s.n_steps);
  if (fseeko(in, (off_t)start_chunk * (off_t)(base.size() * 2), SEEK_CUR)) { perror("seek"); return 1; }

  if (GenieSampler_registerUserDataCallback("rm10_kld", sampler_cb, &s) != GENIE_STATUS_SUCCESS) {
    fprintf(stderr, "register sampler callback failed\n");
    return 1;
  }
  std::string cfg = slurp(argv[1]);
  GenieDialogConfig_Handle_t cfgh = nullptr;
  GenieDialog_Handle_t dlg = nullptr;
  if (GenieDialogConfig_createFromJson(cfg.c_str(), &cfgh) != GENIE_STATUS_SUCCESS ||
      GenieDialog_create(cfgh, &dlg) != GENIE_STATUS_SUCCESS) {
    fprintf(stderr, "dialog create failed (config must use sampler type custom, callback-name rm10_kld,\n"
                    " max-num-tokens = n_ctx-1-n_ctx/2, eos-token an unused id)\n");
    return 1;
  }

  std::vector<uint32_t> prompt(s.first + 1);
  for (int c = 0; c < use_chunks; ++c) {
    if (fread(base.data(), 2, base.size(), in) != base.size()) { fprintf(stderr, "short read\n"); return 1; }
    s.chunk_tokens = toks.data() + (size_t)(start_chunk + c) * n_ctx;
    s.step = 0;
    for (int j = 0; j <= s.first; ++j) prompt[j] = (uint32_t)s.chunk_tokens[j];
    Genie_Status_t st = GenieDialog_tokenQuery(dlg, prompt.data(), (uint32_t)prompt.size(),
                                               GENIE_DIALOG_SENTENCE_COMPLETE, token_cb, nullptr);
    if (st != GENIE_STATUS_SUCCESS && st != GENIE_STATUS_WARNING_CONTEXT_EXCEEDED) {
      fprintf(stderr, "chunk %d: tokenQuery failed (%d)\n", c, (int)st);
      return 1;
    }
    if (s.size_error) { fprintf(stderr, "logits size != n_vocab\n"); return 1; }
    if (s.step < s.n_steps) {
      fprintf(stderr, "chunk %d: only %d of %d positions scored (check max-num-tokens/eos)\n", c, s.step,
              s.n_steps);
      return 1;
    }
    GenieDialog_reset(dlg);
    const Kld& k = s.kld;
    fprintf(stderr, "[%d] ppl=%.4f kld=%.5f same_top=%.2f%%\n", start_chunk + c + 1, exp(k.sum_nll / k.count),
            k.sum_kld / k.count, 100.0 * k.n_same_top / k.count);
  }

  const Kld& k = s.kld;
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
         "\"sums\":{\"nll\":%.10g,\"nll2\":%.10g,\"nll_base\":%.10g,\"nll_base2\":%.10g,\"nll_nll_base\":%.10g,"
         "\"kld\":%.10g,\"kld2\":%.10g,\"p_diff\":%.10g,\"p_diff2\":%.10g,\"max_p_diff\":%.10g,"
         "\"n_same_top\":%zu,\"count\":%zu}}\n",
         start_chunk, use_chunks, n_ctx, k.count, ppl, ppl * sqrt(var_nll), ppl_base, mean_nll - mean_nll_base, kld_mean,
         kld_err, 100.0 * same_top, 100.0 * p_diff_rms, 100.0 * k.max_p_diff, k.sum_nll, k.sum_nll2,
         k.sum_nll_base, k.sum_nll_base2, k.sum_nll_nll_base, k.sum_kld, k.sum_kld2, k.sum_p_diff, k.sum_p_diff2,
         (double)k.max_p_diff, k.n_same_top, k.count);
  GenieDialog_free(dlg);
  GenieDialogConfig_free(cfgh);
  return 0;
}
