// ours_bench: quick pp/tg speed + greedy token dump benchmark for rm10_ours.
//   ours_bench <model.rm10> <tokens.txt> [-pp 512] [-tg 128] [-td 2] [-tp 8] [-reps 5] [-m 0|1|2] [-dump]
#include "rm10.h"
#include "rm10_engine.h"
#include "session_common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <model.rm10> <tokens.txt> [-pp 0] [-tg 128] [-td 2] [-tp 8] [-reps 5] [-m 0|1|2] [-dump]\n", argv[0]);
    return 1;
  }
  const char *model_path = argv[1];
  const char *tok_path = argv[2];
  int pp = 0, tg = 128, reps = 5, dump = 0;
  rm10_engine_config_t cfg{};
  cfg.max_ctx = 4096;
  cfg.decode_threads = 2;
  cfg.prefill_threads = 8;
  cfg.madvise_mode = 0;

  for (int i = 3; i < argc; i++) {
    if (!strcmp(argv[i], "-pp") && i + 1 < argc) pp = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-tg") && i + 1 < argc) tg = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-td") && i + 1 < argc) cfg.decode_threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-tp") && i + 1 < argc) cfg.prefill_threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-c") && i + 1 < argc) cfg.max_ctx = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-reps") && i + 1 < argc) reps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-m") && i + 1 < argc) cfg.madvise_mode = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-dump")) dump = 1;
  }
  if (pp + tg + 16 > cfg.max_ctx) cfg.max_ctx = pp + tg + 16;

  auto toks = rm10::read_tokens(tok_path);
  double tl0 = rm10_now();
  rm10_engine_t *eng = rm10_engine_create(&cfg);
  if (!eng || rm10_engine_load(eng, model_path) != 0) return 1;
  double t_load = rm10_now() - tl0;

  // Short warmup
  rm10_engine_prefill(eng, toks.data(), 4, nullptr);
  int32_t wt = 0;
  rm10_engine_decode_step(eng, toks[4], &wt, nullptr);
  rm10_engine_reset(eng);

  std::vector<double> pp_tps, tg_tps;
  std::vector<int32_t> dumped;
  for (int r = 0; r < reps; r++) {
    rm10_engine_reset(eng);
    if (pp > 0) {
      rm10_step_stats_t st{};
      rm10_engine_prefill(eng, toks.data(), pp, &st);
      pp_tps.push_back(pp / st.elapsed_s);
    }
    if (tg > 0) {
      int32_t tok = toks[0];
      if (pp > 0) {
        const float *lg = rm10_engine_logits(eng);
        int V = rm10_engine_vocab_size(eng);
        float best = lg[0]; tok = 0;
        for (int i = 1; i < V; i++) if (lg[i] > best) { best = lg[i]; tok = i; }
      }
      if (dump && r == 0) dumped.push_back(tok);
      double t0 = rm10_now();
      int steps = (pp > 0) ? (tg - 1) : tg;
      for (int k = 0; k < steps; k++) {
        int32_t next_tok = 0;
        rm10_engine_decode_step(eng, tok, &next_tok, nullptr);
        tok = next_tok;
        if (dump && r == 0) dumped.push_back(tok);
      }
      double dt = rm10_now() - t0;
      tg_tps.push_back(steps / dt);
    }
  }

  rm10_engine_stats_t est{};
  rm10_engine_get_stats(eng, &est);
  printf("load=%.3fs  td=%d tp=%d madv=%d  pss=%ldMB rss=%ldMB\n",
         t_load, cfg.decode_threads, cfg.prefill_threads, cfg.madvise_mode,
         est.pss_kb / 1024, est.rss_kb / 1024);
  if (!pp_tps.empty()) {
    printf("pp%d: median=%.2f tok/s (min=%.2f max=%.2f)\n", pp,
           rm10_median(pp_tps.data(), (int)pp_tps.size()), pp_tps.front(), pp_tps.back());
  }
  if (!tg_tps.empty()) {
    double med = rm10_median(tg_tps.data(), (int)tg_tps.size());
    printf("tg%d: median=%.2f tok/s (min=%.2f max=%.2f) [eff=%.1f GB/s]\n", tg,
           med, tg_tps.front(), tg_tps.back(), med * 2.37);
  }
  if (dump && !dumped.empty()) {
    printf("tokens:");
    for (int i = 0; i < (int)dumped.size() && i < 32; i++) printf(" %d", dumped[i]);
    printf("\n");
  }
  rm10_engine_destroy(eng);
  return 0;
}
