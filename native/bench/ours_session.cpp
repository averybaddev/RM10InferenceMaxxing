// ours_session: cold-start, multi-turn and sustained scenarios on our custom RM10 engine.
// Identical harness (session_common.h) to llama_session and genie_session.
//   ours_session <cold|multiturn|sustained> <model.rm10> <tokens.txt> [-s seconds] [-td decode_t] [-tp prefill_t] [-c max_ctx] [-m madvise]
#include "rm10_engine.h"
#include "session_common.h"

#include <cstdlib>
#include <cstring>

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s <cold|multiturn|sustained> <model.rm10> <tokens.txt> [-s sec] [-td 2] [-tp 8] [-c 4096] [-m 0|1|2]\n", argv[0]);
    return 1;
  }
  const std::string mode = argv[1];
  const char *model_path = argv[2];
  const char *tok_path = argv[3];
  double seconds = 600.0;
  rm10_engine_config_t cfg{};
  cfg.max_ctx = 4096;
  cfg.decode_threads = 2;
  cfg.prefill_threads = 8;
  cfg.madvise_mode = 0;

  for (int i = 4; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "-s")) seconds = atof(argv[i + 1]);
    else if (!strcmp(argv[i], "-td")) cfg.decode_threads = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "-tp")) cfg.prefill_threads = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "-c")) cfg.max_ctx = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "-m")) cfg.madvise_mode = atoi(argv[i + 1]);
  }

  const double t0 = rm10::now_s();
  rm10_engine_t *eng = rm10_engine_create(&cfg);
  if (!eng || rm10_engine_load(eng, model_path) != 0) {
    fprintf(stderr, "failed to load %s\n", model_path);
    return 1;
  }
  const double t_load = rm10::now_s() - t0;

  rm10::Engine e;
  e.reset = [&] { rm10_engine_reset(eng); };
  e.generate = [&](const std::vector<int32_t> &in, int n_gen, const std::function<void()> &on_token) {
    if (rm10_engine_prefill(eng, in.data(), (int)in.size(), nullptr) != 0) return false;
    // Greedy argmax of prefill's last-token logits = first generated token
    const float *lg = rm10_engine_logits(eng);
    const int V = rm10_engine_vocab_size(eng);
    int32_t tok = 0;
    float best = lg[0];
    for (int i = 1; i < V; i++) if (lg[i] > best) { best = lg[i]; tok = i; }
    on_token();
    for (int k = 1; k < n_gen; k++) {
      int32_t next_tok = 0;
      if (rm10_engine_decode_step(eng, tok, &next_tok, nullptr) != 0) return false;
      tok = next_tok;
      on_token();
    }
    return true;
  };

  const auto toks = rm10::read_tokens(tok_path);
  const int rc = rm10::run(mode, seconds, toks, e, t_load);
  fflush(stdout);
  rm10_engine_destroy(eng);
  return rc;
}
