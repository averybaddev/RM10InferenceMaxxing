// llama_session: cold-start, multi-turn and sustained scenarios on llama.cpp (any backend).
//   llama_session <cold|multiturn|sustained> <model.gguf> <tokens.txt>
//       [-t N] [-C hexmask] [-dev NAME] [-ngl N] [-ub N] [-c N] [-fa on|auto] [-s seconds]
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <arm_neon.h>
#include <llama.h>

#include <algorithm>

#include "session_common.h"

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: see source\n"); return 1; }
  int threads = 8, ngl = 0, ub = 512, n_ctx = 4096;
  unsigned long mask = 0xff;
  const char* dev = nullptr;
  bool fa_on = false;
  double seconds = 600;
  for (int i = 4; i + 1 < argc; i += 2) {
    std::string a = argv[i];
    const char* v = argv[i + 1];
    if (a == "-t") threads = atoi(v);
    else if (a == "-C") mask = strtoul(v, nullptr, 16);
    else if (a == "-dev") dev = v;
    else if (a == "-ngl") ngl = atoi(v);
    else if (a == "-ub") ub = atoi(v);
    else if (a == "-c") n_ctx = atoi(v);
    else if (a == "-fa") fa_on = !strcmp(v, "on");
    else if (a == "-s") seconds = atof(v);
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
  }
  const std::string mode = argv[1];
  const double t0 = rm10::now_s();
  llama_log_set([](ggml_log_level l, const char* s, void*) { if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = ngl;
  ggml_backend_dev_t devs[2] = {nullptr, nullptr};
  if (dev) {
    devs[0] = ggml_backend_dev_by_name(dev);
    if (!devs[0]) { fprintf(stderr, "no device %s\n", dev); return 1; }
    mp.devices = devs;
  }
  llama_model* model = llama_model_load_from_file(argv[2], mp);
  if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = n_ctx;
  cp.n_batch = 2048;
  cp.n_ubatch = ub;
  cp.n_threads = cp.n_threads_batch = threads;
  if (fa_on) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
  // Same pinning as llama-bench -C mask --cpu-strict 1 --poll 50.
  ggml_threadpool_params tpp = ggml_threadpool_params_default(threads);
  for (int i = 0; i < 8; ++i) tpp.cpumask[i] = (mask >> i) & 1;
  tpp.strict_cpu = true;
  tpp.poll = 50;
  ggml_threadpool* tp = ggml_threadpool_new(&tpp);
  llama_attach_threadpool(ctx, tp, tp);

  const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  int32_t pending = -1;  // last generated token, not in the context yet
  double sample_s = 0;
  long sampled = 0;
  auto argmax = [&] {
    llama_synchronize(ctx);
    const double t = rm10::now_s();
    const float* l = llama_get_logits_ith(ctx, -1);
    // NEON max first, then find it: the logits may sit in slow (uncached) device memory.
    float32x4_t m = vdupq_n_f32(l[0]);
    int i = 0;
    for (; i + 4 <= n_vocab; i += 4) m = vmaxq_f32(m, vld1q_f32(l + i));
    float best = vmaxvq_f32(m);
    for (; i < n_vocab; ++i) best = std::max(best, l[i]);
    int b = 0;
    while (b < n_vocab - 1 && l[b] != best) ++b;
    sample_s += rm10::now_s() - t;
    ++sampled;
    return b;
  };
  rm10::Engine e;
  e.reset = [&] { llama_memory_clear(llama_get_memory(ctx), true); pending = -1; };
  e.generate = [&](const std::vector<int32_t>& in, int n, const std::function<void()>& on_token) {
    std::vector<llama_token> p;
    if (pending >= 0) p.push_back(pending);
    p.insert(p.end(), in.begin(), in.end());
    if (llama_decode(ctx, llama_batch_get_one(p.data(), p.size()))) return false;
    pending = argmax();
    on_token();
    for (int i = 1; i < n; ++i) {
      llama_token t = pending;
      if (llama_decode(ctx, llama_batch_get_one(&t, 1))) return false;
      pending = argmax();
      on_token();
    }
    return true;
  };
  const auto toks = rm10::read_tokens(argv[3]);
  const int rc = rm10::run(mode, seconds, toks, e, rm10::now_s() - t0);
  printf("{\"sample_ms_per_token\":%.4f}\n", 1e3 * sample_s / std::max(1L, sampled));
  fflush(stdout);
  llama_free(ctx);
  llama_model_free(model);
  ggml_threadpool_free(tp);
  return rc;
}
