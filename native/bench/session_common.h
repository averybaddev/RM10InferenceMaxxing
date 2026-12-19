// Shared parts of llama_session and genie_session: identical scenarios, token inputs and
// timing rules for every engine. Scenarios (token ids come from a text file, so all engines
// read the same ids; EOS is ignored so every engine generates the same number of tokens):
//   cold       20-token prompt, 8 generated tokens. Time from launch (env RM10_T0, epoch ns,
//              taken by the shell right before exec) to the first token, model load included.
//   multiturn  5 turns in one context: 512 new tokens, then 4 x 128; 128 generated per turn.
//   sustained  rounds of 128-token prompt + 1024 generated tokens, context cleared between
//              rounds, until SECONDS have passed; one line per 64 generated tokens.
// Output: one JSON object per line on stdout, flushed (a killed run keeps its data).
#pragma once
#include <time.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace rm10 {

inline double now_s(clockid_t c = CLOCK_MONOTONIC) {
  timespec t;
  clock_gettime(c, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

inline long proc_kb(const char* file, const char* key) {
  std::ifstream f(file);
  std::string l;
  while (std::getline(f, l))
    if (l.rfind(key, 0) == 0) return atol(l.c_str() + strlen(key));
  return -1;
}

inline void print_memory() {
  printf("{\"pss_kb\":%ld,\"vmhwm_kb\":%ld,\"mem_available_kb\":%ld}\n", proc_kb("/proc/self/smaps_rollup", "Pss:"),
         proc_kb("/proc/self/status", "VmHWM:"), proc_kb("/proc/meminfo", "MemAvailable:"));
  fflush(stdout);
}

inline std::vector<int32_t> read_tokens(const char* path) {
  std::ifstream f(path);
  std::vector<int32_t> v;
  int32_t t;
  while (f >> t) v.push_back(t);
  return v;
}

// generate(tokens, n_gen, on_token): append tokens to the current context, generate exactly
// n_gen greedy tokens and call on_token() as each becomes available. reset(): empty context.
struct Engine {
  std::function<bool(const std::vector<int32_t>&, int, const std::function<void()>&)> generate;
  std::function<void()> reset;
};

inline int n_gen_for(const std::string& mode) { return mode == "cold" ? 8 : mode == "multiturn" ? 128 : 1024; }

// t_main: now_s(CLOCK_REALTIME) at the top of main; t_loaded: monotonic seconds spent loading.
inline int run(const std::string& mode, double seconds, const std::vector<int32_t>& toks, Engine& e, double t_load_s) {
  auto slice = [&](size_t a, size_t n) { return std::vector<int32_t>(toks.begin() + a, toks.begin() + a + n); };
  if (toks.size() < 1024) { fprintf(stderr, "need >= 1024 token ids\n"); return 1; }
  const int n_gen = n_gen_for(mode);

  if (mode == "cold") {
    const char* t0 = getenv("RM10_T0");
    double first = 0, t_first = 0, t_last = 0;
    int n = 0;
    const double q = now_s();
    bool ok = e.generate(slice(0, 20), n_gen, [&] {
      t_last = now_s();
      if (n++ == 0) { first = now_s(CLOCK_REALTIME); t_first = t_last; }
    });
    if (!ok || n != n_gen) { fprintf(stderr, "generate failed (%d tokens)\n", n); return 1; }
    printf("{\"launch_to_first_token_s\":%.4f,\"load_s\":%.4f,\"ttft_s\":%.4f}\n", t0 ? first - atof(t0) * 1e-9 : -1.0,
           t_load_s, t_first - q);
    print_memory();
    return 0;
  }

  // Short warm-up so one-time setup is not charged to turn 1 / round 1.
  if (!e.generate(slice(0, 20), 8, [] {})) { fprintf(stderr, "warm-up failed\n"); return 1; }
  e.reset();

  if (mode == "multiturn") {
    printf("{\"event\":\"multiturn_start\",\"unix\":%.3f}\n", now_s(CLOCK_REALTIME));
    fflush(stdout);
    size_t pos = 0;
    int ctx = 0;
    for (int turn = 1; turn <= 5; ++turn) {
      const size_t n_new = turn == 1 ? 512 : 128;
      auto p = slice(pos, n_new);
      pos += n_new;
      double t_first = 0, t_last = 0;
      int n = 0;
      const double q = now_s();
      bool ok = e.generate(p, n_gen, [&] { t_last = now_s(); if (n++ == 0) t_first = t_last; });
      if (!ok || n != n_gen) { fprintf(stderr, "turn %d failed (%d tokens)\n", turn, n); return 1; }
      printf("{\"turn\":%d,\"ctx_before\":%d,\"n_new\":%zu,\"ttft_ms\":%.2f,\"n_gen\":%d,\"decode_tps\":%.3f}\n", turn, ctx,
             n_new, (t_first - q) * 1e3, n, (n - 1) / (t_last - t_first));
      fflush(stdout);
      ctx += n_new + n;
    }
    print_memory();
    return 0;
  }

  if (mode == "sustained") {
    const int W = 64;
    const double start = now_s();
    printf("{\"event\":\"sustained_start\",\"unix\":%.3f}\n", now_s(CLOCK_REALTIME));
    fflush(stdout);
    long total = 0;
    for (int round = 1; now_s() - start < seconds; ++round) {
      e.reset();
      int n = 0;
      double t_w = 0;
      const double q = now_s();
      bool ok = e.generate(slice(0, 128), n_gen, [&] {
        const double t = now_s();
        if (n == 0) {
          printf("{\"round\":%d,\"t_s\":%.2f,\"ttft_ms\":%.2f}\n", round, t - start, (t - q) * 1e3);
          t_w = t;
        } else if (n % W == 0) {
          printf("{\"round\":%d,\"t_s\":%.2f,\"ctx\":%d,\"tps\":%.3f}\n", round, t - start, 128 + n, W / (t - t_w));
          fflush(stdout);
          t_w = t;
        }
        ++n;
      });
      total += n;
      if (!ok) { fprintf(stderr, "round %d failed\n", round); return 1; }
    }
    printf("{\"total_generated\":%ld,\"elapsed_s\":%.2f}\n", total, now_s() - start);
    print_memory();
    return 0;
  }
  fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 1;
}

}  // namespace rm10
