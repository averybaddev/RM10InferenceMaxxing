// Custom specialized Qwen3-4B-Instruct-2507 inference engine for RedMagic 10 Pro (SM8750).
// - Zero-copy mmap .rm10 prepacked 4-row-interleaved Q4_0 / Q4_1 + row-major Q6_K LM head.
// - Adaptive pinned thread pool: 2 prime cores (cpu7, cpu6) for B=1 decode (~70 GB/s DRAM
//   saturation with 6 cores asleep), 8 Oryon cores (cpu7..0) for B>1 prefill.
// - Fused RMSNorm+Q8_0, fused QKV, fused QK-Norm+RoPE+4-Q-per-KV FP16 GQA attention,
//   fused interleaved Gate+Up+SwiGLU.
#include "rm10.h"
#include "rm10_engine.h"
#include "rm10_format.h"
#include "rm10_htp.h"
#include "rm10_kernels.h"
#include "rm10_eagle3.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static_assert(offsetof(rm10_header_t, off_layers) == 324, "rm10_header_t packing mismatch");
static_assert(sizeof(rm10_header_t) == 860, "rm10_header_t size mismatch");

namespace {

using namespace rm10_ours;

static constexpr int PREFILL_CHUNK = 64;

struct LayerPtrs {
  const float               *attn_norm;
  const float               *q_norm;
  const float               *k_norm;
  const rm10_htp_q40_tile_t *w_q;
  const rm10_htp_q40_tile_t *w_k;
  const rm10_htp_q40_tile_t *w_v;
  const rm10_htp_q40_tile_t *w_qkv; // == w_q (w_q, w_k, w_v are contiguous 128B-aligned!)
  const rm10_htp_q40_tile_t *w_o;
  const float               *ffn_norm;
  const rm10_htp_q40_tile_t *w_gate;
  const rm10_htp_q40_tile_t *w_up;
  const void                *w_down;
  uint32_t                   down_type; // RM10_TYPE_Q4_0_HTP or RM10_TYPE_Q4_1_HTP
};

// Adaptive persistent thread pool:
// - tid 0 = caller thread (pinned to cpu7)
// - tid 1..max_nt-1 = worker threads (pinned to cpu6, cpu5..0)
// Between calls, workers park on condvar (0% CPU). Inside a step(active_nt),
// only workers [1..active_nt-1] are woken and spin on atomic gen/done (~40ns barrier).
struct AdaptivePool {
  int max_nt = 1;
  int active_nt = 1;
  void (*task_fn)(void *, int, int) = nullptr;
  void *task_ctx = nullptr;

  std::atomic<int> gen{0};
  std::atomic<int> done{0};
  std::atomic<int> spinning{0};
  std::atomic<bool> in_step{false};
  std::atomic<bool> quit{false};
  int step_start_gen = 0;

  std::mutex mu;
  std::condition_variable cv;

  pthread_t th[RM10_N_CPUS]{};
  struct WArg { AdaptivePool *pool; int tid; };
  WArg wargs[RM10_N_CPUS]{};

  // Default order: 6 homogeneous performance cores (cpu5..0, shared 12 MB L2, zero Tj fade)
  // first for decode, plus the 2 prime cores (cpu7, cpu6) for 8-core prefill.
  int cpu_map[RM10_N_CPUS]{5, 4, 3, 2, 1, 0, 7, 6};

  void init(int nt) {
    if (nt < 1) nt = 1;
    if (nt > RM10_N_CPUS) nt = RM10_N_CPUS;
    max_nt = nt;
    const char *cm = getenv("RM10_CPUS");
    if (cm && cm[0]) {
      bool used[RM10_N_CPUS] = {};
      int k = 0;
      const char *p = cm;
      while (*p && k < RM10_N_CPUS) {
        int c = atoi(p);
        if (c >= 0 && c < RM10_N_CPUS && !used[c]) {
          cpu_map[k++] = c;
          used[c] = true;
        }
        while (*p && *p != ',') p++;
        if (*p == ',') p++;
      }
      for (int i = 0; i < RM10_N_CPUS && k < RM10_N_CPUS; i++) {
        int c = rm10_cpu_order[i];
        if (!used[c]) { cpu_map[k++] = c; used[c] = true; }
      }
    }
    rm10_pin(cpu_map[0]);
    for (int t = 1; t < max_nt; t++) {
      wargs[t] = {this, t};
      pthread_create(&th[t], nullptr, &AdaptivePool::worker_entry, &wargs[t]);
    }
  }

  void destroy() {
    {
      std::lock_guard<std::mutex> lk(mu);
      in_step.store(false, std::memory_order_release);
      quit.store(true, std::memory_order_release);
    }
    cv.notify_all();
    for (int t = 1; t < max_nt; t++) pthread_join(th[t], nullptr);
  }

  void begin_step(int nt) {
    if (nt < 1) nt = 1;
    if (nt > max_nt) nt = max_nt;
    // Wait for any workers from a previous step to exit their spin loop
    while (spinning.load(std::memory_order_acquire) > 0) __asm__ volatile("yield");
    active_nt = nt;
    if (active_nt <= 1) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      step_start_gen = gen.load(std::memory_order_relaxed);
      in_step.store(true, std::memory_order_release);
    }
    cv.notify_all();
  }

  void end_step() {
    if (active_nt <= 1) return;
    in_step.store(false, std::memory_order_release);
    while (spinning.load(std::memory_order_acquire) > 0) __asm__ volatile("yield");
  }

  template <class F>
  void run(F &&fn) {
    if (active_nt <= 1) {
      fn(0, 1);
      return;
    }
    task_ctx = (void *)&fn;
    task_fn = [](void *ctx, int tid, int nt) { (*(F *)ctx)(tid, nt); };
    done.store(0, std::memory_order_relaxed);
    gen.fetch_add(1, std::memory_order_release);
    fn(0, active_nt);
    while (done.load(std::memory_order_acquire) < active_nt - 1) {
      __asm__ volatile("yield");
    }
  }

  // Dynamic atomic work-stealing over [0..total) in chunks of `chunk`:
  // eliminates straggler jitter (IRQs on cpu0) and auto-balances prime vs perf cores!
  template <class F>
  void run_dynamic(int total, int chunk, F &&fn) {
    if (active_nt <= 1) {
      fn(0, total);
      return;
    }
    std::atomic<int> cursor{0};
    run([&](int, int) {
      for (;;) {
        int a = cursor.fetch_add(chunk, std::memory_order_relaxed);
        if (a >= total) break;
        int b = (a + chunk < total) ? (a + chunk) : total;
        fn(a, b);
      }
    });
  }

  static void *worker_entry(void *arg) {
    WArg *wa = (WArg *)arg;
    AdaptivePool *p = wa->pool;
    int tid = wa->tid;
    rm10_pin(p->cpu_map[tid]);

    for (;;) {
      int my_gen = 0;
      {
        std::unique_lock<std::mutex> lk(p->mu);
        p->cv.wait(lk, [&] {
          return p->quit.load(std::memory_order_acquire) ||
                 (p->in_step.load(std::memory_order_acquire) && tid < p->active_nt);
        });
        if (p->quit.load(std::memory_order_acquire)) return nullptr;
        my_gen = p->step_start_gen;
        p->spinning.fetch_add(1, std::memory_order_acq_rel);
      }
      // Hot spin while this step is active
      while (p->in_step.load(std::memory_order_acquire)) {
        int cur = p->gen.load(std::memory_order_acquire);
        if (cur != my_gen) {
          my_gen = cur;
          p->task_fn(p->task_ctx, tid, p->active_nt);
          p->done.fetch_add(1, std::memory_order_release);
        } else {
          __asm__ volatile("yield");
        }
      }
      p->spinning.fetch_sub(1, std::memory_order_release);
    }
  }
};

}  // namespace

struct rm10_engine {
  rm10_engine_config_t cfg{};
  int fd = -1;
  uint8_t *mmap_base = nullptr;
  size_t mmap_size = 0;
  uint64_t mmap_file_off = 0;
  bool is_anon = false;

  HtpPrefillContext *htp = nullptr;
  bool kv_owned_by_htp = false;
  std::vector<float> htp_x_in;
  std::vector<float> htp_x_out;

  rm10_header_t hdr{};
  std::vector<LayerPtrs> layers;
  const float *out_norm = nullptr;
  const rm10_q6p_4row_t *tok_embd = nullptr;

  int max_ctx = 4096;
  int ctx_used = 0;

  // RoPE tables: [max_ctx * (head_dim / 2)]
  std::vector<float> cos_tab, sin_tab;

  // KV cache: [n_layers][n_kv_heads][max_ctx] in Q8_0 (136 B / 128-dim head = 1.88x smaller than FP16!)
  kv_q8_128_t *k_cache = nullptr;
  kv_q8_128_t *v_cache = nullptr;
  size_t kv_layer_heads_ctx = 0;

  // Scratch for Split-K FlashDecoding (8 KV heads x 3 splits = 24 balanced tasks)
  static constexpr int FLASH_SPLITS = 3;
  std::vector<q_group4_q8_t> flash_q;
  std::vector<flash_part_t>  flash_parts;
  std::vector<float>         flash_scores; // [NKV * max_ctx * 4] for Global-Max FlashDecoding

  // Scratch buffers for up to PREFILL_CHUNK tokens
  std::vector<float> x_buf;      // [CHUNK * dim]
  std::vector<float> qkv_buf;    // [CHUNK * (q_dim + 2*kv_dim)]
  std::vector<float> attn_buf;   // [CHUNK * q_dim]
  std::vector<float> ffn_mid;    // [CHUNK * hidden_dim]
  std::vector<q80_blk_t> xb_dim; // [CHUNK * (dim / 32)]
  std::vector<q80_blk_t> xb_q;   // [CHUNK * (q_dim / 32)]
  std::vector<q80_blk_t> xb_ff;  // [CHUNK * (hidden_dim / 32)]
  std::vector<q8k_256_t> xb_lm;  // [8 * (dim / 256)] for batched Q6_K LM head!
  std::vector<float> logits;     // [vocab_size]

  // Speculative decoding state (Prompt-Lookup N-gram and/or EAGLE-3 neural drafter)
  Eagle3Drafter *eagle3 = nullptr;
  bool spec_eagle3_enabled = true;
  bool spec_ngram = false;
  bool spec_stats_on = false;
  int  spec_k = 5;            // max draft tokens per verify step (1..7, verify batch = K+1 <= 8)
  int  spec_mode = 1;         // 0 = fixed chain, 1 = adaptive chain (default), 2 = adaptive tree
  int  spec_verify_nt = 8;    // threads for target batch verify (default 8 for M>=3)
  int  spec_draft_nt = 6;     // threads for EAGLE-3 draft (default 6 perf cores)

  std::vector<int32_t> token_history;    // committed tokens [0 .. ctx_used-1] for n-gram + EAGLE-3 sync
  std::vector<float>   pending_aux_h;    // target 3-layer aux hidden states waiting for EAGLE-3 advance
  int                  pending_aux_pos = 0; // target pos of pending_aux_h[0]
  int                  pending_aux_n   = 0; // number of tokens in pending_aux_h

  // Verified tokens buffered by speculative decode_step so callers keep calling decode_step() 1-by-1!
  int32_t spec_queue[16]{};
  int     spec_q_head = 0;
  int     spec_q_tail = 0;

  // Speculative decoding stats (printed on destroy when RM10_SPEC_STATS=1)
  int    spec_cycles = 0;
  int    spec_ngram_hits = 0;
  int    spec_total_drafted = 0;
  int    spec_total_accepted = 0;
  int    spec_total_emitted = 0;
  double t_spec_e3_sync = 0, t_spec_draft = 0, t_spec_verify = 0, t_spec_lm = 0;

  AdaptivePool pool;

  // Optional per-op profiler (enabled when env RM10_PROFILE=1)
  bool prof_on = false;
  int prof_steps = 0;
  double t_embd = 0, t_qkv = 0, t_attn = 0, t_o = 0, t_gu = 0, t_down40 = 0, t_down41 = 0;
  double t_normq = 0, t_lm = 0, t_sync = 0, t_argmax = 0;

  void print_profile() {
    if (!prof_on || prof_steps == 0) return;
    double n = (double)prof_steps;
    double tot = (t_embd + t_normq + t_qkv + t_attn + t_o + t_gu + t_down40 + t_down41 + t_lm + t_sync + t_argmax) / n * 1e3;
    fprintf(stderr,
            "\n=== RM10_PROFILE (%d decode steps, %.2f ms/tok = %.2f tok/s) ===\n"
            "  qkv      (318.5 MB): %5.2f ms (%5.1f GB/s)\n"
            "  attn     (GQA+RoPE): %5.2f ms\n"
            "  o_proj   (212.3 MB): %5.2f ms (%5.1f GB/s)\n"
            "  gate_up  (1008.6MB): %5.2f ms (%5.1f GB/s)\n"
            "  down_q40 (448.3 MB): %5.2f ms (%5.1f GB/s)\n"
            "  down_q41 ( 62.3 MB): %5.2f ms (%5.1f GB/s)\n"
            "  lm_head  (319.1 MB): %5.2f ms (%5.1f GB/s)\n"
            "  norm+q8  (quantize): %5.2f ms\n"
            "  sync+arg (pool+max): %5.2f ms (sync=%.2f argmax=%.2f embd=%.2f)\n",
            prof_steps, tot, 1000.0 / tot,
            t_qkv/n*1e3, 318.50496 / (t_qkv/n*1e3),
            t_attn/n*1e3,
            t_o/n*1e3, 212.33664 / (t_o/n*1e3),
            t_gu/n*1e3, 1008.59904 / (t_gu/n*1e3),
            t_down40/n*1e3, 448.26624 / (t_down40/n*1e3),
            t_down41/n*1e3, 62.25920 / (t_down41/n*1e3),
            t_lm/n*1e3, 319.06560 / (t_lm/n*1e3),
            t_normq/n*1e3,
            (t_sync+t_argmax+t_embd)/n*1e3, t_sync/n*1e3, t_argmax/n*1e3, t_embd/n*1e3);
  }

  void print_spec_stats() {
    if (!spec_stats_on || spec_cycles == 0) return;
    double mean_em = (double)spec_total_emitted / (double)spec_cycles;
    double acc_rate = spec_total_drafted > 0 ? 100.0 * spec_total_accepted / spec_total_drafted : 0.0;
    double tot_ms = (t_spec_e3_sync + t_spec_draft + t_spec_verify + t_spec_lm) * 1e3;
    fprintf(stderr,
            "\n=== RM10_SPEC_STATS (%d cycles, %d emitted, %.2f tok/cycle, acc=%.1f%% [%d/%d], ngram_hits=%d) ===\n"
            "  e3_sync: %6.1f ms (%.2f ms/cyc) | draft: %6.1f ms (%.2f ms/cyc)\n"
            "  verify:  %6.1f ms (%.2f ms/cyc) | lm_hd: %6.1f ms (%.2f ms/cyc) | eff=%.2f tok/s\n",
            spec_cycles, spec_total_emitted, mean_em, acc_rate, spec_total_accepted, spec_total_drafted, spec_ngram_hits,
            t_spec_e3_sync * 1e3, t_spec_e3_sync * 1e3 / spec_cycles,
            t_spec_draft * 1e3,   t_spec_draft * 1e3 / spec_cycles,
            t_spec_verify * 1e3,  t_spec_verify * 1e3 / spec_cycles,
            t_spec_lm * 1e3,      t_spec_lm * 1e3 / spec_cycles,
            tot_ms > 0 ? (spec_total_emitted / (tot_ms * 1e-3)) : 0.0);
  }

  void free_resources() {
    print_profile();
    print_spec_stats();
    if (eagle3) { delete eagle3; eagle3 = nullptr; }
    pool.destroy();
    if (!kv_owned_by_htp) {
      free(k_cache);
      free(v_cache);
    }
    k_cache = nullptr;
    v_cache = nullptr;
    if (htp) {
      htp_prefill_destroy(htp);
      htp = nullptr;
    }
    if (mmap_base && mmap_base != MAP_FAILED) {
      if (is_anon) free(mmap_base);
      else munmap(mmap_base, mmap_size);
    }
    mmap_base = nullptr;
    if (fd >= 0) close(fd);
    fd = -1;
  }

  void compute_lm_head(const float *x_vec, float *out_logits) {
    const int D = (int)hdr.dim;
    const int V4 = (int)(hdr.vocab_size >> 2);
    const int nb = D >> 8;
    rmsnorm_quantize_q8k(x_vec, out_norm, hdr.rms_eps, xb_lm.data(), D);
    pool.run_dynamic(V4, 256, [&](int r0, int r1) {
      gemv_q6p_4row_slice(tok_embd, xb_lm.data(), out_logits, r0, r1, nb);
    });
  }

  // Batched Q6_K_4ROW LM head with fused in-register greedy argmax for n_tok = 1..8!
  // Streams the 319 MB token_embd table ONCE from DRAM across all n_tok tokens (~6-8 ms total).
  void compute_lm_head_argmax_batch(const float *x_all, int n_tok, int32_t *out_argmax) {
    const int D = (int)hdr.dim;
    const int V4 = (int)(hdr.vocab_size >> 2);
    const int nb = D >> 8;
    for (int t = 0; t < n_tok; t++) {
      rmsnorm_quantize_q8k(x_all + (size_t)t * D, out_norm, hdr.rms_eps, xb_lm.data() + (size_t)t * nb, D);
    }
    // Dynamic work-stealing across heterogeneous cores (6 perf + 2 prime) so prime cores never sit idle!
    constexpr int CHUNK = 512;
    const int n_chunks = (V4 + CHUNK - 1) / CHUNK;
    std::vector<float>   bv_ch((size_t)n_chunks * 8, -1e30f);
    std::vector<int32_t> bi_ch((size_t)n_chunks * 8, 0);

    pool.run_dynamic(n_chunks, 1, [&](int c0, int c1) {
      for (int c = c0; c < c1; c++) {
        int r0 = c * CHUNK;
        int r1 = (r0 + CHUNK < V4) ? (r0 + CHUNK) : V4;
        float *bv = bv_ch.data() + (size_t)c * 8;
        int32_t *bi = bi_ch.data() + (size_t)c * 8;
        switch (n_tok) {
          case 8: gemm_q6p_4row_argmax_slice_m<8>(tok_embd, xb_lm.data(), nb, r0, r1, bv, bi); break;
          case 7: gemm_q6p_4row_argmax_slice_m<7>(tok_embd, xb_lm.data(), nb, r0, r1, bv, bi); break;
          case 6: gemm_q6p_4row_argmax_slice_m<6>(tok_embd, xb_lm.data(), nb, r0, r1, bv, bi); break;
          case 5: gemm_q6p_4row_argmax_slice_m<5>(tok_embd, xb_lm.data(), nb, r0, r1, bv, bi); break;
          case 4: gemm_q6p_4row_argmax_slice_m<4>(tok_embd, xb_lm.data(), nb, r0, r1, bv, bi); break;
          case 3: gemm_q6p_4row_argmax_slice_m<3>(tok_embd, xb_lm.data(), nb, r0, r1, bv, bi); break;
          case 2: gemm_q6p_4row_argmax_slice_m<2>(tok_embd, xb_lm.data(), nb, r0, r1, bv, bi); break;
          default: gemm_q6p_4row_argmax_slice_m<1>(tok_embd, xb_lm.data(), nb, r0, r1, bv, bi); break;
        }
      }
    });
    for (int t = 0; t < n_tok; t++) {
      float bv = -1e30f;
      int32_t bi = 0;
      for (int c = 0; c < n_chunks; c++) {
        float v = bv_ch[(size_t)c * 8 + t];
        if (v > bv) { bv = v; bi = bi_ch[(size_t)c * 8 + t]; }
      }
      out_argmax[t] = bi;
    }
  }

  // Prompt-lookup / self n-gram drafter (0 MB extra RAM, < 0.01 ms):
  // Searches recent token_history + last_tok for the most recent 4-gram or 3-gram match.
  int draft_ngram(int32_t last_tok, int max_k, int32_t *out_drafts) const {
    const int n = (int)token_history.size();
    if (n < 3) return 0;
    // Try 4-gram match first, then 3-gram match (most recent occurrence wins)
    for (int ng = 4; ng >= 3; ng--) {
      if (n < ng) continue;
      int32_t pat[4];
      for (int j = 0; j < ng - 1; j++) pat[j] = token_history[n - (ng - 1) + j];
      pat[ng - 1] = last_tok;
      // Search backwards from n - ng down to 0
      for (int i = n - ng; i >= 0; i--) {
        bool ok = true;
        for (int j = 0; j < ng; j++) {
          if (token_history[i + j] != pat[j]) { ok = false; break; }
        }
        if (ok) {
          int avail = n - (i + ng);
          int k = (avail < max_k) ? avail : max_k;
          if (k > 0) {
            for (int j = 0; j < k; j++) out_drafts[j] = token_history[i + ng + j];
            return k;
          }
        }
      }
    }
    return 0;
  }

  // Compact accepted tree branch KV slots [base_pos + keep_nodes[i]] -> [base_pos + i] (< 0.03 ms).
  // Since keep_nodes is strictly increasing (keep_nodes[i] >= i), in-place forward copy is safe!
  void compact_kv_branch(int base_pos, const int *keep_nodes, int n_keep) {
    const int L = (int)hdr.n_layers;
    const int NKV = (int)hdr.n_kv_heads;
    bool need_move = false;
    for (int i = 0; i < n_keep; i++) if (keep_nodes[i] != i) { need_move = true; break; }
    if (!need_move) return;
    for (int l = 0; l < L; l++) {
      kv_q8_128_t *kc_l = k_cache + (size_t)l * kv_layer_heads_ctx;
      kv_q8_128_t *vc_l = v_cache + (size_t)l * kv_layer_heads_ctx;
      for (int kh = 0; kh < NKV; kh++) {
        kv_q8_128_t *kc = kc_l + (size_t)kh * max_ctx + base_pos;
        kv_q8_128_t *vc = vc_l + (size_t)kh * max_ctx + base_pos;
        for (int i = 0; i < n_keep; i++) {
          int src = keep_nodes[i];
          if (src != i) {
            kc[i] = kc[src];
            vc[i] = vc[src];
          }
        }
      }
    }
  }

  // Run a chunk of `n_tok` (1..PREFILL_CHUNK) tokens starting at sequence position `start_pos`.
  // Does NOT call pool.begin_step/end_step (caller owns step scope).
  void forward_chunk(const int32_t *tokens, int n_tok, int start_pos,
                     int lm_from_in_chunk, float *out_logits_base,
                     const int *tap_layers = nullptr, float *aux_out = nullptr,
                     const int *tree_depth = nullptr, const uint16_t *tree_anc_mask = nullptr) {
    const int L = (int)hdr.n_layers;
    const int D = (int)hdr.dim;
    const int FF = (int)hdr.hidden_dim;
    const int NH = (int)hdr.n_heads;
    const int NKV = (int)hdr.n_kv_heads;
    const int HD = (int)hdr.head_dim;
    const int GQA = NH / NKV;
    const int Q_DIM = NH * HD;
    const int KV_DIM = NKV * HD;
    const int QKV_DIM = Q_DIM + 2 * KV_DIM;
    const int nb_d = D >> 5;
    const int nb_q = Q_DIM >> 5;
    const int nb_ff = FF >> 5;
    const int nb_emb = D >> 8;
    const int half_hd = HD >> 1;

    const bool prof = prof_on && n_tok == 1;
    double tp0 = 0;

    // 1. Input token embedding lookup
    if (prof) tp0 = rm10_now();
    for (int t = 0; t < n_tok; t++) {
      int32_t tok = tokens[t];
      if (tok < 0 || tok >= (int32_t)hdr.vocab_size) tok = 0;
      dequant_q6p_4row_one(tok_embd + (size_t)(tok >> 2) * nb_emb, tok & 3, x_buf.data() + (size_t)t * D, D);
    }
    if (prof) t_embd += rm10_now() - tp0;

    // 2. Transformer layers 0..L-1
    for (int l = 0; l < L; l++) {
      const LayerPtrs &lp = layers[l];

      // 2a. Fused attn RMSNorm + Q8_0 quantization
      if (prof) tp0 = rm10_now();
      if (n_tok == 1) {
        rmsnorm_quantize_q80(x_buf.data(), lp.attn_norm, hdr.rms_eps, xb_dim.data(), D);
      } else {
        pool.run([&](int tid, int nt) {
          for (int t = tid; t < n_tok; t += nt) {
            rmsnorm_quantize_q80(x_buf.data() + (size_t)t * D, lp.attn_norm, hdr.rms_eps,
                                 xb_dim.data() + (size_t)t * nb_d, D);
          }
        });
      }
      if (prof) { double tp1 = rm10_now(); t_normq += tp1 - tp0; tp0 = tp1; }

      // 2b. Fused QKV projection [6144 x 2560] (192 HTP 32-row tiles)
      const int qkv_ct = QKV_DIM >> 5;
      pool.run_dynamic(qkv_ct, 4, [&](int c0, int c1) {
        gemm_htp_q40_slice(lp.w_qkv, xb_dim.data(), nb_d, qkv_buf.data(), QKV_DIM, n_tok, c0, c1, nb_d, false);
      });
      if (prof) { double tp1 = rm10_now(); t_qkv += tp1 - tp0; tp0 = tp1; }

      // 2c. Fused QK-RMSNorm + RoPE + Q8_0 KV-cache store + SDOT GQA Attention (+ Global-Max FlashDecoding!)
      kv_q8_128_t *kc_l = k_cache + (size_t)l * kv_layer_heads_ctx;
      kv_q8_128_t *vc_l = v_cache + (size_t)l * kv_layer_heads_ctx;
      if (n_tok == 1 && start_pos >= 384) {
        const int pos = start_pos;
        const int n_total = pos + 1;
        float *qkv_t = qkv_buf.data();
        const float *cr = cos_tab.data() + (size_t)pos * half_hd;
        const float *sr = sin_tab.data() + (size_t)pos * half_hd;
        // Phase A: K/Q norm+RoPE + Q8_0 store across 8 KV heads
        pool.run_dynamic(NKV, 1, [&](int kh0, int kh1) {
          for (int kh = kh0; kh < kh1; kh++) {
            gqa_prepare_qkv_q8(qkv_t, qkv_t + Q_DIM, qkv_t + Q_DIM + KV_DIM,
                               lp.q_norm, lp.k_norm, hdr.rms_eps, cr, sr,
                               kc_l, vc_l, max_ctx, pos, kh, flash_q[kh]);
          }
        });
        // Phase B1: 24 balanced SDOT Q*K tasks -> flash_scores + local vmax
        pool.run_dynamic(NKV * FLASH_SPLITS, 1, [&](int t0, int t1) {
          for (int task = t0; task < t1; task++) {
            int kh = task / FLASH_SPLITS;
            int s  = task % FLASH_SPLITS;
            int p0 = (n_total * s) / FLASH_SPLITS;
            int p1 = (n_total * (s + 1)) / FLASH_SPLITS;
            gqa_q8_pass1_qk(flash_q[kh], kc_l + (size_t)kh * max_ctx, p0, p1,
                            flash_scores.data() + (size_t)kh * max_ctx * 4,
                            flash_parts[task].vmax);
          }
        });
        // Reduce global vmax per KV head (8 heads x 3 splits = 24 floats, < 0.1 us)
        float gmax_all[8][4];
        for (int kh = 0; kh < NKV; kh++) {
          float32x4_t gm = vld1q_f32(flash_parts[kh * FLASH_SPLITS].vmax);
          for (int s = 1; s < FLASH_SPLITS; s++) {
            gm = vmaxq_f32(gm, vld1q_f32(flash_parts[kh * FLASH_SPLITS + s].vmax));
          }
          vst1q_f32(gmax_all[kh], gm);
        }
        // Phase B2: 24 balanced sparse-skip Q8_0 V tasks using GLOBAL vmax (skips 90%+ V tokens!)
        pool.run_dynamic(NKV * FLASH_SPLITS, 1, [&](int t0, int t1) {
          for (int task = t0; task < t1; task++) {
            int kh = task / FLASH_SPLITS;
            int s  = task % FLASH_SPLITS;
            int p0 = (n_total * s) / FLASH_SPLITS;
            int p1 = (n_total * (s + 1)) / FLASH_SPLITS;
            flash_part_t &fp = flash_parts[task];
            gqa_q8_pass2_v_global(vc_l + (size_t)kh * max_ctx,
                                  flash_scores.data() + (size_t)kh * max_ctx * 4,
                                  gmax_all[kh], p0, p1,
                                  fp.out[0], fp.out[1], fp.out[2], fp.out[3], fp.vsum);
          }
        });
        // Phase C: Inline sum+normalize merge across the 3 splits (zero exp rescaling!)
        for (int kh = 0; kh < NKV; kh++) {
          gqa_flash_merge_global_kh(&flash_parts[kh * FLASH_SPLITS], FLASH_SPLITS, kh, attn_buf.data());
        }
      } else if (tree_depth && tree_anc_mask) {
        pool.run_dynamic(NKV, 1, [&](int kh0, int kh1) {
          for (int t = 0; t < n_tok; t++) {
            int rope_pos = start_pos + tree_depth[t];
            float *qkv_t = qkv_buf.data() + (size_t)t * QKV_DIM;
            gqa_attention_q8_tree_node(
                qkv_t, qkv_t + Q_DIM, qkv_t + Q_DIM + KV_DIM,
                attn_buf.data() + (size_t)t * Q_DIM,
                lp.q_norm, lp.k_norm, hdr.rms_eps,
                cos_tab.data() + (size_t)rope_pos * half_hd,
                sin_tab.data() + (size_t)rope_pos * half_hd,
                kc_l, vc_l, max_ctx, start_pos, t, tree_anc_mask[t], kh0, kh1);
          }
        });
      } else {
        pool.run_dynamic(NKV, 1, [&](int kh0, int kh1) {
          for (int t = 0; t < n_tok; t++) {
            int pos = start_pos + t;
            float *qkv_t = qkv_buf.data() + (size_t)t * QKV_DIM;
            gqa_attention_q8_slice(
                qkv_t, qkv_t + Q_DIM, qkv_t + Q_DIM + KV_DIM,
                attn_buf.data() + (size_t)t * Q_DIM,
                lp.q_norm, lp.k_norm, hdr.rms_eps,
                cos_tab.data() + (size_t)pos * half_hd,
                sin_tab.data() + (size_t)pos * half_hd,
                kc_l, vc_l, max_ctx, pos, kh0, kh1);
          }
        });
      }
      if (prof) { double tp1 = rm10_now(); t_attn += tp1 - tp0; tp0 = tp1; }

      // 2d. Quantize attn_out -> Q8_0, then O_proj [2560 x 4096] + Residual Add into x_buf
      if (n_tok == 1) {
        quantize_vec_q80(attn_buf.data(), xb_q.data(), Q_DIM);
      } else {
        pool.run([&](int tid, int nt) {
          for (int t = tid; t < n_tok; t += nt) {
            quantize_vec_q80(attn_buf.data() + (size_t)t * Q_DIM, xb_q.data() + (size_t)t * nb_q, Q_DIM);
          }
        });
      }
      if (prof) { double tp1 = rm10_now(); t_normq += tp1 - tp0; tp0 = tp1; }
      const int d_ct = D >> 5;
      pool.run_dynamic(d_ct, 2, [&](int c0, int c1) {
        gemm_htp_q40_slice(lp.w_o, xb_q.data(), nb_q, x_buf.data(), D, n_tok, c0, c1, nb_q, true);
      });
      if (prof) { double tp1 = rm10_now(); t_o += tp1 - tp0; tp0 = tp1; }

      // 2e. Fused FFN RMSNorm + Q8_0 quantization
      if (n_tok == 1) {
        rmsnorm_quantize_q80(x_buf.data(), lp.ffn_norm, hdr.rms_eps, xb_dim.data(), D);
      } else {
        pool.run([&](int tid, int nt) {
          for (int t = tid; t < n_tok; t += nt) {
            rmsnorm_quantize_q80(x_buf.data() + (size_t)t * D, lp.ffn_norm, hdr.rms_eps,
                                 xb_dim.data() + (size_t)t * nb_d, D);
          }
        });
      }
      if (prof) { double tp1 = rm10_now(); t_normq += tp1 - tp0; tp0 = tp1; }

      // 2f. Fused Gate + Up + SwiGLU (+ direct Q8_0 quantization for B=1: 1 ct = 1 q80_blk_t!)
      const int ff_ct = FF >> 5;
      if (n_tok == 1) {
        pool.run_dynamic(ff_ct, 4, [&](int c0, int c1) {
          gemv_htp_q40_gate_up_swiglu_q80_slice(lp.w_gate, lp.w_up, xb_dim.data(), xb_ff.data(), c0, c1, nb_d);
        });
        if (prof) { double tp1 = rm10_now(); t_gu += tp1 - tp0; tp0 = tp1; }
      } else {
        pool.run_dynamic(ff_ct, 4, [&](int c0, int c1) {
          gemm_htp_q40_gate_up_swiglu_q80_slice(lp.w_gate, lp.w_up, xb_dim.data(), nb_d,
                                               xb_ff.data(), nb_ff, n_tok, c0, c1, nb_d);
        });
        if (prof) { double tp1 = rm10_now(); t_gu += tp1 - tp0; tp0 = tp1; }
      }

      // 2g. Down [2560 x 9728] + Residual Add into x_buf
      pool.run_dynamic(d_ct, 2, [&](int c0, int c1) {
        if (lp.down_type == RM10_TYPE_Q4_1_HTP) {
          gemm_htp_q41_slice((const rm10_htp_q41_tile_t *)lp.w_down, xb_ff.data(), nb_ff,
                             x_buf.data(), D, n_tok, c0, c1, nb_ff, true);
        } else {
          gemm_htp_q40_slice((const rm10_htp_q40_tile_t *)lp.w_down, xb_ff.data(), nb_ff,
                             x_buf.data(), D, n_tok, c0, c1, nb_ff, true);
        }
      });
      if (prof) {
        double tp1 = rm10_now();
        if (lp.down_type == RM10_TYPE_Q4_1_HTP) t_down41 += tp1 - tp0;
        else t_down40 += tp1 - tp0;
      }
      if (tap_layers && aux_out) {
        for (int k = 0; k < 3; k++) {
          if (l == tap_layers[k]) {
            for (int t = 0; t < n_tok; t++) {
              memcpy(aux_out + ((size_t)t * 3 + k) * D, x_buf.data() + (size_t)t * D, (size_t)D * sizeof(float));
            }
          }
        }
      }
    }

    // 3. Final RMSNorm + LM Head (Q6_K) for requested token positions in this chunk
    if (lm_from_in_chunk >= 0 && lm_from_in_chunk < n_tok) {
      if (prof) tp0 = rm10_now();
      const size_t V = hdr.vocab_size;
      for (int t = lm_from_in_chunk; t < n_tok; t++) {
        float *dst = out_logits_base ? (out_logits_base + (size_t)(t - lm_from_in_chunk) * V) : logits.data();
        compute_lm_head(x_buf.data() + (size_t)t * D, dst);
      }
      if (prof) t_lm += rm10_now() - tp0;
    }
  }
};

extern "C" {

rm10_engine_t *rm10_engine_create(const rm10_engine_config_t *cfg) {
  auto *e = new rm10_engine();
  if (cfg) e->cfg = *cfg;
  if (e->cfg.max_ctx <= 0) e->cfg.max_ctx = 4096;
  if (e->cfg.decode_threads <= 0) e->cfg.decode_threads = 6;   // 6 homogeneous perf cores (cpu5..0)
  if (e->cfg.prefill_threads <= 0) e->cfg.prefill_threads = 8; // all 8 Oryon cores for compute-bound prefill
  e->max_ctx = e->cfg.max_ctx;
  const char *pe = getenv("RM10_PROFILE");
  e->prof_on = (pe && pe[0] == '1');
  int max_nt = e->cfg.prefill_threads > e->cfg.decode_threads ? e->cfg.prefill_threads : e->cfg.decode_threads;
  e->pool.init(max_nt);
  return e;
}

static int pread_all_parallel(AdaptivePool &pool, int fd, uint8_t *dst, size_t nbytes, uint64_t file_off) {
  constexpr size_t CHUNK = 16ULL * 1024 * 1024;
  int n_chunks = (int)((nbytes + CHUNK - 1) / CHUNK);
  std::atomic<int> err{0};
  pool.begin_step(std::min(6, pool.max_nt));
  pool.run_dynamic(n_chunks, 1, [&](int c0, int c1) {
    for (int c = c0; c < c1; c++) {
      size_t off = (size_t)c * CHUNK;
      size_t len = (off + CHUNK <= nbytes) ? CHUNK : (nbytes - off);
      size_t got = 0;
      while (got < len) {
        ssize_t r = pread(fd, dst + off + got, len - got, (off_t)(file_off + off + got));
        if (r <= 0) { err.store(1, std::memory_order_relaxed); return; }
        got += (size_t)r;
      }
    }
  });
  pool.end_step();
  return err.load() ? -1 : 0;
}

int rm10_engine_load(rm10_engine_t *e, const char *model_path) {
  e->fd = open(model_path, O_RDONLY);
  if (e->fd < 0) { perror("open .rm10"); return -1; }
  struct stat st{};
  if (fstat(e->fd, &st) != 0) { perror("fstat"); return -1; }
  const size_t file_size = (size_t)st.st_size;

  if (pread(e->fd, &e->hdr, sizeof(rm10_header_t), 0) != (ssize_t)sizeof(rm10_header_t)) {
    perror("pread header");
    return -1;
  }
  if (memcmp(e->hdr.magic, RM10_MAGIC, 8) != 0) {
    fprintf(stderr, "rm10_engine_load: bad magic (expected %s)\n", RM10_MAGIC);
    return -2;
  }

  const int L = (int)e->hdr.n_layers;
  const int D = (int)e->hdr.dim;
  const int FF = (int)e->hdr.hidden_dim;
  const int NH = (int)e->hdr.n_heads;
  const int NKV = (int)e->hdr.n_kv_heads;
  const int HD = (int)e->hdr.head_dim;
  const int Q_DIM = NH * HD;
  const int KV_DIM = NKV * HD;
  const int QKV_DIM = Q_DIM + 2 * KV_DIM;

  // Try Hexagon HTP v79 hybrid backend (unless RM10_NO_HTP=1):
  // Shares ONE physical rpcmem copy of layer weights + ONE physical rpcmem Q8_0 KV cache
  // between Hexagon HTP v79 (prefill) and 6-perf-core Oryon v2 CPU (decode)!
  e->htp = htp_prefill_create(e->hdr, e->max_ctx);
  uint8_t *w0_base = nullptr, *w1_base = nullptr;
  int split_layer = L / 2;
  uint64_t w0_file_off = e->hdr.off_layers[0];
  uint64_t w1_file_off = e->hdr.off_layers[split_layer];

  if (e->htp) {
    size_t w0_bytes = (size_t)(w1_file_off - w0_file_off);
    size_t w1_bytes = (size_t)(e->hdr.off_out_norm - w1_file_off);
    void *kc_ptr = nullptr, *vc_ptr = nullptr;
    if (htp_prefill_alloc_buffers(e->htp, w0_bytes, w1_bytes, split_layer,
                                  &w0_base, &w1_base, &kc_ptr, &vc_ptr) != 0 ||
        pread_all_parallel(e->pool, e->fd, w0_base, w0_bytes, w0_file_off) != 0 ||
        pread_all_parallel(e->pool, e->fd, w1_base, w1_bytes, w1_file_off) != 0) {
      fprintf(stderr, "rm10_engine_load: HTP buffer setup failed, falling back to CPU-only\n");
      htp_prefill_destroy(e->htp);
      e->htp = nullptr;
    } else {
      e->k_cache = (kv_q8_128_t *)kc_ptr;
      e->v_cache = (kv_q8_128_t *)vc_ptr;
      e->kv_owned_by_htp = true;
      uint64_t page_off = e->hdr.off_out_norm & ~4095ULL;
      e->mmap_file_off = page_off;
      e->mmap_size = file_size - (size_t)page_off;
      e->mmap_base = (uint8_t *)mmap(nullptr, e->mmap_size, PROT_READ, MAP_SHARED, e->fd, (off_t)page_off);
      if (e->mmap_base == MAP_FAILED) { perror("mmap tail"); return -1; }
    }
  }

  if (!e->htp) {
    e->mmap_file_off = 0;
    e->mmap_size = file_size;
    e->mmap_base = (uint8_t *)mmap(nullptr, e->mmap_size, PROT_READ, MAP_SHARED, e->fd, 0);
    if (e->mmap_base == MAP_FAILED) { perror("mmap"); return -1; }
    if (e->cfg.madvise_mode == 1) madvise(e->mmap_base, e->mmap_size, MADV_WILLNEED);
    else if (e->cfg.madvise_mode == 2) madvise(e->mmap_base, e->mmap_size, MADV_SEQUENTIAL);
  }

  e->layers.resize(L);
  std::vector<HtpLayerDescs> htp_descs(L);
  for (int l = 0; l < L; l++) {
    const uint8_t *base_ptr = nullptr;
    uint64_t p = 0;
    if (e->htp) {
      if (l < split_layer) {
        base_ptr = w0_base;
        p = e->hdr.off_layers[l] - w0_file_off;
      } else {
        base_ptr = w1_base;
        p = e->hdr.off_layers[l] - w1_file_off;
      }
    } else {
      base_ptr = e->mmap_base;
      p = e->hdr.off_layers[l];
    }
    auto take = [&](uint64_t bytes) -> const uint8_t * {
      p = rm10_align128(p);
      const uint8_t *ptr = base_ptr + p;
      p = rm10_align128(p + bytes);
      return ptr;
    };
    LayerPtrs &lp = e->layers[l];
    lp.attn_norm = (const float *)take((uint64_t)D * 4);
    lp.q_norm    = (const float *)take((uint64_t)HD * 4);
    lp.k_norm    = (const float *)take((uint64_t)HD * 4);
    lp.w_q       = (const rm10_htp_q40_tile_t *)take((uint64_t)(Q_DIM / 32) * (D / 32) * sizeof(rm10_htp_q40_tile_t));
    lp.w_k       = (const rm10_htp_q40_tile_t *)take((uint64_t)(KV_DIM / 32) * (D / 32) * sizeof(rm10_htp_q40_tile_t));
    lp.w_v       = (const rm10_htp_q40_tile_t *)take((uint64_t)(KV_DIM / 32) * (D / 32) * sizeof(rm10_htp_q40_tile_t));
    lp.w_qkv     = lp.w_q;
    lp.w_o       = (const rm10_htp_q40_tile_t *)take((uint64_t)(D / 32) * (Q_DIM / 32) * sizeof(rm10_htp_q40_tile_t));
    lp.ffn_norm  = (const float *)take((uint64_t)D * 4);
    lp.w_gate    = (const rm10_htp_q40_tile_t *)take((uint64_t)(FF / 32) * (D / 32) * sizeof(rm10_htp_q40_tile_t));
    lp.w_up      = (const rm10_htp_q40_tile_t *)take((uint64_t)(FF / 32) * (D / 32) * sizeof(rm10_htp_q40_tile_t));
    lp.down_type = e->hdr.layer_down_type[l];
    uint64_t down_tile = lp.down_type == RM10_TYPE_Q4_1_HTP ? sizeof(rm10_htp_q41_tile_t) : sizeof(rm10_htp_q40_tile_t);
    lp.w_down    = take((uint64_t)(D / 32) * (FF / 32) * down_tile);

    htp_descs[l] = {lp.attn_norm, lp.q_norm, lp.k_norm, lp.w_q, lp.w_k, lp.w_v, lp.w_o,
                    lp.ffn_norm, lp.w_gate, lp.w_up, lp.w_down, lp.down_type};
  }
  e->out_norm = (const float *)(e->mmap_base + (e->hdr.off_out_norm - e->mmap_file_off));
  e->tok_embd = (const rm10_q6p_4row_t *)(e->mmap_base + (e->hdr.off_tok_embd - e->mmap_file_off));

  if (e->htp) {
    if (htp_prefill_bind_weights(e->htp, htp_descs.data(), L) != 0) {
      fprintf(stderr, "rm10_engine_load: htp_prefill_bind_weights failed\n");
      return -4;
    }
  }

  // Precompute NeoX RoPE cos/sin table for [0..max_ctx)
  const int half_hd = HD >> 1;
  e->cos_tab.resize((size_t)e->max_ctx * half_hd);
  e->sin_tab.resize((size_t)e->max_ctx * half_hd);
  std::vector<double> inv_freq(half_hd);
  for (int i = 0; i < half_hd; i++) {
    inv_freq[i] = 1.0 / pow((double)e->hdr.rope_theta, (double)(2 * i) / (double)HD);
  }
  for (int pos = 0; pos < e->max_ctx; pos++) {
    for (int i = 0; i < half_hd; i++) {
      double ang = (double)pos * inv_freq[i];
      e->cos_tab[(size_t)pos * half_hd + i] = (float)cos(ang);
      e->sin_tab[(size_t)pos * half_hd + i] = (float)sin(ang);
    }
  }

  // Allocate CPU Q8_0 KV cache only if HTP didn't allocate the shared rpcmem KV cache
  e->kv_layer_heads_ctx = (size_t)NKV * e->max_ctx;
  if (!e->kv_owned_by_htp) {
    size_t kv_bytes = (size_t)L * e->kv_layer_heads_ctx * sizeof(kv_q8_128_t);
    if (posix_memalign((void **)&e->k_cache, 64, kv_bytes) != 0 ||
        posix_memalign((void **)&e->v_cache, 64, kv_bytes) != 0) {
      fprintf(stderr, "rm10_engine_load: KV cache alloc failed (%.1f MB x2)\n", kv_bytes / 1e6);
      return -3;
    }
  }
  e->flash_q.resize(NKV);
  e->flash_parts.resize(NKV * rm10_engine::FLASH_SPLITS);
  e->flash_scores.resize((size_t)NKV * e->max_ctx * 4);

  // Scratch buffers
  e->x_buf.resize((size_t)PREFILL_CHUNK * D);
  e->qkv_buf.resize((size_t)PREFILL_CHUNK * QKV_DIM);
  e->attn_buf.resize((size_t)PREFILL_CHUNK * Q_DIM);
  e->ffn_mid.resize((size_t)PREFILL_CHUNK * FF);
  e->xb_dim.resize((size_t)PREFILL_CHUNK * (D >> 5));
  e->xb_q.resize((size_t)PREFILL_CHUNK * (Q_DIM >> 5));
  e->xb_ff.resize((size_t)PREFILL_CHUNK * (FF >> 5));
  e->xb_lm.resize((size_t)8 * (D >> 8));
  e->logits.resize(e->hdr.vocab_size);
  e->ctx_used = 0;

  // Optional speculative decoding configuration via environment variables:
  //   RM10_EAGLE3=<path.rm10e3>   Enable EAGLE-3 neural drafter (+ optional n-gram fast path)
  //   RM10_SPEC=ngram             Enable zero-RAM prompt-lookup / self n-gram drafter
  //   RM10_SPEC_K=5               Draft tokens per verify cycle (1..7, default 5 -> verify M=6)
  //   RM10_VERIFY_THREADS=8       CPU threads for target batch verify (default prefill_threads=8)
  //   RM10_DRAFT_THREADS=6        CPU threads for EAGLE-3 draft (default decode_threads=6)
  //   RM10_SPEC_STATS=1           Print acceptance rate & timing breakdown on destroy
  if (const char *ss = getenv("RM10_SPEC_STATS")) e->spec_stats_on = (ss[0] == '1');
  if (const char *sk = getenv("RM10_SPEC_K")) {
    int k = atoi(sk);
    if (k >= 1 && k <= 7) e->spec_k = k;
  }
  if (const char *sm = getenv("RM10_SPEC_MODE")) {
    if (!strcmp(sm, "chain")) e->spec_mode = 0;
    else if (!strcmp(sm, "adaptive")) e->spec_mode = 1;
    else if (!strcmp(sm, "tree")) e->spec_mode = 2;
  }
  e->spec_verify_nt = e->cfg.prefill_threads;
  e->spec_draft_nt  = e->cfg.decode_threads;
  if (const char *vt = getenv("RM10_VERIFY_THREADS")) {
    int v = atoi(vt);
    if (v >= 1 && v <= 8) e->spec_verify_nt = v;
  }
  if (const char *dt = getenv("RM10_DRAFT_THREADS")) {
    int v = atoi(dt);
    if (v >= 1 && v <= 8) e->spec_draft_nt = v;
  }
  if (const char *sp = getenv("RM10_SPEC")) {
    if (strstr(sp, "ngram") != nullptr) e->spec_ngram = true;
  }
  if (const char *e3p = getenv("RM10_EAGLE3")) {
    if (e3p[0] != '\0') {
      auto *dr = new Eagle3Drafter();
      if (dr->load(e3p, e->max_ctx) == 0) {
        e->eagle3 = dr;
        e->pending_aux_h.reserve((size_t)e->max_ctx * 3 * D);
      } else {
        delete dr;
      }
    }
  }
  e->token_history.reserve(e->max_ctx);
  return 0;
}

static int htp_prefill_ub() {
  static int ub = []() {
    const char *e = getenv("RM10_HTP_UB");
    int v = e ? atoi(e) : 1024;
    return (v >= 64 && v <= 4096) ? v : 1024;
  }();
  return ub;
}

int rm10_engine_prefill(rm10_engine_t *e, const int32_t *tokens, int n, rm10_step_stats_t *st) {
  if (n <= 0 || e->ctx_used + n > e->max_ctx) return -1;
  double t0 = rm10_now();

  // Discard any unconsumed speculative tokens if a new turn starts mid-queue
  e->spec_q_head = e->spec_q_tail = 0;
  if ((int)e->token_history.size() > e->ctx_used) e->token_history.resize(e->ctx_used);
  const int D = (int)e->hdr.dim;
  const bool use_e3 = (e->eagle3 != nullptr && e->spec_eagle3_enabled);
  const bool want_aux = use_e3;
  if (want_aux) {
    // Trim pending_aux_h to actual ctx_used (handles early turn termination cleanly)
    int valid_pending = e->ctx_used - e->pending_aux_pos;
    if (valid_pending < 0) valid_pending = 0;
    if (valid_pending < e->pending_aux_n) {
      e->pending_aux_n = valid_pending;
      e->pending_aux_h.resize((size_t)e->pending_aux_n * 3 * D);
    }
    if (e->pending_aux_n == 0) e->pending_aux_pos = e->ctx_used;
    e->pending_aux_h.resize((size_t)(e->pending_aux_n + n) * 3 * D);
  }
  float *aux_write_base = want_aux ? (e->pending_aux_h.data() + (size_t)e->pending_aux_n * 3 * D) : nullptr;
  const int *taps = want_aux ? e->eagle3->tap_layers : nullptr;

  if (e->htp && n >= 4) {
    const int nb_emb = D >> 8;
    const int ub = htp_prefill_ub();
    int done = 0;
    while (done < n) {
      int c = (n - done < ub) ? (n - done) : ub;
      e->htp_x_in.resize((size_t)c * D);
      for (int t = 0; t < c; t++) {
        int32_t tok = tokens[done + t];
        if (tok < 0 || tok >= (int32_t)e->hdr.vocab_size) tok = 0;
        dequant_q6p_4row_one(e->tok_embd + (size_t)(tok >> 2) * nb_emb, tok & 3,
                             e->htp_x_in.data() + (size_t)t * D, D);
      }
      const bool last_chunk = (done + c == n);
      int out_from = last_chunk ? (c - 1) : -1;
      if (last_chunk) e->htp_x_out.resize(D);
      float *aux_c = aux_write_base ? (aux_write_base + (size_t)done * 3 * D) : nullptr;
      if (htp_prefill_run(e->htp, e->htp_x_in.data(), c, e->ctx_used + done,
                          out_from, last_chunk ? e->htp_x_out.data() : nullptr,
                          taps, aux_c) != 0) {
        return -2;
      }
      done += c;
    }
    e->pool.begin_step(e->cfg.decode_threads);
    e->compute_lm_head(e->htp_x_out.data(), e->logits.data());
    e->pool.end_step();
  } else {
    int nt = (n > 1) ? e->cfg.prefill_threads : e->cfg.decode_threads;
    e->pool.begin_step(nt);
    int done = 0;
    while (done < n) {
      int c = (n - done < PREFILL_CHUNK) ? (n - done) : PREFILL_CHUNK;
      int lm_from = (done + c == n) ? (c - 1) : -1;
      float *aux_c = aux_write_base ? (aux_write_base + (size_t)done * 3 * D) : nullptr;
      e->forward_chunk(tokens + done, c, e->ctx_used + done, lm_from, nullptr, taps, aux_c);
      done += c;
    }
    e->pool.end_step();
  }
  if (want_aux || e->spec_ngram) {
    e->token_history.insert(e->token_history.end(), tokens, tokens + n);
  }
  if (want_aux) {
    e->pending_aux_n += n;
    // Pre-sync EAGLE-3 on all [pending_aux_pos .. ctx_used + n - 2] tokens right now (inside prefill!)
    // so only the final 1 token waits for decode_step() — eliminates the ~200 ms decode stall!
    if (e->pending_aux_n > 1) {
      int n_sync = e->pending_aux_n - 1;
      std::vector<int32_t> shifted(n_sync);
      for (int i = 0; i < n_sync; i++) shifted[i] = e->token_history[e->pending_aux_pos + 1 + i];
      e->pool.begin_step(e->cfg.prefill_threads);
      e->eagle3->advance_from_aux(e->pool, e->tok_embd, shifted.data(), e->pending_aux_h.data(),
                                  n_sync, e->cos_tab.data(), e->sin_tab.data());
      e->pool.end_step();
      // Keep only the final pending aux hidden state (at target pos ctx_used + n - 1)
      memmove(e->pending_aux_h.data(), e->pending_aux_h.data() + (size_t)n_sync * 3 * D,
              (size_t)3 * D * sizeof(float));
      e->pending_aux_h.resize((size_t)3 * D);
      e->pending_aux_pos += n_sync;
      e->pending_aux_n = 1;
    }
  }
  e->ctx_used += n;
  if (st) { st->n_tokens = n; st->elapsed_s = rm10_now() - t0; }
  return 0;
}

int rm10_engine_decode_step(rm10_engine_t *e, int32_t token, int32_t *out_token, rm10_step_stats_t *st) {
  if (e->ctx_used >= e->max_ctx) return -1;
  double t0 = rm10_now();

  // Fast path: return pre-verified speculative token if caller passed the expected token!
  const bool use_e3 = (e->eagle3 != nullptr && e->spec_eagle3_enabled);
  if (e->spec_q_head < e->spec_q_tail) {
    int32_t next_tok = e->spec_queue[e->spec_q_head++];
    if (use_e3 || e->spec_ngram) e->token_history.push_back(token);
    e->ctx_used += 1;
    if (out_token) *out_token = next_tok;
    if (st) { st->n_tokens = 1; st->elapsed_s = rm10_now() - t0; }
    return 0;
  }

  // Speculative decoding path (Prompt-Lookup N-gram and/or EAGLE-3 adaptive tree/chain drafter)
  const bool spec_enabled = use_e3 || e->spec_ngram;
  if (spec_enabled && e->ctx_used + 2 <= e->max_ctx) {
    const int D = (int)e->hdr.dim;
    const int max_k = std::min(e->spec_k, e->max_ctx - e->ctx_used - 1);

    // 1. Sync EAGLE-3 KV cache with any committed target aux hidden states + `token`!
    if (use_e3 && e->pending_aux_n > 0) {
      double ts = rm10_now();
      std::vector<int32_t> shifted(e->pending_aux_n);
      for (int i = 0; i < e->pending_aux_n - 1; i++) {
        shifted[i] = e->token_history[e->pending_aux_pos + 1 + i];
      }
      shifted[e->pending_aux_n - 1] = token;
      int nt_sync = (e->pending_aux_n >= 8) ? e->cfg.prefill_threads : e->spec_draft_nt;
      e->pool.begin_step(nt_sync);
      e->eagle3->advance_from_aux(e->pool, e->tok_embd, shifted.data(), e->pending_aux_h.data(),
                                  e->pending_aux_n, e->cos_tab.data(), e->sin_tab.data());
      e->pool.end_step();
      e->pending_aux_n = 0;
      e->pending_aux_pos = e->ctx_used;
      e->t_spec_e3_sync += rm10_now() - ts;
    }

    // 2. Build draft tree (prefer 0-ms n-gram chain if enabled & hit, else EAGLE-3 adaptive tree/chain!)
    Eagle3Drafter::DraftTree tr{};
    tr.M = 1;
    tr.tokens[0] = token;
    tr.parent[0] = -1;
    tr.depth[0] = 0;
    tr.anc_mask[0] = 1u;
    tr.is_tree = false;

    if (e->spec_ngram && max_k >= 1) {
      int32_t nd[8];
      int kn = e->draft_ngram(token, max_k, nd);
      if (kn > 0) {
        e->spec_ngram_hits++;
        for (int k = 0; k < kn; k++) {
          int idx = tr.M++;
          tr.tokens[idx] = nd[k];
          tr.parent[idx] = k;
          tr.depth[idx] = k + 1;
          tr.anc_mask[idx] = tr.anc_mask[k] | (uint16_t)(1u << idx);
        }
      }
    }
    if (tr.M == 1 && use_e3 && e->eagle3->has_last_hidden && max_k >= 1) {
      double td = rm10_now();
      e->pool.begin_step(e->spec_draft_nt);
      e->eagle3->draft_plan(e->pool, e->tok_embd, token, max_k, e->spec_mode,
                            e->cos_tab.data(), e->sin_tab.data(), tr);
      e->pool.end_step();
      e->t_spec_draft += rm10_now() - td;
    }

    if (tr.M > 1) {
      // 3. Target batched verification on M nodes (chain or tree attention!)
      const int M = tr.M;
      std::vector<float> verify_aux;
      float *aux_ptr = nullptr;
      const int *taps = nullptr;
      if (use_e3) {
        verify_aux.resize((size_t)M * 3 * D);
        aux_ptr = verify_aux.data();
        taps = e->eagle3->tap_layers;
      }

      int32_t target_pred[8];
      int nt_ver = (M >= 3) ? e->spec_verify_nt : e->cfg.decode_threads;
      double tv0 = rm10_now();
      e->pool.begin_step(nt_ver);
      e->forward_chunk(tr.tokens, M, e->ctx_used, -1, nullptr, taps, aux_ptr,
                       tr.is_tree ? tr.depth : nullptr,
                       tr.is_tree ? tr.anc_mask : nullptr);
      double tv1 = rm10_now();
      e->compute_lm_head_argmax_batch(e->x_buf.data(), M, target_pred);
      e->pool.end_step();
      double tv2 = rm10_now();
      e->t_spec_verify += (tv1 - tv0);
      e->t_spec_lm     += (tv2 - tv1);

      // 4. Exact greedy tree walk: start at root node 0, follow matching children!
      int keep_nodes[8];
      int n_keep = 0;
      keep_nodes[n_keep++] = 0;  // root token is always committed
      int32_t emitted[8];
      int n_emit = 0;
      int cur = 0;
      while (true) {
        int32_t want = target_pred[cur];
        emitted[n_emit++] = want;
        int next_child = -1;
        for (int c = cur + 1; c < M; c++) {
          if (tr.parent[c] == cur && tr.tokens[c] == want) {
            next_child = c;
            break;
          }
        }
        if (next_child < 0) break;
        keep_nodes[n_keep++] = next_child;
        cur = next_child;
      }
      int n_accept = n_keep - 1;  // number of draft tokens accepted (n_emit == n_accept + 1)

      // Compact accepted branch KV slots into [ctx_used .. ctx_used + n_accept] (no-op for chain!)
      if (tr.is_tree) e->compact_kv_branch(e->ctx_used, keep_nodes, n_keep);

      // Queue remaining emitted tokens [1 .. n_emit-1] for zero-cost return on next decode_step calls
      e->spec_q_head = 0;
      e->spec_q_tail = 0;
      for (int i = 1; i < n_emit; i++) e->spec_queue[e->spec_q_tail++] = emitted[i];

      // Save aux hidden states for the `n_keep` accepted KV slots in exact compacted order!
      if (use_e3) {
        e->pending_aux_pos = e->ctx_used;
        e->pending_aux_n   = n_keep;
        e->pending_aux_h.resize((size_t)n_keep * 3 * D);
        for (int i = 0; i < n_keep; i++) {
          memcpy(e->pending_aux_h.data() + (size_t)i * 3 * D,
                 verify_aux.data() + (size_t)keep_nodes[i] * 3 * D,
                 (size_t)3 * D * sizeof(float));
        }
      }

      e->token_history.push_back(token);
      e->ctx_used += 1;
      e->spec_cycles++;
      e->spec_total_drafted  += (M - 1);
      e->spec_total_accepted += n_accept;
      e->spec_total_emitted  += n_emit;

      if (out_token) *out_token = emitted[0];
      if (st) { st->n_tokens = 1; st->elapsed_s = rm10_now() - t0; }
      return 0;
    }
  }

  // Standard B=1 decode step (also used for the very first token when ctx_used==0 with EAGLE-3)
  const int D = (int)e->hdr.dim;
  const bool want_aux = use_e3;
  float *aux_ptr = nullptr;
  const int *taps = nullptr;
  if (want_aux) {
    if (e->pending_aux_n == 0) e->pending_aux_pos = e->ctx_used;
    e->pending_aux_h.resize((size_t)(e->pending_aux_n + 1) * 3 * D);
    aux_ptr = e->pending_aux_h.data() + (size_t)e->pending_aux_n * 3 * D;
    taps = e->eagle3->tap_layers;
  }

  e->pool.begin_step(e->cfg.decode_threads);
  double ts1 = e->prof_on ? rm10_now() : 0;
  e->forward_chunk(&token, 1, e->ctx_used, 0, nullptr, taps, aux_ptr);
  double ts2 = e->prof_on ? rm10_now() : 0;
  e->pool.end_step();
  double ts3 = e->prof_on ? rm10_now() : 0;
  if (want_aux || e->spec_ngram) e->token_history.push_back(token);
  if (want_aux) e->pending_aux_n += 1;
  e->ctx_used += 1;

  // Fast NEON greedy argmax over vocab_size
  const float *lg = e->logits.data();
  const int V = (int)e->hdr.vocab_size;
  float32x4_t vmax0 = vdupq_n_f32(-1e30f), vmax1 = vdupq_n_f32(-1e30f);
  int i = 0;
  for (; i + 8 <= V; i += 8) {
    vmax0 = vmaxq_f32(vmax0, vld1q_f32(lg + i));
    vmax1 = vmaxq_f32(vmax1, vld1q_f32(lg + i + 4));
  }
  float best_v = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
  for (; i < V; i++) if (lg[i] > best_v) best_v = lg[i];
  int best_i = 0;
  for (int j = 0; j < V; j++) if (lg[j] == best_v) { best_i = j; break; }
  if (e->prof_on) {
    e->t_sync += (ts1 - t0) + (ts3 - ts2);
    e->t_argmax += rm10_now() - ts3;
    e->prof_steps++;
  }
  if (out_token) *out_token = best_i;
  if (st) { st->n_tokens = 1; st->elapsed_s = rm10_now() - t0; }
  return 0;
}

int rm10_engine_eval_logits(rm10_engine_t *e, const int32_t *tokens, int n,
                            int logits_from, float *out_logits) {
  if (n <= 0 || e->ctx_used + n > e->max_ctx) return -1;
  if (logits_from < 0) logits_from = 0;
  const size_t V = e->hdr.vocab_size;
  if (e->htp && n >= 4) {
    const int D = (int)e->hdr.dim;
    const int nb_emb = D >> 8;
    const int ub = htp_prefill_ub();
    int done = 0;
    while (done < n) {
      int c = (n - done < ub) ? (n - done) : ub;
      e->htp_x_in.resize((size_t)c * D);
      for (int t = 0; t < c; t++) {
        int32_t tok = tokens[done + t];
        if (tok < 0 || tok >= (int32_t)e->hdr.vocab_size) tok = 0;
        dequant_q6p_4row_one(e->tok_embd + (size_t)(tok >> 2) * nb_emb, tok & 3,
                             e->htp_x_in.data() + (size_t)t * D, D);
      }
      int chunk_end = done + c;
      int lm_from = -1;
      int n_out = 0;
      if (chunk_end > logits_from) {
        lm_from = (logits_from > done) ? (logits_from - done) : 0;
        n_out = c - lm_from;
        e->htp_x_out.resize((size_t)n_out * D);
      }
      if (htp_prefill_run(e->htp, e->htp_x_in.data(), c, e->ctx_used + done,
                          lm_from, n_out > 0 ? e->htp_x_out.data() : nullptr) != 0) {
        return -2;
      }
      if (n_out > 0) {
        size_t out_idx = (size_t)(done + lm_from - logits_from);
        e->pool.begin_step(e->cfg.prefill_threads);
        for (int s = 0; s < n_out; s++) {
          e->compute_lm_head(e->htp_x_out.data() + (size_t)s * D, out_logits + (out_idx + s) * V);
        }
        e->pool.end_step();
      }
      done += c;
    }
  } else {
    int nt = (n > 1) ? e->cfg.prefill_threads : e->cfg.decode_threads;
    e->pool.begin_step(nt);
    int done = 0;
    while (done < n) {
      int c = (n - done < PREFILL_CHUNK) ? (n - done) : PREFILL_CHUNK;
      int chunk_end = done + c;
      int lm_from = -1;
      float *dst = nullptr;
      if (chunk_end > logits_from) {
        lm_from = (logits_from > done) ? (logits_from - done) : 0;
        size_t out_idx = (size_t)(done + lm_from - logits_from);
        dst = out_logits + out_idx * V;
      }
      e->forward_chunk(tokens + done, c, e->ctx_used + done, lm_from, dst);
      done += c;
    }
    e->pool.end_step();
  }
  e->ctx_used += n;
  return 0;
}

const float *rm10_engine_logits(const rm10_engine_t *e) { return e->logits.data(); }
int rm10_engine_vocab_size(const rm10_engine_t *e) { return (int)e->hdr.vocab_size; }
void rm10_engine_reset(rm10_engine_t *e) {
  e->ctx_used = 0;
  e->spec_q_head = e->spec_q_tail = 0;
  e->token_history.clear();
  e->pending_aux_pos = 0;
  e->pending_aux_n = 0;
  e->pending_aux_h.clear();
  if (e->eagle3) e->eagle3->reset();
}

void rm10_engine_get_stats(const rm10_engine_t *e, rm10_engine_stats_t *st) {
  if (!st) return;
  st->rss_kb = rm10_self_status_kb("VmRSS");
  st->pss_kb = -1;
  FILE *f = fopen("/proc/self/smaps_rollup", "r");
  if (f) {
    char line[128];
    while (fgets(line, sizeof line, f))
      if (!strncmp(line, "Pss:", 4)) { st->pss_kb = atol(line + 4); break; }
    fclose(f);
  }
  st->ctx_used = e->ctx_used;
  st->max_ctx = e->max_ctx;
  st->vocab_size = (int)e->hdr.vocab_size;
  st->decode_threads = e->cfg.decode_threads;
  st->prefill_threads = e->cfg.prefill_threads;
  st->backend = e->htp ? "rm10-ours-htp+cpu" : "rm10-ours-cpu-sdot";
}

int rm10_engine_load_eagle3(rm10_engine_t *e, const char *eagle3_path) {
  if (!e) return -1;
  if (e->eagle3) {
    delete e->eagle3;
    e->eagle3 = nullptr;
  }
  e->pending_aux_pos = 0;
  e->pending_aux_n = 0;
  e->pending_aux_h.clear();
  if (!eagle3_path || eagle3_path[0] == '\0') {
    e->spec_eagle3_enabled = false;
    return 0;
  }
  auto *dr = new Eagle3Drafter();
  if (dr->load(eagle3_path, e->max_ctx) != 0) {
    delete dr;
    e->spec_eagle3_enabled = false;
    return -2;
  }
  e->eagle3 = dr;
  e->spec_eagle3_enabled = true;
  e->pending_aux_h.reserve((size_t)e->max_ctx * 3 * (size_t)e->hdr.dim);
  return 0;
}

void rm10_engine_set_spec(rm10_engine_t *e, int enable_eagle3, int enable_ngram,
                          int spec_mode, int spec_k) {
  if (!e) return;
  if (enable_eagle3 >= 0) e->spec_eagle3_enabled = (enable_eagle3 != 0);
  if (enable_ngram >= 0)  e->spec_ngram = (enable_ngram != 0);
  if (spec_mode >= 0 && spec_mode <= 2) e->spec_mode = spec_mode;
  if (spec_k >= 1 && spec_k <= 7)       e->spec_k = spec_k;
}

void rm10_engine_get_spec_stats(const rm10_engine_t *e, rm10_spec_stats_t *st) {
  if (!e || !st) return;
  st->cycles         = e->spec_cycles;
  st->drafted        = e->spec_total_drafted;
  st->accepted       = e->spec_total_accepted;
  st->emitted        = e->spec_total_emitted;
  st->ngram_hits     = e->spec_ngram_hits;
  st->eagle3_loaded  = e->eagle3 ? 1 : 0;
  st->eagle3_enabled = (e->eagle3 && e->spec_eagle3_enabled) ? 1 : 0;
  st->ngram_enabled  = e->spec_ngram ? 1 : 0;
  st->spec_mode      = e->spec_mode;
  st->spec_k         = e->spec_k;
}

void rm10_engine_reset_spec_stats(rm10_engine_t *e) {
  if (!e) return;
  e->spec_cycles = 0;
  e->spec_ngram_hits = 0;
  e->spec_total_drafted = 0;
  e->spec_total_accepted = 0;
  e->spec_total_emitted = 0;
  e->t_spec_e3_sync = 0;
  e->t_spec_draft = 0;
  e->t_spec_verify = 0;
  e->t_spec_lm = 0;
}

void rm10_engine_destroy(rm10_engine_t *e) {
  if (!e) return;
  e->free_resources();
  delete e;
}

}  // extern "C"
