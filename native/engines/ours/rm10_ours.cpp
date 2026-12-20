// Custom specialized Qwen3-4B-Instruct-2507 inference engine for RedMagic 10 Pro (SM8750).
// - Zero-copy mmap .rm10 prepacked 4-row-interleaved Q4_0 / Q4_1 + row-major Q6_K LM head.
// - Adaptive pinned thread pool: 2 prime cores (cpu7, cpu6) for B=1 decode (~70 GB/s DRAM
//   saturation with 6 cores asleep), 8 Oryon cores (cpu7..0) for B>1 prefill.
// - Fused RMSNorm+Q8_0, fused QKV, fused QK-Norm+RoPE+4-Q-per-KV FP16 GQA attention,
//   fused interleaved Gate+Up+SwiGLU.
#include "rm10.h"
#include "rm10_engine.h"
#include "rm10_format.h"
#include "rm10_kernels.h"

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
  const float          *attn_norm;
  const float          *q_norm;
  const float          *k_norm;
  const rm10_q40_4row_t *w_qkv;
  const rm10_q40_4row_t *w_o;
  const float          *ffn_norm;
  const rm10_q40_4row_t *w_gate_up;
  const void           *w_down;
  uint32_t              down_type; // RM10_TYPE_Q4_0_4ROW or RM10_TYPE_Q4_1_4ROW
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
  bool is_anon = false;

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
  std::vector<q80_pair_t> xb_pair; // [(CHUNK/2) * max_n_blk] packed pairs for i8mm prefill
  std::vector<q8k_256_t> xb_lm;  // [dim / 256]
  std::vector<float> logits;     // [vocab_size]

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

  void free_resources() {
    print_profile();
    pool.destroy();
    free(k_cache); k_cache = nullptr;
    free(v_cache); v_cache = nullptr;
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

  // Run a chunk of `n_tok` (1..PREFILL_CHUNK) tokens starting at sequence position `start_pos`.
  // Does NOT call pool.begin_step/end_step (caller owns step scope).
  void forward_chunk(const int32_t *tokens, int n_tok, int start_pos,
                     int lm_from_in_chunk, float *out_logits_base) {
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

      // 2a. Fused attn RMSNorm + Q8_0 quantization (+ contiguous group-4 i8mm packing for n_tok > 1)
      if (prof) tp0 = rm10_now();
      const int n_groups = (n_tok + 7) >> 3;
      if (n_tok == 1) {
        rmsnorm_quantize_q80(x_buf.data(), lp.attn_norm, hdr.rms_eps, xb_dim.data(), D);
      } else {
        pool.run([&](int tid, int nt) {
          for (int g = tid; g < n_groups; g += nt) {
            int tb = g * 8, te = std::min(tb + 8, n_tok);
            for (int t = tb; t < te; t++) {
              rmsnorm_quantize_q80(x_buf.data() + (size_t)t * D, lp.attn_norm, hdr.rms_eps,
                                   xb_dim.data() + (size_t)t * nb_d, D);
            }
            pack_q80_group4(xb_dim.data(), nb_d, tb, n_tok, xb_pair.data() + (size_t)g * nb_d * 4, nb_d);
          }
        });
      }
      if (prof) { double tp1 = rm10_now(); t_normq += tp1 - tp0; tp0 = tp1; }

      // 2b. Fused QKV projection [6144 x 2560]
      const int qkv_r4 = QKV_DIM >> 2;
      pool.run_dynamic(qkv_r4, 32, [&](int r0, int r1) {
        if (n_tok == 1) {
          gemv_q40_slice(lp.w_qkv, xb_dim.data(), qkv_buf.data(), r0, r1, nb_d, false);
        } else {
          gemm_q40_i8mm_slice(lp.w_qkv, xb_pair.data(), qkv_buf.data(), QKV_DIM, n_tok, r0, r1, nb_d, false);
        }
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
          for (int g = tid; g < n_groups; g += nt) {
            int tb = g * 8, te = std::min(tb + 8, n_tok);
            for (int t = tb; t < te; t++) {
              quantize_vec_q80(attn_buf.data() + (size_t)t * Q_DIM, xb_q.data() + (size_t)t * nb_q, Q_DIM);
            }
            pack_q80_group4(xb_q.data(), nb_q, tb, n_tok, xb_pair.data() + (size_t)g * nb_q * 4, nb_q);
          }
        });
      }
      if (prof) { double tp1 = rm10_now(); t_normq += tp1 - tp0; tp0 = tp1; }
      const int d_r4 = D >> 2;
      pool.run_dynamic(d_r4, 16, [&](int r0, int r1) {
        if (n_tok == 1) {
          gemv_q40_slice(lp.w_o, xb_q.data(), x_buf.data(), r0, r1, nb_q, true);
        } else {
          gemm_q40_i8mm_slice(lp.w_o, xb_pair.data(), x_buf.data(), D, n_tok, r0, r1, nb_q, true);
        }
      });
      if (prof) { double tp1 = rm10_now(); t_o += tp1 - tp0; tp0 = tp1; }

      // 2e. Fused FFN RMSNorm + Q8_0 quantization
      if (n_tok == 1) {
        rmsnorm_quantize_q80(x_buf.data(), lp.ffn_norm, hdr.rms_eps, xb_dim.data(), D);
      } else {
        pool.run([&](int tid, int nt) {
          for (int g = tid; g < n_groups; g += nt) {
            int tb = g * 8, te = std::min(tb + 8, n_tok);
            for (int t = tb; t < te; t++) {
              rmsnorm_quantize_q80(x_buf.data() + (size_t)t * D, lp.ffn_norm, hdr.rms_eps,
                                   xb_dim.data() + (size_t)t * nb_d, D);
            }
            pack_q80_group4(xb_dim.data(), nb_d, tb, n_tok, xb_pair.data() + (size_t)g * nb_d * 4, nb_d);
          }
        });
      }
      if (prof) { double tp1 = rm10_now(); t_normq += tp1 - tp0; tp0 = tp1; }

      // 2f. Fused interleaved Gate + Up + SwiGLU (+ direct Q8_0 quantization for B=1!)
      const int ff_r4 = FF >> 2;
      if (n_tok == 1) {
        pool.run_dynamic(ff_r4, 32, [&](int r0, int r1) {
          gemv_q40_gate_up_swiglu_q80_slice(lp.w_gate_up, xb_dim.data(), xb_ff.data(), r0, r1, nb_d);
        });
        if (prof) { double tp1 = rm10_now(); t_gu += tp1 - tp0; tp0 = tp1; }
      } else {
        pool.run_dynamic(ff_r4, 32, [&](int r0, int r1) {
          gemm_q40_gate_up_swiglu_i8mm_slice(lp.w_gate_up, xb_pair.data(),
                                             ffn_mid.data(), FF, n_tok, r0, r1, nb_d);
        });
        if (prof) { double tp1 = rm10_now(); t_gu += tp1 - tp0; tp0 = tp1; }
        pool.run([&](int tid, int nt) {
          for (int g = tid; g < n_groups; g += nt) {
            int tb = g * 8, te = std::min(tb + 8, n_tok);
            for (int t = tb; t < te; t++) {
              quantize_vec_q80(ffn_mid.data() + (size_t)t * FF, xb_ff.data() + (size_t)t * nb_ff, FF);
            }
            pack_q80_group4(xb_ff.data(), nb_ff, tb, n_tok, xb_pair.data() + (size_t)g * nb_ff * 4, nb_ff);
          }
        });
        if (prof) { double tp1 = rm10_now(); t_normq += tp1 - tp0; tp0 = tp1; }
      }

      // 2g. Down [2560 x 9728] + Residual Add into x_buf
      pool.run_dynamic(d_r4, 16, [&](int r0, int r1) {
        if (n_tok == 1) {
          if (lp.down_type == RM10_TYPE_Q4_1_4ROW) {
            gemm_q41_slice((const rm10_q41_4row_t *)lp.w_down, xb_ff.data(), nb_ff,
                           x_buf.data(), D, 1, r0, r1, nb_ff, true);
          } else {
            gemv_q40_slice((const rm10_q40_4row_t *)lp.w_down, xb_ff.data(),
                           x_buf.data(), r0, r1, nb_ff, true);
          }
        } else {
          if (lp.down_type == RM10_TYPE_Q4_1_4ROW) {
            gemm_q41_i8mm_slice((const rm10_q41_4row_t *)lp.w_down, xb_pair.data(),
                                x_buf.data(), D, n_tok, r0, r1, nb_ff, true);
          } else {
            gemm_q40_i8mm_slice((const rm10_q40_4row_t *)lp.w_down, xb_pair.data(),
                                x_buf.data(), D, n_tok, r0, r1, nb_ff, true);
          }
        }
      });
      if (prof) {
        double tp1 = rm10_now();
        if (lp.down_type == RM10_TYPE_Q4_1_4ROW) t_down41 += tp1 - tp0;
        else t_down40 += tp1 - tp0;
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

int rm10_engine_load(rm10_engine_t *e, const char *model_path) {
  e->fd = open(model_path, O_RDONLY);
  if (e->fd < 0) { perror("open .rm10"); return -1; }
  struct stat st{};
  if (fstat(e->fd, &st) != 0) { perror("fstat"); return -1; }
  e->mmap_size = (size_t)st.st_size;
  if (e->cfg.madvise_mode == 3) {
    // Anonymous 2 MB-aligned copy with MADV_HUGEPAGE (eliminates 4 KiB DTLB misses!)
    void *buf = nullptr;
    if (posix_memalign(&buf, 2 * 1024 * 1024, e->mmap_size) != 0) { perror("memalign"); return -1; }
    madvise(buf, e->mmap_size, MADV_HUGEPAGE);
    size_t got = 0;
    while (got < e->mmap_size) {
      ssize_t r = pread(e->fd, (uint8_t *)buf + got, e->mmap_size - got, (off_t)got);
      if (r <= 0) { perror("pread"); free(buf); return -1; }
      got += (size_t)r;
    }
    e->mmap_base = (uint8_t *)buf;
    e->is_anon = true;
    close(e->fd); e->fd = -1;
  } else {
    e->mmap_base = (uint8_t *)mmap(nullptr, e->mmap_size, PROT_READ, MAP_SHARED, e->fd, 0);
    if (e->mmap_base == MAP_FAILED) { perror("mmap"); return -1; }
    if (e->cfg.madvise_mode == 1) madvise(e->mmap_base, e->mmap_size, MADV_WILLNEED);
    else if (e->cfg.madvise_mode == 2) madvise(e->mmap_base, e->mmap_size, MADV_SEQUENTIAL);
  }

  memcpy(&e->hdr, e->mmap_base, sizeof(rm10_header_t));
  if (memcmp(e->hdr.magic, RM10_MAGIC, 8) != 0) {
    fprintf(stderr, "rm10_engine_load: bad magic\n");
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

  e->layers.resize(L);
  for (int l = 0; l < L; l++) {
    uint64_t p = e->hdr.off_layers[l];
    auto take = [&](uint64_t bytes) -> const uint8_t * {
      p = rm10_align64(p);
      const uint8_t *ptr = e->mmap_base + p;
      p = rm10_align64(p + bytes);
      return ptr;
    };
    LayerPtrs &lp = e->layers[l];
    lp.attn_norm = (const float *)take((uint64_t)D * 4);
    lp.q_norm    = (const float *)take((uint64_t)HD * 4);
    lp.k_norm    = (const float *)take((uint64_t)HD * 4);
    lp.w_qkv     = (const rm10_q40_4row_t *)take((uint64_t)(QKV_DIM / 4) * (D / 32) * sizeof(rm10_q40_4row_t));
    lp.w_o       = (const rm10_q40_4row_t *)take((uint64_t)(D / 4) * (Q_DIM / 32) * sizeof(rm10_q40_4row_t));
    lp.ffn_norm  = (const float *)take((uint64_t)D * 4);
    lp.w_gate_up = (const rm10_q40_4row_t *)take((uint64_t)(FF / 4) * 2 * (D / 32) * sizeof(rm10_q40_4row_t));
    lp.down_type = e->hdr.layer_down_type[l];
    uint64_t down_blk = lp.down_type == RM10_TYPE_Q4_1_4ROW ? sizeof(rm10_q41_4row_t) : sizeof(rm10_q40_4row_t);
    lp.w_down    = take((uint64_t)(D / 4) * (FF / 32) * down_blk);
  }
  e->out_norm = (const float *)(e->mmap_base + e->hdr.off_out_norm);
  e->tok_embd = (const rm10_q6p_4row_t *)(e->mmap_base + e->hdr.off_tok_embd);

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

  // Allocate Q8_0 KV cache (136 B / head / token -> 153 MB total at ctx=4096 vs 288 MB FP16!)
  e->kv_layer_heads_ctx = (size_t)NKV * e->max_ctx;
  size_t kv_bytes = (size_t)L * e->kv_layer_heads_ctx * sizeof(kv_q8_128_t);
  if (posix_memalign((void **)&e->k_cache, 64, kv_bytes) != 0 ||
      posix_memalign((void **)&e->v_cache, 64, kv_bytes) != 0) {
    fprintf(stderr, "rm10_engine_load: KV cache alloc failed (%.1f MB x2)\n", kv_bytes / 1e6);
    return -3;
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
  int max_nb = std::max({D >> 5, Q_DIM >> 5, FF >> 5});
  e->xb_pair.resize((size_t)((PREFILL_CHUNK + 7) >> 3) * max_nb * 4);
  e->xb_lm.resize((size_t)(D >> 8));
  e->logits.resize(e->hdr.vocab_size);
  e->ctx_used = 0;
  return 0;
}

int rm10_engine_prefill(rm10_engine_t *e, const int32_t *tokens, int n, rm10_step_stats_t *st) {
  if (n <= 0 || e->ctx_used + n > e->max_ctx) return -1;
  double t0 = rm10_now();
  int nt = (n > 1) ? e->cfg.prefill_threads : e->cfg.decode_threads;
  e->pool.begin_step(nt);
  int done = 0;
  while (done < n) {
    int c = (n - done < PREFILL_CHUNK) ? (n - done) : PREFILL_CHUNK;
    int lm_from = (done + c == n) ? (c - 1) : -1;
    e->forward_chunk(tokens + done, c, e->ctx_used + done, lm_from, nullptr);
    done += c;
  }
  e->pool.end_step();
  e->ctx_used += n;
  if (st) { st->n_tokens = n; st->elapsed_s = rm10_now() - t0; }
  return 0;
}

int rm10_engine_decode_step(rm10_engine_t *e, int32_t token, int32_t *out_token, rm10_step_stats_t *st) {
  if (e->ctx_used >= e->max_ctx) return -1;
  double t0 = rm10_now();
  e->pool.begin_step(e->cfg.decode_threads);
  double ts1 = e->prof_on ? rm10_now() : 0;
  e->forward_chunk(&token, 1, e->ctx_used, 0, nullptr);
  double ts2 = e->prof_on ? rm10_now() : 0;
  e->pool.end_step();
  double ts3 = e->prof_on ? rm10_now() : 0;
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
  int nt = (n > 1) ? e->cfg.prefill_threads : e->cfg.decode_threads;
  const size_t V = e->hdr.vocab_size;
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
  e->ctx_used += n;
  return 0;
}

const float *rm10_engine_logits(const rm10_engine_t *e) { return e->logits.data(); }
int rm10_engine_vocab_size(const rm10_engine_t *e) { return (int)e->hdr.vocab_size; }
void rm10_engine_reset(rm10_engine_t *e) { e->ctx_used = 0; }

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
  st->backend = "rm10-ours-cpu-sdot";
}

void rm10_engine_destroy(rm10_engine_t *e) {
  if (!e) return;
  e->free_resources();
  delete e;
}

}  // extern "C"
