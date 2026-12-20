// EAGLE-3 Neural Speculative Drafter (RM10E3v1, Q4_0 HTP-tiled) for Qwen3-4B-Instruct-2507.
// Single transformer layer (dim=2560, ff=9728, 32:8 GQA, 32K draft vocab, ~123 MB Q4_0).
// Reuses target model's token_embd and cos/sin RoPE tables, plus our exact HTP-tiled Q4_0
// and Q8_0 KV cache kernels (~1.8-2.0 ms per draft token on 6 perf cores!).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "rm10_format.h"
#include "rm10_kernels.h"

namespace rm10_ours {

struct __attribute__((packed)) rm10_eagle3_header_t {
  char     magic[8];          // "RM10E3v1"
  uint32_t version;           // 1
  uint32_t dim;               // 2560
  uint32_t hidden_dim;        // 9728 (or 12288)
  uint32_t n_heads;           // 32
  uint32_t n_kv_heads;        // 8
  uint32_t head_dim;          // 128
  uint32_t draft_vocab;       // 32000
  uint32_t target_vocab;      // 151936
  uint32_t reserved;
  float    rms_eps;           // 1e-6
  float    rope_theta;        // 1e6
  uint32_t tap_layers[3];     // [1, 17, 32]
  uint64_t off_d2t_target;
  uint64_t off_input_layernorm;
  uint64_t off_hidden_norm;
  uint64_t off_post_attn_norm;
  uint64_t off_out_norm;
  uint64_t off_w_fc;
  uint64_t off_w_q;
  uint64_t off_w_k;
  uint64_t off_w_v;
  uint64_t off_w_o;
  uint64_t off_w_gate;
  uint64_t off_w_up;
  uint64_t off_w_down;
  uint64_t off_lm_head;
};

struct Eagle3Drafter {
  rm10_eagle3_header_t hdr{};
  int      fd = -1;
  uint8_t *mapped = nullptr;
  size_t   file_size = 0;

  // Weight pointers into mmap'd file
  const int32_t             *d2t_target     = nullptr;
  const float               *input_ln       = nullptr;
  const float               *hidden_ln      = nullptr;
  const float               *post_attn_ln   = nullptr;
  const float               *out_ln         = nullptr;
  const rm10_htp_q40_tile_t *w_fc           = nullptr;
  const rm10_htp_q40_tile_t *w_q            = nullptr;
  const rm10_htp_q40_tile_t *w_k            = nullptr;
  const rm10_htp_q40_tile_t *w_v            = nullptr;
  const rm10_htp_q40_tile_t *w_o            = nullptr;
  const rm10_htp_q40_tile_t *w_gate         = nullptr;
  const rm10_htp_q40_tile_t *w_up           = nullptr;
  const rm10_htp_q40_tile_t *w_down         = nullptr;
  const rm10_htp_q40_tile_t *lm_head        = nullptr;

  int max_ctx = 4096;
  int kv_len = 0;
  int pos_shift = 0;  // configurable via RM10_E3_POS_SHIFT (0 default)
  int tap_layers[3] = {1, 17, 32};

  // 1-layer head-major Q8_0 KV cache: [n_kv_heads][max_ctx] (8.9 MB at 4096!)
  kv_q8_128_t *k_cache = nullptr;
  kv_q8_128_t *v_cache = nullptr;

  // Recurrent hidden state from the last committed/drafted position
  std::vector<float> last_hidden;
  bool has_last_hidden = false;

  // Scratch buffers (chunked at CHUNK=32 for 4x faster prompt sync!)
  static constexpr int E3_CHUNK = 32;
  std::vector<float>     emb_buf;
  std::vector<float>     feat_buf;
  std::vector<float>     q_buf, k_buf, v_buf, attn_buf;
  std::vector<float>     draft_logits;  // [draft_vocab] for exact top-2 + softmax confidence!
  std::vector<q80_blk_t> xb_3d;  // [E3_CHUNK * (3*D/32)]
  std::vector<q80_blk_t> xb_2d;  // [E3_CHUNK * (2*D/32)]
  std::vector<q80_blk_t> xb_d;   // [E3_CHUNK * (D/32)]
  std::vector<q80_blk_t> xb_q;   // [E3_CHUNK * (Q_DIM/32)]
  std::vector<q80_blk_t> xb_ff;  // [E3_CHUNK * (FF/32)]

  ~Eagle3Drafter() { unload(); }

  void unload() {
    if (k_cache) { free(k_cache); k_cache = nullptr; }
    if (v_cache) { free(v_cache); v_cache = nullptr; }
    if (mapped && mapped != MAP_FAILED) { munmap(mapped, file_size); mapped = nullptr; }
    if (fd >= 0) { close(fd); fd = -1; }
    kv_len = 0;
    has_last_hidden = false;
  }

  void reset() {
    kv_len = 0;
    has_last_hidden = false;
  }

  int load(const char *path, int max_ctx_in) {
    unload();
    max_ctx = max_ctx_in;
    fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "rm10_eagle3: cannot open %s\n", path); return -1; }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 4096) { unload(); return -2; }
    file_size = (size_t)st.st_size;
    mapped = (uint8_t *)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) { mapped = nullptr; unload(); return -3; }
    madvise(mapped, file_size, MADV_WILLNEED);

    memcpy(&hdr, mapped, sizeof(hdr));
    if (memcmp(hdr.magic, "RM10E3v1", 8) != 0) {
      fprintf(stderr, "rm10_eagle3: bad magic in %s\n", path);
      unload();
      return -4;
    }

    d2t_target   = (const int32_t *)(mapped + hdr.off_d2t_target);
    input_ln     = (const float *)(mapped + hdr.off_input_layernorm);
    hidden_ln    = (const float *)(mapped + hdr.off_hidden_norm);
    post_attn_ln = (const float *)(mapped + hdr.off_post_attn_norm);
    out_ln       = (const float *)(mapped + hdr.off_out_norm);
    w_fc         = (const rm10_htp_q40_tile_t *)(mapped + hdr.off_w_fc);
    w_q          = (const rm10_htp_q40_tile_t *)(mapped + hdr.off_w_q);
    w_k          = (const rm10_htp_q40_tile_t *)(mapped + hdr.off_w_k);
    w_v          = (const rm10_htp_q40_tile_t *)(mapped + hdr.off_w_v);
    w_o          = (const rm10_htp_q40_tile_t *)(mapped + hdr.off_w_o);
    w_gate       = (const rm10_htp_q40_tile_t *)(mapped + hdr.off_w_gate);
    w_up         = (const rm10_htp_q40_tile_t *)(mapped + hdr.off_w_up);
    w_down       = (const rm10_htp_q40_tile_t *)(mapped + hdr.off_w_down);
    lm_head      = (const rm10_htp_q40_tile_t *)(mapped + hdr.off_lm_head);

    tap_layers[0] = (int)hdr.tap_layers[0];
    tap_layers[1] = (int)hdr.tap_layers[1];
    tap_layers[2] = (int)hdr.tap_layers[2];
    if (const char *te = getenv("RM10_E3_TAPS")) {
      int a = 0, b = 0, c = 0;
      if (sscanf(te, "%d,%d,%d", &a, &b, &c) == 3) {
        tap_layers[0] = a; tap_layers[1] = b; tap_layers[2] = c;
      }
    }
    if (const char *ps = getenv("RM10_E3_POS_SHIFT")) pos_shift = atoi(ps);

    const size_t kv_bytes = (size_t)hdr.n_kv_heads * max_ctx * sizeof(kv_q8_128_t);
    if (posix_memalign((void **)&k_cache, 64, kv_bytes) != 0 ||
        posix_memalign((void **)&v_cache, 64, kv_bytes) != 0) {
      unload();
      return -5;
    }

    const int D = (int)hdr.dim;
    const int FF = (int)hdr.hidden_dim;
    const int Q_DIM = (int)(hdr.n_heads * hdr.head_dim);
    const int KV_DIM = (int)(hdr.n_kv_heads * hdr.head_dim);

    last_hidden.resize(D);
    draft_logits.resize(hdr.draft_vocab);
    emb_buf.resize((size_t)E3_CHUNK * D);
    feat_buf.resize((size_t)E3_CHUNK * D);
    q_buf.resize((size_t)E3_CHUNK * Q_DIM);
    k_buf.resize((size_t)E3_CHUNK * KV_DIM);
    v_buf.resize((size_t)E3_CHUNK * KV_DIM);
    attn_buf.resize((size_t)E3_CHUNK * Q_DIM);
    xb_3d.resize((size_t)E3_CHUNK * ((3 * D) >> 5));
    xb_2d.resize((size_t)E3_CHUNK * ((2 * D) >> 5));
    xb_d.resize((size_t)E3_CHUNK * (D >> 5));
    xb_q.resize((size_t)E3_CHUNK * (Q_DIM >> 5));
    xb_ff.resize((size_t)E3_CHUNK * (FF >> 5));
    return 0;
  }

  // Run the 1-layer EAGLE-3 midlayer on `n` tokens (1 <= n <= E3_CHUNK) at KV positions [start_pos..start_pos+n-1].
  // If `aux_h` != nullptr, projects `[n x 3*D]` via `w_fc` into `feat_buf`.
  // Otherwise (recurrent draft step, n == 1), uses `recurrent_in` (`[D]`) directly as `feat_buf`.
  // Writes output hidden states into `feat_buf` (and updates `last_hidden` with token n-1).
  template <typename Pool>
  void run_chunk(Pool &pool, const rm10_q6p_4row_t *tok_embd,
                 const int32_t *tokens, const float *aux_h, const float *recurrent_in,
                 int n, int start_pos,
                 const float *cos_tab, const float *sin_tab) {
    const int D = (int)hdr.dim;
    const int FF = (int)hdr.hidden_dim;
    const int NH = (int)hdr.n_heads;
    const int NKV = (int)hdr.n_kv_heads;
    const int HD = (int)hdr.head_dim;
    const int half_hd = HD >> 1;
    const int Q_DIM = NH * HD;
    const int KV_DIM = NKV * HD;
    const int nb_d = D >> 5;
    const int nb_2d = (2 * D) >> 5;
    const int nb_3d = (3 * D) >> 5;
    const int nb_q = Q_DIM >> 5;
    const int nb_ff = FF >> 5;
    const int nb_emb = D >> 8;

    // 1. Dequantize token embeddings from target's Q6_K_4ROW table
    for (int t = 0; t < n; t++) {
      int32_t tok = tokens[t];
      if (tok < 0 || tok >= (int32_t)hdr.target_vocab) tok = 0;
      dequant_q6p_4row_one(tok_embd + (size_t)(tok >> 2) * nb_emb, tok & 3,
                           emb_buf.data() + (size_t)t * D, D);
    }

    // 2. Features: fc(aux_h) when coming from target, or direct recurrent_in during autoregressive draft
    if (aux_h) {
      if (n == 1) {
        quantize_vec_q80(aux_h, xb_3d.data(), 3 * D);
      } else {
        pool.run([&](int tid, int nt) {
          for (int t = tid; t < n; t += nt) {
            quantize_vec_q80(aux_h + (size_t)t * 3 * D, xb_3d.data() + (size_t)t * nb_3d, 3 * D);
          }
        });
      }
      const int d_ct = D >> 5;
      pool.run_dynamic(d_ct, 2, [&](int c0, int c1) {
        gemm_htp_q40_slice(w_fc, xb_3d.data(), nb_3d, feat_buf.data(), D, n, c0, c1, nb_3d, false);
      });
    } else {
      memcpy(feat_buf.data(), recurrent_in, (size_t)n * D * sizeof(float));
    }

    // 3. Fused [RMSNorm(emb, input_ln), RMSNorm(feat, hidden_ln)] -> Q8_0[2*D]
    // (residual = feat_buf, kept intact!)
    if (n == 1) {
      rmsnorm_quantize_q80(emb_buf.data(),  input_ln,  hdr.rms_eps, xb_2d.data(),        D);
      rmsnorm_quantize_q80(feat_buf.data(), hidden_ln, hdr.rms_eps, xb_2d.data() + nb_d, D);
    } else {
      pool.run([&](int tid, int nt) {
        for (int t = tid; t < n; t += nt) {
          q80_blk_t *dst = xb_2d.data() + (size_t)t * nb_2d;
          rmsnorm_quantize_q80(emb_buf.data()  + (size_t)t * D, input_ln,  hdr.rms_eps, dst,        D);
          rmsnorm_quantize_q80(feat_buf.data() + (size_t)t * D, hidden_ln, hdr.rms_eps, dst + nb_d, D);
        }
      });
    }

    // 4. Q, K, V projections from [5120] input
    const int q_ct = Q_DIM >> 5, kv_ct = KV_DIM >> 5;
    const int qkv_ct = q_ct + 2 * kv_ct;
    pool.run_dynamic(qkv_ct, 4, [&](int c0, int c1) {
      for (int c = c0; c < c1; ) {
        if (c < q_ct) {
          int ce = (c1 < q_ct) ? c1 : q_ct;
          gemm_htp_q40_slice(w_q, xb_2d.data(), nb_2d, q_buf.data(), Q_DIM, n, c, ce, nb_2d, false);
          c = ce;
        } else if (c < q_ct + kv_ct) {
          int ce = (c1 < q_ct + kv_ct) ? c1 : (q_ct + kv_ct);
          gemm_htp_q40_slice(w_k, xb_2d.data(), nb_2d, k_buf.data(), KV_DIM, n, c - q_ct, ce - q_ct, nb_2d, false);
          c = ce;
        } else {
          int ce = c1;
          gemm_htp_q40_slice(w_v, xb_2d.data(), nb_2d, v_buf.data(), KV_DIM, n, c - q_ct - kv_ct, ce - q_ct - kv_ct, nb_2d, false);
          c = ce;
        }
      }
    });

    // 5. NeoX RoPE (NO QK-Norm!) + Q8_0 head-major KV cache store + SDOT GQA attention
    const float scale = 1.0f / sqrtf((float)HD);
    pool.run_dynamic(NKV, 1, [&](int kh0, int kh1) {
      float sc_buf[2048 * 4];
      for (int t = 0; t < n; t++) {
        const int pos = start_pos + t;
        const int rope_pos = (pos + pos_shift < max_ctx) ? (pos + pos_shift) : (max_ctx - 1);
        const float *cr = cos_tab + (size_t)rope_pos * half_hd;
        const float *sr = sin_tab + (size_t)rope_pos * half_hd;
        float *qt = q_buf.data() + (size_t)t * Q_DIM;
        float *kt = k_buf.data() + (size_t)t * KV_DIM;
        const float *vt = v_buf.data() + (size_t)t * KV_DIM;
        float *at = attn_buf.data() + (size_t)t * Q_DIM;

        for (int kh = kh0; kh < kh1; kh++) {
          float *kp = kt + kh * HD;
          head_rope_neox_only(kp, cr, sr, HD);
          const size_t slot = (size_t)kh * max_ctx + (size_t)pos;
          quantize_head128_q80(kp, k_cache + slot);
          quantize_head128_q80(vt + kh * HD, v_cache + slot);

          float *qp[4];
          for (int g = 0; g < 4; g++) {
            qp[g] = qt + (kh * 4 + g) * HD;
            head_rope_neox_only(qp[g], cr, sr, HD);
          }
          q_group4_q8_t qg;
          quantize_q_group4_q80(qp, scale, qg);

          const kv_q8_128_t *kc_kh = k_cache + (size_t)kh * max_ctx;
          const kv_q8_128_t *vc_kh = v_cache + (size_t)kh * max_ctx;
          float *o0 = at + (kh * 4 + 0) * HD;
          float *o1 = at + (kh * 4 + 1) * HD;
          float *o2 = at + (kh * 4 + 2) * HD;
          float *o3 = at + (kh * 4 + 3) * HD;
          memset(o0, 0, HD * sizeof(float));
          memset(o1, 0, HD * sizeof(float));
          memset(o2, 0, HD * sizeof(float));
          memset(o3, 0, HD * sizeof(float));

          const float32x4_t ds0 = vld1q_f32(qg.ds[0]), ds1 = vld1q_f32(qg.ds[1]);
          const float32x4_t ds2 = vld1q_f32(qg.ds[2]), ds3 = vld1q_f32(qg.ds[3]);
          float32x4_t gmax = vdupq_n_f32(-1e30f), gsum = vdupq_n_f32(0.0f);
          for (int tb = 0; tb <= pos; tb += 2048) {
            int te = (tb + 2048 <= pos) ? (tb + 2048) : (pos + 1);
            float32x4_t tmax = vdupq_n_f32(-1e30f);
            for (int p = tb; p < te; p++) {
              float32x4_t sv = dot_qk_q8_4heads(qg, kc_kh + p, ds0, ds1, ds2, ds3);
              vst1q_f32(sc_buf + (p - tb) * 4, sv);
              tmax = vmaxq_f32(tmax, sv);
            }
            float32x4_t new_max = vmaxq_f32(gmax, tmax);
            if (tb > 0) {
              float32x4_t corr = fast_expf_neon(vsubq_f32(gmax, new_max));
              gsum = vmulq_f32(gsum, corr);
              float ca[4];
              vst1q_f32(ca, corr);
              float *ops[4] = {o0, o1, o2, o3};
              for (int g = 0; g < 4; g++) {
                float32x4_t cv = vdupq_n_f32(ca[g]);
                for (int i = 0; i < HD; i += 4) vst1q_f32(ops[g] + i, vmulq_f32(vld1q_f32(ops[g] + i), cv));
              }
            }
            gmax = new_max;
            for (int p = tb; p < te; p++) {
              float32x4_t wv = fast_expf_neon(vsubq_f32(vld1q_f32(sc_buf + (p - tb) * 4), gmax));
              gsum = vaddq_f32(gsum, wv);
              if (vmaxvq_f32(wv) < 1e-6f) continue;
              accum_v_q8_4heads(vc_kh + p,
                                vgetq_lane_f32(wv, 0), vgetq_lane_f32(wv, 1),
                                vgetq_lane_f32(wv, 2), vgetq_lane_f32(wv, 3),
                                o0, o1, o2, o3);
            }
          }
          float vsum[4];
          vst1q_f32(vsum, gsum);
          float *ops[4] = {o0, o1, o2, o3};
          for (int g = 0; g < 4; g++) {
            float inv_s = 1.0f / vsum[g];
            for (int i = 0; i < HD; i += 4) vst1q_f32(ops[g] + i, vmulq_n_f32(vld1q_f32(ops[g] + i), inv_s));
          }
        }
      }
    });

    // 6. O_proj + residual add into feat_buf
    if (n == 1) {
      quantize_vec_q80(attn_buf.data(), xb_q.data(), Q_DIM);
    } else {
      pool.run([&](int tid, int nt) {
        for (int t = tid; t < n; t += nt) {
          quantize_vec_q80(attn_buf.data() + (size_t)t * Q_DIM, xb_q.data() + (size_t)t * nb_q, Q_DIM);
        }
      });
    }
    const int d_ct = D >> 5;
    pool.run_dynamic(d_ct, 2, [&](int c0, int c1) {
      gemm_htp_q40_slice(w_o, xb_q.data(), nb_q, feat_buf.data(), D, n, c0, c1, nb_q, true);
    });

    // 7. Post-attention RMSNorm + fused Gate+Up+SwiGLU -> Q8_0 + Down + residual add
    if (n == 1) {
      rmsnorm_quantize_q80(feat_buf.data(), post_attn_ln, hdr.rms_eps, xb_d.data(), D);
    } else {
      pool.run([&](int tid, int nt) {
        for (int t = tid; t < n; t += nt) {
          rmsnorm_quantize_q80(feat_buf.data() + (size_t)t * D, post_attn_ln, hdr.rms_eps,
                               xb_d.data() + (size_t)t * nb_d, D);
        }
      });
    }
    const int ff_ct = FF >> 5;
    if (n == 1) {
      pool.run_dynamic(ff_ct, 4, [&](int c0, int c1) {
        gemv_htp_q40_gate_up_swiglu_q80_slice(w_gate, w_up, xb_d.data(), xb_ff.data(), c0, c1, nb_d);
      });
    } else {
      pool.run_dynamic(ff_ct, 4, [&](int c0, int c1) {
        gemm_htp_q40_gate_up_swiglu_q80_slice(w_gate, w_up, xb_d.data(), nb_d,
                                             xb_ff.data(), nb_ff, n, c0, c1, nb_d);
      });
    }
    pool.run_dynamic(d_ct, 2, [&](int c0, int c1) {
      gemm_htp_q40_slice(w_down, xb_ff.data(), nb_ff, feat_buf.data(), D, n, c0, c1, nb_ff, true);
    });

    // Save pre-out_norm hidden state of the final token for autoregressive drafting
    memcpy(last_hidden.data(), feat_buf.data() + (size_t)(n - 1) * D, (size_t)D * sizeof(float));
    has_last_hidden = true;
  }

  // Advance EAGLE-3 KV cache with `n` committed target tokens and their `[n x 3*D]` aux hidden states.
  template <typename Pool>
  void advance_from_aux(Pool &pool, const rm10_q6p_4row_t *tok_embd,
                        const int32_t *tokens_shifted, const float *aux_h, int n,
                        const float *cos_tab, const float *sin_tab) {
    const int D = (int)hdr.dim;
    int done = 0;
    while (done < n) {
      int c = (n - done < E3_CHUNK) ? (n - done) : E3_CHUNK;
      run_chunk(pool, tok_embd, tokens_shifted + done, aux_h + (size_t)done * 3 * D,
                nullptr, c, kv_len + done, cos_tab, sin_tab);
      done += c;
    }
    kv_len += n;
  }

  // Compute top-2 draft tokens + exact softmax probabilities from `hidden_in` (~0.85 ms).
  template <typename Pool>
  void predict_top2(Pool &pool, const float *hidden_in,
                    int32_t &tok0, float &p0, int32_t &tok1, float &p1) {
    const int D = (int)hdr.dim;
    const int nb_d = D >> 5;
    const int V = (int)hdr.draft_vocab;
    const int v_ct = V >> 5;
    rmsnorm_quantize_q80(hidden_in, out_ln, hdr.rms_eps, xb_d.data(), D);

    float   b0v[8], b1v[8];
    int32_t b0i[8], b1i[8];
    for (int i = 0; i < 8; i++) { b0v[i] = b1v[i] = -1e30f; b0i[i] = b1i[i] = 0; }
    float *lg = draft_logits.data();
    pool.run([&](int tid, int nt) {
      int c0 = (v_ct * tid) / nt;
      int c1 = (v_ct * (tid + 1)) / nt;
      gemv_htp_q40_slice(lm_head, xb_d.data(), lg, c0, c1, nb_d, false);
      float v0 = -1e30f, v1 = -1e30f;
      int32_t i0 = 0, i1 = 0;
      const int r_end = c1 * 32;
      for (int r = c0 * 32; r < r_end; r++) {
        float v = lg[r];
        if (v > v0) { v1 = v0; i1 = i0; v0 = v; i0 = r; }
        else if (v > v1) { v1 = v; i1 = r; }
      }
      b0v[tid] = v0; b0i[tid] = i0;
      b1v[tid] = v1; b1i[tid] = i1;
    });
    float v0 = -1e30f, v1 = -1e30f;
    int32_t i0 = 0, i1 = 0;
    for (int i = 0; i < 8; i++) {
      if (b0v[i] > v0) { v1 = v0; i1 = i0; v0 = b0v[i]; i0 = b0i[i]; }
      else if (b0v[i] > v1) { v1 = b0v[i]; i1 = b0i[i]; }
      if (b1v[i] > v1) { v1 = b1v[i]; i1 = b1i[i]; }
    }
    // Fast NEON softmax denominator (only 32K floats -> < 0.03 ms!)
    float32x4_t vmax = vdupq_n_f32(v0);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int r = 0; r < V; r += 4) {
      vsum = vaddq_f32(vsum, fast_expf_neon(vsubq_f32(vld1q_f32(lg + r), vmax)));
    }
    float sum_e = vaddvq_f32(vsum);
    float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    tok0 = d2t_target[i0];
    tok1 = d2t_target[i1];
    p0 = inv_sum;
    p1 = expf(v1 - v0) * inv_sum;
  }

  // Greedy argmax from `hidden_in` via `out_ln` + 32K Q4_0 `lm_head` -> resolved target token ID.
  template <typename Pool>
  int32_t predict_next_token(Pool &pool, const float *hidden_in) {
    const int D = (int)hdr.dim;
    const int nb_d = D >> 5;
    const int v_ct = (int)hdr.draft_vocab >> 5;
    rmsnorm_quantize_q80(hidden_in, out_ln, hdr.rms_eps, xb_d.data(), D);

    float   best_v[8];
    int32_t best_i[8];
    for (int i = 0; i < 8; i++) { best_v[i] = -1e30f; best_i[i] = 0; }
    pool.run([&](int tid, int nt) {
      int c0 = (v_ct * tid) / nt;
      int c1 = (v_ct * (tid + 1)) / nt;
      gemv_htp_q40_argmax_slice(lm_head, xb_d.data(), c0, c1, nb_d, best_v[tid], best_i[tid]);
    });
    float bv = best_v[0];
    int32_t bi = best_i[0];
    for (int i = 1; i < 8; i++) {
      if (best_v[i] > bv) { bv = best_v[i]; bi = best_i[i]; }
    }
    return d2t_target[bi];
  }

  // Speculative draft tree node list (node 0 is root token, nodes 1..M-1 are drafts).
  struct DraftTree {
    int      M = 1;           // total nodes including root (1, 2, 4, 6)
    int32_t  tokens[8]{};
    int      parent[8]{};     // parent[0] = -1
    int      depth[8]{};      // depth[0] = 0
    uint16_t anc_mask[8]{};   // bitmask of ancestors in [0..i] (includes self)
    bool     is_tree = false; // true if any branching exists (needs tree attention mask)
  };

  // Draft adaptive confidence-gated chain or tree (M in {1, 2, 4, 6} -> always hits even i8mm!).
  // mode: 0 = fixed chain (K), 1 = adaptive chain, 2 = adaptive tree (default).
  template <typename Pool>
  void draft_plan(Pool &pool, const rm10_q6p_4row_t *tok_embd,
                  int32_t root_tok, int max_k, int mode,
                  const float *cos_tab, const float *sin_tab,
                  DraftTree &tr) {
    tr.M = 1;
    tr.tokens[0] = root_tok;
    tr.parent[0] = -1;
    tr.depth[0] = 0;
    tr.anc_mask[0] = 1u;
    tr.is_tree = false;
    if (max_k <= 0) return;

    auto add_node = [&](int32_t tok, int par) -> int {
      int idx = tr.M++;
      tr.tokens[idx] = tok;
      tr.parent[idx] = par;
      tr.depth[idx] = tr.depth[par] + 1;
      tr.anc_mask[idx] = tr.anc_mask[par] | (uint16_t)(1u << idx);
      return idx;
    };

    if (mode == 0) {
      // Fixed linear chain of max_k tokens
      int32_t d[8];
      draft_chain(pool, tok_embd, max_k, cos_tab, sin_tab, d);
      for (int k = 0; k < max_k; k++) add_node(d[k], k);
      return;
    }

    // Step 0: top-2 prediction from committed last_hidden (only 0.85 ms!)
    int32_t t0 = 0, t1 = 0;
    float p0 = 0.0f, p1 = 0.0f;
    predict_top2(pool, last_hidden.data(), t0, p0, t1, p1);

    // Gate: skip speculation on very uncertain tokens (0 wasted verify latency!)
    if (p0 < 0.25f && (mode == 1 || (p0 + p1) < 0.45f)) {
      return;  // M = 1 (pure B=1 decode!)
    }

    // Add primary depth-1 draft node (idx 1, parent 0)
    add_node(t0, 0);
    if (max_k < 3 || kv_len + 2 >= max_ctx) return;  // M = 2

    if (mode == 2 && p0 < 0.72f && p1 >= 0.15f) {
      // Ambiguous top-2 -> build a 4-node tree [root -> (t0 -> t0_next, t1)] (M = 4 EVEN i8mm!)
      // Only 1 extra EAGLE-3 midlayer step (1.9 ms!) to cover BOTH top-1+continuation AND top-2!
      std::vector<float> h0 = last_hidden;
      run_chunk(pool, tok_embd, &t0, nullptr, h0.data(), 1, kv_len, cos_tab, sin_tab);
      int32_t t0_a = 0, t0_b = 0;
      float p0_a = 0.0f, p0_b = 0.0f;
      predict_top2(pool, last_hidden.data(), t0_a, p0_a, t0_b, p0_b);
      add_node(t1, 0);   // idx 2 (sibling of idx 1!)
      add_node(t0_a, 1); // idx 3 (child of idx 1)
      tr.is_tree = true;
      return;
    }

    if (p0 < 0.62f) return;  // Moderate confidence -> stop at K=1 (M=2, 46 ms, 32+ tok/s!)

    // High confidence (p0 >= 0.62): extend chain to K=3 (M=4 EVEN i8mm!)
    std::vector<float> cur_h = last_hidden;
    run_chunk(pool, tok_embd, &t0, nullptr, cur_h.data(), 1, kv_len, cos_tab, sin_tab);
    int32_t d1 = 0, d1b = 0;
    float pd1 = 0.0f, pd1b = 0.0f;
    predict_top2(pool, last_hidden.data(), d1, pd1, d1b, pd1b);
    add_node(d1, 1);

    cur_h = last_hidden;
    run_chunk(pool, tok_embd, &d1, nullptr, cur_h.data(), 1, kv_len + 1, cos_tab, sin_tab);
    int32_t d2 = 0, d2b = 0;
    float pd2 = 0.0f, pd2b = 0.0f;
    predict_top2(pool, last_hidden.data(), d2, pd2, d2b, pd2b);
    add_node(d2, 2);

    // Very high confidence span -> extend to K=5 (M=6 EVEN i8mm!)
    if (max_k >= 5 && kv_len + 4 < max_ctx && pd1 >= 0.72f && pd2 >= 0.72f) {
      cur_h = last_hidden;
      run_chunk(pool, tok_embd, &d2, nullptr, cur_h.data(), 1, kv_len + 2, cos_tab, sin_tab);
      int32_t d3 = predict_next_token(pool, last_hidden.data());
      add_node(d3, 3);
      cur_h = last_hidden;
      run_chunk(pool, tok_embd, &d3, nullptr, cur_h.data(), 1, kv_len + 3, cos_tab, sin_tab);
      int32_t d4 = predict_next_token(pool, last_hidden.data());
      add_node(d4, 4);
    }
  }

  // Draft `K` speculative tokens starting from `last_hidden` (at `kv_len`).
  // Does NOT permanently mutate `kv_len` (draft positions `[kv_len .. kv_len+K-2]` are overwritten
  // on the next `advance_from_aux` once target verifies!).
  template <typename Pool>
  void draft_chain(Pool &pool, const rm10_q6p_4row_t *tok_embd,
                   int K, const float *cos_tab, const float *sin_tab,
                   int32_t *out_drafts) {
    std::vector<float> cur_h = last_hidden;
    for (int k = 0; k < K; k++) {
      int32_t tok = predict_next_token(pool, cur_h.data());
      out_drafts[k] = tok;
      if (k + 1 < K && kv_len + k < max_ctx) {
        run_chunk(pool, tok_embd, &tok, nullptr, cur_h.data(), 1, kv_len + k, cos_tab, sin_tab);
        cur_h = last_hidden;
      }
    }
  }
};

}  // namespace rm10_ours
