// Hexagon HTP v79 prefill accelerator + shared zero-copy rpcmem buffer manager.
// Uses libggml-hexagon.so (HMX W8A8 + FWHT + HVX FlashAttention + SET_ROWS Q8_0 KV)
// directly with pre-tiled RM10v003 weights (zero runtime repacking!) and zero-copy
// shared rpcmem buffers readable directly by our 6-perf-core Oryon v2 CPU decoder.
#include "rm10_htp.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" ggml_backend_reg_t ggml_backend_hexagon_reg(void);

namespace rm10_ours {

// Must match ggml-hexagon/htp/htp-ops.h enum htp_tensor_flags
static constexpr uintptr_t RM10_HTP_TENSOR_WEIGHT = (1U << 0);
static constexpr uintptr_t RM10_HTP_TENSOR_TILED  = (1U << 1);

struct HtpLayerTensors {
  ggml_tensor *attn_norm = nullptr;
  ggml_tensor *q_norm    = nullptr;
  ggml_tensor *k_norm    = nullptr;
  ggml_tensor *w_q       = nullptr;
  ggml_tensor *w_k       = nullptr;
  ggml_tensor *w_v       = nullptr;
  ggml_tensor *w_o       = nullptr;
  ggml_tensor *ffn_norm  = nullptr;
  ggml_tensor *w_gate    = nullptr;
  ggml_tensor *w_up      = nullptr;
  ggml_tensor *w_down    = nullptr;
  ggml_tensor *k_cache   = nullptr;
  ggml_tensor *v_cache   = nullptr;
};

struct HtpPrefillContext {
  rm10_header_t hdr{};
  int max_ctx = 4096;
  int split_layer = 18;

  ggml_backend_t             backend = nullptr;
  ggml_backend_buffer_type_t buft    = nullptr;
  ggml_backend_buffer_t      w_buf0  = nullptr;
  ggml_backend_buffer_t      w_buf1  = nullptr;
  ggml_backend_buffer_t      kv_buf  = nullptr;

  ggml_context *meta_ctx = nullptr;
  std::vector<HtpLayerTensors> layers;

  ggml_gallocr_t allocr = nullptr;
  bool           allocr_reserved = false;

  // Scratch host fp16 mask buffer
  std::vector<uint16_t> mask_f16;
  std::vector<int32_t>  pos_i32;
  std::vector<int64_t>  kv_idxs_i64;
};

static inline uint16_t f32_to_f16_bits(float v) {
  __fp16 h = (__fp16)v;
  uint16_t b;
  memcpy(&b, &h, 2);
  return b;
}

static ggml_tensor *make_ext_tensor_1d(ggml_context *ctx, ggml_type type, int64_t ne0,
                                       ggml_backend_buffer_t buf, const void *ptr, uintptr_t flags) {
  ggml_tensor *t = ggml_new_tensor_1d(ctx, type, ne0);
  t->buffer = buf;
  t->data   = const_cast<void *>(ptr);
  t->extra  = (void *)flags;
  return t;
}

static ggml_tensor *make_ext_tensor_2d(ggml_context *ctx, ggml_type type, int64_t ne0, int64_t ne1,
                                       ggml_backend_buffer_t buf, const void *ptr, uintptr_t flags) {
  ggml_tensor *t = ggml_new_tensor_2d(ctx, type, ne0, ne1);
  t->buffer = buf;
  t->data   = const_cast<void *>(ptr);
  t->extra  = (void *)flags;
  return t;
}

static ggml_tensor *make_ext_tensor_3d(ggml_context *ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2,
                                       ggml_backend_buffer_t buf, const void *ptr, uintptr_t flags) {
  ggml_tensor *t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
  t->buffer = buf;
  t->data   = const_cast<void *>(ptr);
  t->extra  = (void *)flags;
  return t;
}

HtpPrefillContext *htp_prefill_create(const rm10_header_t &hdr, int max_ctx) {
  const char *no_htp = getenv("RM10_NO_HTP");
  if (no_htp && no_htp[0] == '1') return nullptr;

  // Default to careful 8-bit HMX W8A8 + FWHT + FP16 HMX FlashAttn over Q8_0 KV
  // (~2700-3000 tok/s prefill, ~0.047 KLD matching pure CPU); overridable via env.
  setenv("GGML_HEXAGON_MM_SELECT", "3", 0);
  setenv("GGML_HEXAGON_MM_FWHT", "2", 0);
  setenv("GGML_HEXAGON_FA_SELECT", "2", 0);
  // Don't burn prime cores spinning between prefill calls
  setenv("GGML_HEXAGON_OPPOLL", "0", 0);

  ggml_backend_reg_t reg = ggml_backend_hexagon_reg();
  if (!reg) {
    fprintf(stderr, "rm10_htp: ggml_backend_hexagon_reg() returned null\n");
    return nullptr;
  }
  ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
  if (!dev) {
    fprintf(stderr, "rm10_htp: no HTP device found\n");
    return nullptr;
  }
  ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
  if (!backend) {
    fprintf(stderr, "rm10_htp: ggml_backend_dev_init failed\n");
    return nullptr;
  }

  auto *ctx = new HtpPrefillContext();
  ctx->hdr     = hdr;
  ctx->max_ctx = max_ctx;
  ctx->backend = backend;
  ctx->buft    = ggml_backend_dev_buffer_type(dev);
  ctx->allocr  = ggml_gallocr_new(ctx->buft);
  return ctx;
}

void htp_prefill_destroy(HtpPrefillContext *ctx) {
  if (!ctx) return;
  if (ctx->allocr)   ggml_gallocr_free(ctx->allocr);
  if (ctx->meta_ctx) ggml_free(ctx->meta_ctx);
  if (ctx->kv_buf)   ggml_backend_buffer_free(ctx->kv_buf);
  if (ctx->w_buf1)   ggml_backend_buffer_free(ctx->w_buf1);
  if (ctx->w_buf0)   ggml_backend_buffer_free(ctx->w_buf0);
  if (ctx->backend)  ggml_backend_free(ctx->backend);
  delete ctx;
}

int htp_prefill_alloc_buffers(HtpPrefillContext *ctx,
                              size_t w0_bytes, size_t w1_bytes, int split_layer,
                              uint8_t **out_w0_base, uint8_t **out_w1_base,
                              void **out_k_cache, void **out_v_cache) {
  ctx->split_layer = split_layer;

  ctx->w_buf0 = ggml_backend_buft_alloc_buffer(ctx->buft, w0_bytes);
  ctx->w_buf1 = ggml_backend_buft_alloc_buffer(ctx->buft, w1_bytes);
  if (!ctx->w_buf0 || !ctx->w_buf1) {
    fprintf(stderr, "rm10_htp: failed to alloc weight rpcmem (%.1f + %.1f MB)\n",
            w0_bytes / 1e6, w1_bytes / 1e6);
    return -1;
  }
  ggml_backend_buffer_set_usage(ctx->w_buf0, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  ggml_backend_buffer_set_usage(ctx->w_buf1, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

  const size_t kv_one_layer = (size_t)ctx->max_ctx * ctx->hdr.n_kv_heads * 136ULL;
  const size_t kv_half_bytes = (size_t)ctx->hdr.n_layers * kv_one_layer;
  ctx->kv_buf = ggml_backend_buft_alloc_buffer(ctx->buft, 2 * kv_half_bytes);
  if (!ctx->kv_buf) {
    fprintf(stderr, "rm10_htp: failed to alloc KV rpcmem (%.1f MB)\n", 2 * kv_half_bytes / 1e6);
    return -2;
  }
  uint8_t *kv_base = (uint8_t *)ggml_backend_buffer_get_base(ctx->kv_buf);
  memset(kv_base, 0, 2 * kv_half_bytes);

  *out_w0_base = (uint8_t *)ggml_backend_buffer_get_base(ctx->w_buf0);
  *out_w1_base = (uint8_t *)ggml_backend_buffer_get_base(ctx->w_buf1);
  *out_k_cache = kv_base;
  *out_v_cache = kv_base + kv_half_bytes;
  return 0;
}

int htp_prefill_bind_weights(HtpPrefillContext *ctx, const HtpLayerDescs *layers, int n_layers) {
  const int D = (int)ctx->hdr.dim;
  const int FF = (int)ctx->hdr.hidden_dim;
  const int NH = (int)ctx->hdr.n_heads;
  const int NKV = (int)ctx->hdr.n_kv_heads;
  const int HD = (int)ctx->hdr.head_dim;
  const int Q_DIM = NH * HD;
  const int KV_DIM = NKV * HD;

  // Metadata-only ggml context for static weight + KV tensor descriptors
  const size_t n_tensors = (size_t)n_layers * 14 + 16;
  ggml_init_params mp{ n_tensors * ggml_tensor_overhead() + 64 * 1024, nullptr, true };
  ctx->meta_ctx = ggml_init(mp);
  if (!ctx->meta_ctx) return -1;

  uint8_t *kv_base = (uint8_t *)ggml_backend_buffer_get_base(ctx->kv_buf);
  const size_t kv_layer_bytes = (size_t)ctx->max_ctx * NKV * 136ULL;
  uint8_t *v_base = kv_base + (size_t)n_layers * kv_layer_bytes;

  ctx->layers.resize(n_layers);
  for (int l = 0; l < n_layers; l++) {
    ggml_backend_buffer_t wb = (l < ctx->split_layer) ? ctx->w_buf0 : ctx->w_buf1;
    const HtpLayerDescs &d = layers[l];
    HtpLayerTensors &t = ctx->layers[l];

    const uintptr_t wf_norm  = RM10_HTP_TENSOR_WEIGHT;
    const uintptr_t wf_tiled = RM10_HTP_TENSOR_WEIGHT | RM10_HTP_TENSOR_TILED;

    t.attn_norm = make_ext_tensor_1d(ctx->meta_ctx, GGML_TYPE_F32, D, wb, d.attn_norm, wf_norm);
    t.q_norm    = make_ext_tensor_1d(ctx->meta_ctx, GGML_TYPE_F32, HD, wb, d.q_norm, wf_norm);
    t.k_norm    = make_ext_tensor_1d(ctx->meta_ctx, GGML_TYPE_F32, HD, wb, d.k_norm, wf_norm);
    t.w_q       = make_ext_tensor_2d(ctx->meta_ctx, GGML_TYPE_Q4_0, D, Q_DIM, wb, d.w_q, wf_tiled);
    t.w_k       = make_ext_tensor_2d(ctx->meta_ctx, GGML_TYPE_Q4_0, D, KV_DIM, wb, d.w_k, wf_tiled);
    t.w_v       = make_ext_tensor_2d(ctx->meta_ctx, GGML_TYPE_Q4_0, D, KV_DIM, wb, d.w_v, wf_tiled);
    t.w_o       = make_ext_tensor_2d(ctx->meta_ctx, GGML_TYPE_Q4_0, Q_DIM, D, wb, d.w_o, wf_tiled);
    t.ffn_norm  = make_ext_tensor_1d(ctx->meta_ctx, GGML_TYPE_F32, D, wb, d.ffn_norm, wf_norm);
    t.w_gate    = make_ext_tensor_2d(ctx->meta_ctx, GGML_TYPE_Q4_0, D, FF, wb, d.w_gate, wf_tiled);
    t.w_up      = make_ext_tensor_2d(ctx->meta_ctx, GGML_TYPE_Q4_0, D, FF, wb, d.w_up, wf_tiled);
    ggml_type dt = (d.down_type == RM10_TYPE_Q4_1_HTP) ? GGML_TYPE_Q4_1 : GGML_TYPE_Q4_0;
    t.w_down    = make_ext_tensor_2d(ctx->meta_ctx, dt, FF, D, wb, d.w_down, wf_tiled);

    // Head-major Q8_0 KV cache: [HD=128, max_ctx, NKV=8] — contiguous 136B/token per head
    // for BOTH HTP FlashAttention DMA and CPU Split-K FlashDecoding!
    t.k_cache   = make_ext_tensor_3d(ctx->meta_ctx, GGML_TYPE_Q8_0, HD, ctx->max_ctx, NKV,
                                     ctx->kv_buf, kv_base + (size_t)l * kv_layer_bytes, 0);
    t.v_cache   = make_ext_tensor_3d(ctx->meta_ctx, GGML_TYPE_Q8_0, HD, ctx->max_ctx, NKV,
                                     ctx->kv_buf, v_base + (size_t)l * kv_layer_bytes, 0);
  }
  return 0;
}

int htp_prefill_run(HtpPrefillContext *ctx,
                    const float *x_in_f32, int n_tok, int start_pos,
                    int out_from, float *x_out_f32,
                    const int tap_layers[3], float *aux_out_f32) {
  const int L = (int)ctx->hdr.n_layers;
  const int D = (int)ctx->hdr.dim;
  const int NH = (int)ctx->hdr.n_heads;
  const int NKV = (int)ctx->hdr.n_kv_heads;
  const int HD = (int)ctx->hdr.head_dim;
  const int Q_DIM = NH * HD;
  const int KV_DIM = NKV * HD;
  const float eps = ctx->hdr.rms_eps;
  const float rope_theta = ctx->hdr.rope_theta;
  const float kq_scale = 1.0f / sqrtf((float)HD);

  // Pad n_kv up to multiple of 64 (bounded by max_ctx) for optimal HTP FlashAttention tiling
  const int n_kv_used = start_pos + n_tok;
  const int n_kv = std::min(ctx->max_ctx, (n_kv_used + 63) & ~63);

  // Temporary metadata-only context for this graph (~30 nodes/layer * 36 layers = ~1200 nodes)
  const size_t gbuf_sz = 2048 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false) + 256 * 1024;
  std::vector<uint8_t> gmem(gbuf_sz);
  ggml_init_params gp{ gmem.size(), gmem.data(), true };
  ggml_context *gctx = ggml_init(gp);
  if (!gctx) return -1;

  ggml_cgraph *gf = ggml_new_graph_custom(gctx, 4096, false);

  ggml_tensor *inp_embd    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, n_tok);
  ggml_tensor *inp_pos     = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tok);
  ggml_tensor *inp_kv_idxs = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, n_tok);
  ggml_tensor *inp_mask    = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_kv, n_tok);
  ggml_set_input(inp_embd);
  ggml_set_input(inp_pos);
  ggml_set_input(inp_kv_idxs);
  ggml_set_input(inp_mask);

  ggml_tensor *inpL = inp_embd;
  ggml_tensor *tap_tensors[3] = {nullptr, nullptr, nullptr};
  const size_t head_q8_bytes = 136; // 4 * block_q8_0 (34B)
  const size_t kv_head_bytes = head_q8_bytes * (size_t)ctx->max_ctx;

  for (int l = 0; l < L; l++) {
    const HtpLayerTensors &lt = ctx->layers[l];
    ggml_tensor *inpSA = inpL;

    // 1. Attention RMSNorm
    ggml_tensor *cur = ggml_rms_norm(gctx, inpL, eps);
    cur = ggml_mul(gctx, cur, lt.attn_norm);

    // 2. Q, K, V projections — expand consecutively right after RMSNorm so
    // ggml-hexagon fuses RMS_NORM + MUL + Q + K + V into ONE MUL_MAT_NX+norm op!
    ggml_tensor *Qcur = ggml_mul_mat(gctx, lt.w_q, cur);
    ggml_tensor *Kcur = ggml_mul_mat(gctx, lt.w_k, cur);
    ggml_tensor *Vcur = ggml_mul_mat(gctx, lt.w_v, cur);
    ggml_build_forward_expand(gf, Qcur);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);

    Qcur = ggml_reshape_3d(gctx, Qcur, HD, NH, n_tok);
    Kcur = ggml_reshape_3d(gctx, Kcur, HD, NKV, n_tok);

    // 3. Per-head QK-RMSNorm + NeoX RoPE
    Qcur = ggml_rms_norm(gctx, Qcur, eps);
    Qcur = ggml_mul(gctx, Qcur, lt.q_norm);
    Qcur = ggml_rope_ext(gctx, Qcur, inp_pos, nullptr, HD, GGML_ROPE_TYPE_NEOX, 0,
                         rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    Kcur = ggml_rms_norm(gctx, Kcur, eps);
    Kcur = ggml_mul(gctx, Kcur, lt.k_norm);
    Kcur = ggml_rope_ext(gctx, Kcur, inp_pos, nullptr, HD, GGML_ROPE_TYPE_NEOX, 0,
                         rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // 4. Write K, V directly into shared Q8_0 head-major [HD=128, max_ctx, NKV=8] rpcmem KV cache
    ggml_tensor *V3d   = ggml_reshape_3d(gctx, Vcur, HD, NKV, n_tok);
    ggml_tensor *k_set = ggml_set_rows(gctx, lt.k_cache, ggml_permute(gctx, Kcur, 0, 2, 1, 3), inp_kv_idxs);
    ggml_tensor *v_set = ggml_set_rows(gctx, lt.v_cache, ggml_permute(gctx, V3d,  0, 2, 1, 3), inp_kv_idxs);
    ggml_build_forward_expand(gf, k_set);
    ggml_build_forward_expand(gf, v_set);

    // 5. Causal FlashAttention on contiguous head-major [HD, n_kv, NKV] Q8_0 KV cache (zero permute!)
    ggml_tensor *q_fa = ggml_permute(gctx, Qcur, 0, 2, 1, 3); // [HD, n_tok, NH, 1]
    ggml_tensor *k_fa = ggml_view_3d(gctx, k_set, HD, n_kv, NKV, head_q8_bytes, kv_head_bytes, 0);
    ggml_tensor *v_fa = ggml_view_3d(gctx, v_set, HD, n_kv, NKV, head_q8_bytes, kv_head_bytes, 0);

    cur = ggml_flash_attn_ext(gctx, q_fa, k_fa, v_fa, inp_mask, kq_scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(cur, n_kv_used);
    ggml_prec_set_acc(cur, GGML_PREC_F32);

    // Output of flash_attn_ext is [HD, NH, n_tok, 1] -> reshape to [Q_DIM, n_tok]
    cur = ggml_reshape_2d(gctx, cur, Q_DIM, n_tok);

    // 6. O projection + residual add (fuses into MUL_MAT_ADD!)
    cur = ggml_mul_mat(gctx, lt.w_o, cur);
    ggml_tensor *ffn_inp = ggml_add(gctx, cur, inpSA);

    // 7. FFN RMSNorm + Gate + Up + SwiGLU (fuses into MUL_MAT_NX_GLU!) + Down + residual add
    cur = ggml_rms_norm(gctx, ffn_inp, eps);
    cur = ggml_mul(gctx, cur, lt.ffn_norm);
    ggml_tensor *gate = ggml_mul_mat(gctx, lt.w_gate, cur);
    ggml_tensor *up   = ggml_mul_mat(gctx, lt.w_up,   cur);
    cur = ggml_swiglu_split(gctx, gate, up);
    cur = ggml_mul_mat(gctx, lt.w_down, cur);
    inpL = ggml_add(gctx, cur, ffn_inp);
    if (tap_layers && aux_out_f32) {
      for (int k = 0; k < 3; k++) {
        if (l == tap_layers[k]) {
          ggml_set_output(inpL);
          tap_tensors[k] = inpL;
        }
      }
    }
  }

  ggml_set_output(inpL);
  ggml_build_forward_expand(gf, inpL);

  if (!ggml_gallocr_alloc_graph(ctx->allocr, gf)) {
    fprintf(stderr, "rm10_htp: ggml_gallocr_alloc_graph failed (n_tok=%d n_kv=%d)\n", n_tok, n_kv);
    ggml_free(gctx);
    return -2;
  }

  // Fill input tensors directly in CPU-coherent rpcmem
  memcpy(inp_embd->data, x_in_f32, (size_t)n_tok * D * sizeof(float));

  int32_t *pos_dst = (int32_t *)inp_pos->data;
  int64_t *idx_dst = (int64_t *)inp_kv_idxs->data;
  for (int i = 0; i < n_tok; i++) {
    pos_dst[i] = start_pos + i;
    idx_dst[i] = (int64_t)(start_pos + i);
  }

  const uint16_t zero_f16 = f32_to_f16_bits(0.0f);
  const uint16_t ninf_f16 = f32_to_f16_bits(-INFINITY);
  uint16_t *mask_dst = (uint16_t *)inp_mask->data;
  for (int i = 0; i < n_tok; i++) {
    const int limit = start_pos + i;
    uint16_t *row = mask_dst + (size_t)i * n_kv;
    for (int j = 0; j < n_kv; j++) {
      row[j] = (j <= limit) ? zero_f16 : ninf_f16;
    }
  }

  ggml_status st = ggml_backend_graph_compute(ctx->backend, gf);
  if (st != GGML_STATUS_SUCCESS) {
    fprintf(stderr, "rm10_htp: ggml_backend_graph_compute failed (%d)\n", (int)st);
    ggml_free(gctx);
    return -3;
  }

  // Copy requested output hidden states [out_from..n_tok-1] to caller
  if (x_out_f32 && out_from >= 0 && out_from < n_tok) {
    if (inpL->type == GGML_TYPE_F32) {
      const float *src = (const float *)inpL->data + (size_t)out_from * D;
      memcpy(x_out_f32, src, (size_t)(n_tok - out_from) * D * sizeof(float));
    } else {
      const __fp16 *src = (const __fp16 *)inpL->data + (size_t)out_from * D;
      size_t cnt = (size_t)(n_tok - out_from) * D;
      for (size_t i = 0; i < cnt; i++) x_out_f32[i] = (float)src[i];
    }
  }

  // Copy 3-layer EAGLE-3 auxiliary hidden states into interleaved [n_tok][3][D] F32
  if (tap_layers && aux_out_f32) {
    for (int k = 0; k < 3; k++) {
      ggml_tensor *tt = tap_tensors[k];
      if (!tt || !tt->data) continue;
      if (tt->type == GGML_TYPE_F32) {
        const float *src = (const float *)tt->data;
        for (int t = 0; t < n_tok; t++) {
          memcpy(aux_out_f32 + ((size_t)t * 3 + k) * D, src + (size_t)t * D, (size_t)D * sizeof(float));
        }
      } else {
        const __fp16 *src = (const __fp16 *)tt->data;
        for (int t = 0; t < n_tok; t++) {
          float *dst = aux_out_f32 + ((size_t)t * 3 + k) * D;
          const __fp16 *sp = src + (size_t)t * D;
          for (int i = 0; i < D; i++) dst[i] = (float)sp[i];
        }
      }
    }
  }

  ggml_free(gctx);
  return 0;
}

}  // namespace rm10_ours
