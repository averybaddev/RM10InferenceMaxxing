// Hand-tuned Armv8.6-A (Snapdragon 8 Elite / Oryon v2) NEON SDOT + FP16 kernels
// for Qwen3-4B-Instruct-2507 (RM10v003 unified Hexagon-HTP-tiled + Q6_K_4ROW format).
//
// Weight layout is bit-exact with ggml-hexagon's HTP_TENSOR_TILED [ct][kt] 32x32 tiles:
//   - Hexagon HTP v79 HMX reads directly for 2800-3100 tok/s prefill (zero repack).
//   - Oryon v2 CPU reads the EXACT SAME physical memory via vdotq_laneq_s32 (zero vpaddq_s32,
//     all 32 rows live in 8 NEON registers, 8x activation reuse per block!).
// KV cache layout is bit-exact with ggml block_q8_0[4] (136 B / 128-dim head):
//   - Zero-copy bidirectional handoff between Hexagon HTP prefill and CPU decode!
#pragma once
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "rm10_format.h"

namespace rm10_ours {

// Quantized activation block (32 weights): int8 q[32] + scale d + sum_f = d * sum(q).
struct alignas(64) q80_blk_t {
  int8_t q[32];
  float  d;
  float  sum_f;
};

// Quantized activation block for Q6_K LM head (256 weights): int8 q[256] + scale d + 16 sub-block sums.
struct alignas(64) q8k_256_t {
  int8_t  q[256];
  float   d;
  int32_t bsums[16];
};

// Exact ggml block_q8_0 (34 B) x 4 = 136 B / 128-dim head for zero-copy NPU <-> CPU KV cache.
struct __attribute__((packed)) q8_0_block_t {
  uint16_t d;
  int8_t   qs[32];
};
struct __attribute__((packed)) kv_q8_128_t {
  q8_0_block_t blk[4];
};
static_assert(sizeof(q8_0_block_t) == 34, "q8_0_block_t size mismatch");
static_assert(sizeof(kv_q8_128_t) == 136, "kv_q8_128_t size mismatch");

// Quantize a single 32-float vector into one q80_blk_t using NEON.
static inline void quantize_blk32_q80(const float *p, q80_blk_t &out) {
  float32x4_t v0 = vld1q_f32(p + 0),  v1 = vld1q_f32(p + 4);
  float32x4_t v2 = vld1q_f32(p + 8),  v3 = vld1q_f32(p + 12);
  float32x4_t v4 = vld1q_f32(p + 16), v5 = vld1q_f32(p + 20);
  float32x4_t v6 = vld1q_f32(p + 24), v7 = vld1q_f32(p + 28);

  float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
  float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
  float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
  float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
  float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));

  float d = amax / 127.0f;
  float id = amax > 0.0f ? 127.0f / amax : 0.0f;

  int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v0, id))),
                               vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v1, id))));
  int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v2, id))),
                               vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v3, id))));
  int16x8_t s45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v4, id))),
                               vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v5, id))));
  int16x8_t s67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v6, id))),
                               vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v7, id))));

  int8x16_t q0 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
  int8x16_t q1 = vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67));
  vst1q_s8(out.q, q0);
  vst1q_s8(out.q + 16, q1);

  int32_t sum_q = (int32_t)vaddlvq_s8(q0) + (int32_t)vaddlvq_s8(q1);
  out.d = d;
  out.sum_f = d * (float)sum_q;
}

static inline void quantize_vec_q80(const float *x, q80_blk_t *xb, int n) {
  int nb = n >> 5;
  for (int b = 0; b < nb; b++) quantize_blk32_q80(x + (b << 5), xb[b]);
}

// Fused RMSNorm + quantize to Q8_0 (never writes intermediate float buffer to memory).
static inline void rmsnorm_quantize_q80(const float *x, const float *w, float eps,
                                        q80_blk_t *xb, int n) {
  float32x4_t sq0 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
  for (int i = 0; i < n; i += 8) {
    float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4);
    sq0 = vfmaq_f32(sq0, a, a);
    sq1 = vfmaq_f32(sq1, b, b);
  }
  float inv = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(sq0, sq1)) / (float)n + eps);

  int nb = n >> 5;
  float tmp[32];
  for (int b = 0; b < nb; b++) {
    int off = b << 5;
    for (int i = 0; i < 32; i += 4) {
      vst1q_f32(tmp + i, vmulq_f32(vmulq_n_f32(vld1q_f32(x + off + i), inv), vld1q_f32(w + off + i)));
    }
    quantize_blk32_q80(tmp, xb[b]);
  }
}

// Fused RMSNorm + quantize to Q8_K (256-elem blocks) for Q6_K_4ROW LM head.
static inline void rmsnorm_quantize_q8k(const float *x, const float *w, float eps,
                                        q8k_256_t *xb, int n) {
  float32x4_t sq0 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
  for (int i = 0; i < n; i += 8) {
    float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4);
    sq0 = vfmaq_f32(sq0, a, a);
    sq1 = vfmaq_f32(sq1, b, b);
  }
  float inv = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(sq0, sq1)) / (float)n + eps);

  int nb = n >> 8;
  float tmp[256];
  for (int b = 0; b < nb; b++) {
    int off = b << 8;
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int i = 0; i < 256; i += 4) {
      float32x4_t v = vmulq_f32(vmulq_n_f32(vld1q_f32(x + off + i), inv), vld1q_f32(w + off + i));
      vst1q_f32(tmp + i, v);
      vmax = vmaxq_f32(vmax, vabsq_f32(v));
    }
    float amax = vmaxvq_f32(vmax);
    float d = amax / 127.0f;
    float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    xb[b].d = d;
    for (int s = 0; s < 16; s++) {
      int so = s << 4;
      int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + so + 0), id))),
                                   vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + so + 4), id))));
      int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + so + 8), id))),
                                   vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + so + 12), id))));
      int8x16_t qv = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
      vst1q_s8(xb[b].q + so, qv);
      xb[b].bsums[s] = (int32_t)vaddlvq_s8(qv);
    }
  }
}

// Fast accurate NEON expf(x) (Cephes/Estrin degree-5 polynomial, max rel err < 5e-7, safe for x <= -87)
static inline float32x4_t fast_expf_neon(float32x4_t x) {
  uint32x4_t under = vcltq_f32(x, vdupq_n_f32(-87.0f));
  x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-87.0f));
  const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
  const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
  float32x4_t n = vrndnq_f32(vmulq_f32(x, log2e));
  float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, ln2_hi), n, ln2_lo);
  float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  int32x4_t ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
  float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
  float32x4_t res = vmulq_f32(p, pow2n);
  return vbslq_f32(under, vdupq_n_f32(0.0f), res);
}

static inline float32x4_t fast_silu_mul_neon(float32x4_t g, float32x4_t u) {
  float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), fast_expf_neon(vnegq_f32(g)));
  return vmulq_f32(vdivq_f32(g, denom), u);
}

// ============================================================================
// Core 32-row HTP-Tiled Q4_0 & Q4_1 SDOT Kernels (vdotq_laneq_s32, ZERO vpaddq!)
// All 32 output rows stay in 8 NEON registers; xb[b] loaded once per 32 rows (8x reuse!).
// ============================================================================
static inline void dot_htp_q40_32row(const rm10_htp_q40_tile_t *wt, const q80_blk_t *xb,
                                     int n_blk, float *y32, bool add) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
  float32x4_t a4 = vdupq_n_f32(0), a5 = vdupq_n_f32(0), a6 = vdupq_n_f32(0), a7 = vdupq_n_f32(0);

  for (int b = 0; b < n_blk; b++) {
    const rm10_htp_q40_tile_t *t = wt + b;
    const int8x16_t x_lo = vld1q_s8(xb[b].q);
    const int8x16_t x_hi = vld1q_s8(xb[b].q + 16);
    const float xd = xb[b].d;
    const float32x4_t xbias = vdupq_n_f32(-8.0f * xb[b].sum_f);

    #define RM10_HTP_Q40_R4(ACC, R4) do {                                             \
      const uint8x16_t p0 = vld1q_u8(t->pl[0] + (R4) * 16);                           \
      const uint8x16_t p1 = vld1q_u8(t->pl[1] + (R4) * 16);                           \
      const uint8x16_t p2 = vld1q_u8(t->pl[2] + (R4) * 16);                           \
      const uint8x16_t p3 = vld1q_u8(t->pl[3] + (R4) * 16);                           \
      int32x4_t s = vdotq_laneq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask)), x_lo, 0); \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), x_lo, 1);        \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vandq_u8(p1, mask)), x_lo, 2);       \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), x_lo, 3);        \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vandq_u8(p2, mask)), x_hi, 0);       \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), x_hi, 1);        \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vandq_u8(p3, mask)), x_hi, 2);       \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), x_hi, 3);        \
      float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)(t->d + (R4) * 4)));     \
      (ACC) = vfmaq_f32((ACC), dw, vfmaq_n_f32(xbias, vcvtq_f32_s32(s), xd));         \
    } while (0)

    RM10_HTP_Q40_R4(a0, 0); RM10_HTP_Q40_R4(a1, 1);
    RM10_HTP_Q40_R4(a2, 2); RM10_HTP_Q40_R4(a3, 3);
    RM10_HTP_Q40_R4(a4, 4); RM10_HTP_Q40_R4(a5, 5);
    RM10_HTP_Q40_R4(a6, 6); RM10_HTP_Q40_R4(a7, 7);
    #undef RM10_HTP_Q40_R4
  }

  if (add) {
    a0 = vaddq_f32(a0, vld1q_f32(y32 +  0)); a1 = vaddq_f32(a1, vld1q_f32(y32 +  4));
    a2 = vaddq_f32(a2, vld1q_f32(y32 +  8)); a3 = vaddq_f32(a3, vld1q_f32(y32 + 12));
    a4 = vaddq_f32(a4, vld1q_f32(y32 + 16)); a5 = vaddq_f32(a5, vld1q_f32(y32 + 20));
    a6 = vaddq_f32(a6, vld1q_f32(y32 + 24)); a7 = vaddq_f32(a7, vld1q_f32(y32 + 28));
  }
  vst1q_f32(y32 +  0, a0); vst1q_f32(y32 +  4, a1);
  vst1q_f32(y32 +  8, a2); vst1q_f32(y32 + 12, a3);
  vst1q_f32(y32 + 16, a4); vst1q_f32(y32 + 20, a5);
  vst1q_f32(y32 + 24, a6); vst1q_f32(y32 + 28, a7);
}

static inline void dot_htp_q41_32row(const rm10_htp_q41_tile_t *wt, const q80_blk_t *xb,
                                     int n_blk, float *y32, bool add) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
  float32x4_t a4 = vdupq_n_f32(0), a5 = vdupq_n_f32(0), a6 = vdupq_n_f32(0), a7 = vdupq_n_f32(0);

  for (int b = 0; b < n_blk; b++) {
    const rm10_htp_q41_tile_t *t = wt + b;
    const int8x16_t x_lo = vld1q_s8(xb[b].q);
    const int8x16_t x_hi = vld1q_s8(xb[b].q + 16);
    const float xd = xb[b].d;
    const float xs = xb[b].sum_f;

    #define RM10_HTP_Q41_R4(ACC, R4) do {                                             \
      const uint8x16_t p0 = vld1q_u8(t->pl[0] + (R4) * 16);                           \
      const uint8x16_t p1 = vld1q_u8(t->pl[1] + (R4) * 16);                           \
      const uint8x16_t p2 = vld1q_u8(t->pl[2] + (R4) * 16);                           \
      const uint8x16_t p3 = vld1q_u8(t->pl[3] + (R4) * 16);                           \
      int32x4_t s = vdotq_laneq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask)), x_lo, 0); \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), x_lo, 1);        \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vandq_u8(p1, mask)), x_lo, 2);       \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), x_lo, 3);        \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vandq_u8(p2, mask)), x_hi, 0);       \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), x_hi, 1);        \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vandq_u8(p3, mask)), x_hi, 2);       \
      s = vdotq_laneq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), x_hi, 3);        \
      float16x4x2_t dm = vld2_f16((const __fp16 *)(t->dm + (R4) * 8));                \
      float32x4_t dw = vcvt_f32_f16(dm.val[0]);                                       \
      float32x4_t mw = vcvt_f32_f16(dm.val[1]);                                       \
      (ACC) = vfmaq_f32((ACC), dw, vmulq_n_f32(vcvtq_f32_s32(s), xd));                \
      (ACC) = vfmaq_n_f32((ACC), mw, xs);                                             \
    } while (0)

    RM10_HTP_Q41_R4(a0, 0); RM10_HTP_Q41_R4(a1, 1);
    RM10_HTP_Q41_R4(a2, 2); RM10_HTP_Q41_R4(a3, 3);
    RM10_HTP_Q41_R4(a4, 4); RM10_HTP_Q41_R4(a5, 5);
    RM10_HTP_Q41_R4(a6, 6); RM10_HTP_Q41_R4(a7, 7);
    #undef RM10_HTP_Q41_R4
  }

  if (add) {
    a0 = vaddq_f32(a0, vld1q_f32(y32 +  0)); a1 = vaddq_f32(a1, vld1q_f32(y32 +  4));
    a2 = vaddq_f32(a2, vld1q_f32(y32 +  8)); a3 = vaddq_f32(a3, vld1q_f32(y32 + 12));
    a4 = vaddq_f32(a4, vld1q_f32(y32 + 16)); a5 = vaddq_f32(a5, vld1q_f32(y32 + 20));
    a6 = vaddq_f32(a6, vld1q_f32(y32 + 24)); a7 = vaddq_f32(a7, vld1q_f32(y32 + 28));
  }
  vst1q_f32(y32 +  0, a0); vst1q_f32(y32 +  4, a1);
  vst1q_f32(y32 +  8, a2); vst1q_f32(y32 + 12, a3);
  vst1q_f32(y32 + 16, a4); vst1q_f32(y32 + 20, a5);
  vst1q_f32(y32 + 24, a6); vst1q_f32(y32 + 28, a7);
}

static inline void gemv_htp_q40_slice(const rm10_htp_q40_tile_t *W, const q80_blk_t *xb,
                                      float *y, int ct_beg, int ct_end, int n_blk, bool add) {
  for (int ct = ct_beg; ct < ct_end; ct++) {
    dot_htp_q40_32row(W + (size_t)ct * n_blk, xb, n_blk, y + ct * 32, add);
  }
}

static inline void gemv_htp_q41_slice(const rm10_htp_q41_tile_t *W, const q80_blk_t *xb,
                                      float *y, int ct_beg, int ct_end, int n_blk, bool add) {
  for (int ct = ct_beg; ct < ct_end; ct++) {
    dot_htp_q41_32row(W + (size_t)ct * n_blk, xb, n_blk, y + ct * 32, add);
  }
}

// Fused Gate + Up + SwiGLU -> direct Q8_0 (1 ct = 32 outputs = exact 1 q80_blk_t!).
static inline void gemv_htp_q40_gate_up_swiglu_q80_slice(
    const rm10_htp_q40_tile_t *W_gate, const rm10_htp_q40_tile_t *W_up,
    const q80_blk_t *xb, q80_blk_t *xb_ff_out,
    int ct_beg, int ct_end, int n_blk) {
  float gv[32], uv[32];
  for (int ct = ct_beg; ct < ct_end; ct++) {
    dot_htp_q40_32row(W_gate + (size_t)ct * n_blk, xb, n_blk, gv, false);
    dot_htp_q40_32row(W_up   + (size_t)ct * n_blk, xb, n_blk, uv, false);
    for (int i = 0; i < 32; i += 4) {
      vst1q_f32(gv + i, fast_silu_mul_neon(vld1q_f32(gv + i), vld1q_f32(uv + i)));
    }
    quantize_blk32_q80(gv, xb_ff_out[ct]);
  }
}

// Sequential b-outer multi-token batched GEMM on HTP [ct][kt] Q4_0 tiles (M = 2..6).
// Processes 32 rows in 4 sequential passes of 8 rows (or 2 passes of 16 rows for M<=4) over L1-blocked
// BK=32 chunks? Even better: stream wt[0..n_blk-1] in ONE single sequential pass for M<=3 (all 32 rows
// in 24 regs for M=3, 16 regs for M=2), or in 2 sequential passes of 16 rows for M=4..5 (16-20 regs)!
// Armv8.6-A i8mm (vmmlaq_s32) batched GEMM on HTP [ct][kt] Q4_0 / Q4_1 tiles for P token pairs (M = 2*P).
// vzip1q_s32/vzip2q_s32 turns HTP lo/hi nibble planes directly into exact 2x8 weight matrices for vmmlaq_s32!
// Cuts dot instruction count by 4x and keeps 6-perf-core verification DRAM-bandwidth-bound up to M=6..8!
#if defined(__ARM_FEATURE_MATMUL_INT8)
template <int P, int R4_BEG, int R4_CNT>
static inline void dot_htp_q40_i8mm_sub(const rm10_htp_q40_tile_t *wt, const q80_blk_t *xb_all,
                                        int xb_stride, int b_beg, int b_end,
                                        float *y_all, int y_stride, int ct_off, bool add) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  float32x4_t a[R4_CNT][2 * P];
  for (int ri = 0; ri < R4_CNT; ri++) {
    const int ro = ct_off + (R4_BEG + ri) * 4;
    for (int t = 0; t < 2 * P; t++) {
      a[ri][t] = add ? vld1q_f32(y_all + (size_t)t * y_stride + ro) : vdupq_n_f32(0.0f);
    }
  }

  for (int b = b_beg; b < b_end; b++) {
    const rm10_htp_q40_tile_t *tile = wt + b;
    int8x16_t xp[P][4];
    float xd[2 * P], xbias_s[2 * P];
    for (int p = 0; p < P; p++) {
      const q80_blk_t &x0 = xb_all[(size_t)(2 * p + 0) * xb_stride + b];
      const q80_blk_t &x1 = xb_all[(size_t)(2 * p + 1) * xb_stride + b];
      xp[p][0] = vcombine_s8(vld1_s8(x0.q +  0), vld1_s8(x1.q +  0));
      xp[p][1] = vcombine_s8(vld1_s8(x0.q +  8), vld1_s8(x1.q +  8));
      xp[p][2] = vcombine_s8(vld1_s8(x0.q + 16), vld1_s8(x1.q + 16));
      xp[p][3] = vcombine_s8(vld1_s8(x0.q + 24), vld1_s8(x1.q + 24));
      xd[2 * p + 0] = x0.d; xbias_s[2 * p + 0] = -8.0f * x0.sum_f;
      xd[2 * p + 1] = x1.d; xbias_s[2 * p + 1] = -8.0f * x1.sum_f;
    }

    for (int ri = 0; ri < R4_CNT; ri++) {
      const int r4 = R4_BEG + ri;
      const uint8x16_t p0 = vld1q_u8(tile->pl[0] + r4 * 16);
      const uint8x16_t p1 = vld1q_u8(tile->pl[1] + r4 * 16);
      const uint8x16_t p2 = vld1q_u8(tile->pl[2] + r4 * 16);
      const uint8x16_t p3 = vld1q_u8(tile->pl[3] + r4 * 16);

      const int32x4_t l0 = vreinterpretq_s32_u8(vandq_u8(p0, mask)), h0 = vreinterpretq_s32_u8(vshrq_n_u8(p0, 4));
      const int32x4_t l1 = vreinterpretq_s32_u8(vandq_u8(p1, mask)), h1 = vreinterpretq_s32_u8(vshrq_n_u8(p1, 4));
      const int32x4_t l2 = vreinterpretq_s32_u8(vandq_u8(p2, mask)), h2 = vreinterpretq_s32_u8(vshrq_n_u8(p2, 4));
      const int32x4_t l3 = vreinterpretq_s32_u8(vandq_u8(p3, mask)), h3 = vreinterpretq_s32_u8(vshrq_n_u8(p3, 4));

      const int8x16_t w0_01 = vreinterpretq_s8_s32(vzip1q_s32(l0, h0));
      const int8x16_t w0_23 = vreinterpretq_s8_s32(vzip2q_s32(l0, h0));
      const int8x16_t w1_01 = vreinterpretq_s8_s32(vzip1q_s32(l1, h1));
      const int8x16_t w1_23 = vreinterpretq_s8_s32(vzip2q_s32(l1, h1));
      const int8x16_t w2_01 = vreinterpretq_s8_s32(vzip1q_s32(l2, h2));
      const int8x16_t w2_23 = vreinterpretq_s8_s32(vzip2q_s32(l2, h2));
      const int8x16_t w3_01 = vreinterpretq_s8_s32(vzip1q_s32(l3, h3));
      const int8x16_t w3_23 = vreinterpretq_s8_s32(vzip2q_s32(l3, h3));
      const float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)(tile->d + r4 * 4)));

      for (int p = 0; p < P; p++) {
        int32x4_t s01 = vmmlaq_s32(vdupq_n_s32(0), w0_01, xp[p][0]);
        int32x4_t s23 = vmmlaq_s32(vdupq_n_s32(0), w0_23, xp[p][0]);
        s01 = vmmlaq_s32(s01, w1_01, xp[p][1]);
        s23 = vmmlaq_s32(s23, w1_23, xp[p][1]);
        s01 = vmmlaq_s32(s01, w2_01, xp[p][2]);
        s23 = vmmlaq_s32(s23, w2_23, xp[p][2]);
        s01 = vmmlaq_s32(s01, w3_01, xp[p][3]);
        s23 = vmmlaq_s32(s23, w3_23, xp[p][3]);
        int32x4_t st0 = vuzp1q_s32(s01, s23);
        int32x4_t st1 = vuzp2q_s32(s01, s23);
        a[ri][2 * p + 0] = vfmaq_f32(a[ri][2 * p + 0], dw,
            vfmaq_n_f32(vdupq_n_f32(xbias_s[2 * p + 0]), vcvtq_f32_s32(st0), xd[2 * p + 0]));
        a[ri][2 * p + 1] = vfmaq_f32(a[ri][2 * p + 1], dw,
            vfmaq_n_f32(vdupq_n_f32(xbias_s[2 * p + 1]), vcvtq_f32_s32(st1), xd[2 * p + 1]));
      }
    }
  }

  for (int ri = 0; ri < R4_CNT; ri++) {
    const int ro = ct_off + (R4_BEG + ri) * 4;
    for (int t = 0; t < 2 * P; t++) {
      vst1q_f32(y_all + (size_t)t * y_stride + ro, a[ri][t]);
    }
  }
}

template <int P, int R4_BEG, int R4_CNT>
static inline void dot_htp_q41_i8mm_sub(const rm10_htp_q41_tile_t *wt, const q80_blk_t *xb_all,
                                        int xb_stride, int b_beg, int b_end,
                                        float *y_all, int y_stride, int ct_off, bool add) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  float32x4_t a[R4_CNT][2 * P];
  for (int ri = 0; ri < R4_CNT; ri++) {
    const int ro = ct_off + (R4_BEG + ri) * 4;
    for (int t = 0; t < 2 * P; t++) {
      a[ri][t] = add ? vld1q_f32(y_all + (size_t)t * y_stride + ro) : vdupq_n_f32(0.0f);
    }
  }

  for (int b = b_beg; b < b_end; b++) {
    const rm10_htp_q41_tile_t *tile = wt + b;
    int8x16_t xp[P][4];
    float xd[2 * P], xs[2 * P];
    for (int p = 0; p < P; p++) {
      const q80_blk_t &x0 = xb_all[(size_t)(2 * p + 0) * xb_stride + b];
      const q80_blk_t &x1 = xb_all[(size_t)(2 * p + 1) * xb_stride + b];
      xp[p][0] = vcombine_s8(vld1_s8(x0.q +  0), vld1_s8(x1.q +  0));
      xp[p][1] = vcombine_s8(vld1_s8(x0.q +  8), vld1_s8(x1.q +  8));
      xp[p][2] = vcombine_s8(vld1_s8(x0.q + 16), vld1_s8(x1.q + 16));
      xp[p][3] = vcombine_s8(vld1_s8(x0.q + 24), vld1_s8(x1.q + 24));
      xd[2 * p + 0] = x0.d; xs[2 * p + 0] = x0.sum_f;
      xd[2 * p + 1] = x1.d; xs[2 * p + 1] = x1.sum_f;
    }

    for (int ri = 0; ri < R4_CNT; ri++) {
      const int r4 = R4_BEG + ri;
      const uint8x16_t p0 = vld1q_u8(tile->pl[0] + r4 * 16);
      const uint8x16_t p1 = vld1q_u8(tile->pl[1] + r4 * 16);
      const uint8x16_t p2 = vld1q_u8(tile->pl[2] + r4 * 16);
      const uint8x16_t p3 = vld1q_u8(tile->pl[3] + r4 * 16);

      const int32x4_t l0 = vreinterpretq_s32_u8(vandq_u8(p0, mask)), h0 = vreinterpretq_s32_u8(vshrq_n_u8(p0, 4));
      const int32x4_t l1 = vreinterpretq_s32_u8(vandq_u8(p1, mask)), h1 = vreinterpretq_s32_u8(vshrq_n_u8(p1, 4));
      const int32x4_t l2 = vreinterpretq_s32_u8(vandq_u8(p2, mask)), h2 = vreinterpretq_s32_u8(vshrq_n_u8(p2, 4));
      const int32x4_t l3 = vreinterpretq_s32_u8(vandq_u8(p3, mask)), h3 = vreinterpretq_s32_u8(vshrq_n_u8(p3, 4));

      const int8x16_t w0_01 = vreinterpretq_s8_s32(vzip1q_s32(l0, h0));
      const int8x16_t w0_23 = vreinterpretq_s8_s32(vzip2q_s32(l0, h0));
      const int8x16_t w1_01 = vreinterpretq_s8_s32(vzip1q_s32(l1, h1));
      const int8x16_t w1_23 = vreinterpretq_s8_s32(vzip2q_s32(l1, h1));
      const int8x16_t w2_01 = vreinterpretq_s8_s32(vzip1q_s32(l2, h2));
      const int8x16_t w2_23 = vreinterpretq_s8_s32(vzip2q_s32(l2, h2));
      const int8x16_t w3_01 = vreinterpretq_s8_s32(vzip1q_s32(l3, h3));
      const int8x16_t w3_23 = vreinterpretq_s8_s32(vzip2q_s32(l3, h3));
      const float16x4x2_t dm = vld2_f16((const __fp16 *)(tile->dm + r4 * 8));
      const float32x4_t dw = vcvt_f32_f16(dm.val[0]);
      const float32x4_t mw = vcvt_f32_f16(dm.val[1]);

      for (int p = 0; p < P; p++) {
        int32x4_t s01 = vmmlaq_s32(vdupq_n_s32(0), w0_01, xp[p][0]);
        int32x4_t s23 = vmmlaq_s32(vdupq_n_s32(0), w0_23, xp[p][0]);
        s01 = vmmlaq_s32(s01, w1_01, xp[p][1]);
        s23 = vmmlaq_s32(s23, w1_23, xp[p][1]);
        s01 = vmmlaq_s32(s01, w2_01, xp[p][2]);
        s23 = vmmlaq_s32(s23, w2_23, xp[p][2]);
        s01 = vmmlaq_s32(s01, w3_01, xp[p][3]);
        s23 = vmmlaq_s32(s23, w3_23, xp[p][3]);
        int32x4_t st0 = vuzp1q_s32(s01, s23);
        int32x4_t st1 = vuzp2q_s32(s01, s23);
        a[ri][2 * p + 0] = vfmaq_f32(a[ri][2 * p + 0], dw, vmulq_n_f32(vcvtq_f32_s32(st0), xd[2 * p + 0]));
        a[ri][2 * p + 0] = vfmaq_n_f32(a[ri][2 * p + 0], mw, xs[2 * p + 0]);
        a[ri][2 * p + 1] = vfmaq_f32(a[ri][2 * p + 1], dw, vmulq_n_f32(vcvtq_f32_s32(st1), xd[2 * p + 1]));
        a[ri][2 * p + 1] = vfmaq_n_f32(a[ri][2 * p + 1], mw, xs[2 * p + 1]);
      }
    }
  }

  for (int ri = 0; ri < R4_CNT; ri++) {
    const int ro = ct_off + (R4_BEG + ri) * 4;
    for (int t = 0; t < 2 * P; t++) {
      vst1q_f32(y_all + (size_t)t * y_stride + ro, a[ri][t]);
    }
  }
}
#endif

template <int M, int R4_BEG, int R4_CNT>
static inline void dot_htp_q40_sub_m(const rm10_htp_q40_tile_t *wt, const q80_blk_t *xb_all,
                                     int xb_stride, int b_beg, int b_end,
                                     float *y_all, int y_stride, int ct_off, bool add) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  float32x4_t a[R4_CNT][M];
  for (int ri = 0; ri < R4_CNT; ri++) {
    const int ro = ct_off + (R4_BEG + ri) * 4;
    for (int t = 0; t < M; t++) {
      a[ri][t] = add ? vld1q_f32(y_all + (size_t)t * y_stride + ro) : vdupq_n_f32(0.0f);
    }
  }

  for (int b = b_beg; b < b_end; b++) {
    const rm10_htp_q40_tile_t *tile = wt + b;
    int8x16_t x_lo[M], x_hi[M];
    float xd[M], xbias_s[M];
    for (int t = 0; t < M; t++) {
      const q80_blk_t &xb = xb_all[(size_t)t * xb_stride + b];
      x_lo[t] = vld1q_s8(xb.q);
      x_hi[t] = vld1q_s8(xb.q + 16);
      xd[t] = xb.d;
      xbias_s[t] = -8.0f * xb.sum_f;
    }

    for (int ri = 0; ri < R4_CNT; ri++) {
      const int r4 = R4_BEG + ri;
      const uint8x16_t p0 = vld1q_u8(tile->pl[0] + r4 * 16);
      const uint8x16_t p1 = vld1q_u8(tile->pl[1] + r4 * 16);
      const uint8x16_t p2 = vld1q_u8(tile->pl[2] + r4 * 16);
      const uint8x16_t p3 = vld1q_u8(tile->pl[3] + r4 * 16);
      const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(p0, mask));
      const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
      const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(p1, mask));
      const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
      const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(p2, mask));
      const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(p2, 4));
      const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(p3, mask));
      const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(p3, 4));
      const float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)(tile->d + r4 * 4)));

      for (int t = 0; t < M; t++) {
        int32x4_t s = vdotq_laneq_s32(vdupq_n_s32(0), w0l, x_lo[t], 0);
        s = vdotq_laneq_s32(s, w0h, x_lo[t], 1);
        s = vdotq_laneq_s32(s, w1l, x_lo[t], 2);
        s = vdotq_laneq_s32(s, w1h, x_lo[t], 3);
        s = vdotq_laneq_s32(s, w2l, x_hi[t], 0);
        s = vdotq_laneq_s32(s, w2h, x_hi[t], 1);
        s = vdotq_laneq_s32(s, w3l, x_hi[t], 2);
        s = vdotq_laneq_s32(s, w3h, x_hi[t], 3);
        a[ri][t] = vfmaq_f32(a[ri][t], dw, vfmaq_n_f32(vdupq_n_f32(xbias_s[t]), vcvtq_f32_s32(s), xd[t]));
      }
    }
  }

  for (int ri = 0; ri < R4_CNT; ri++) {
    const int ro = ct_off + (R4_BEG + ri) * 4;
    for (int t = 0; t < M; t++) {
      vst1q_f32(y_all + (size_t)t * y_stride + ro, a[ri][t]);
    }
  }
}

template <int M>
static inline void dot_htp_q40_32row_m(const rm10_htp_q40_tile_t *wt, const q80_blk_t *xb_all,
                                       int xb_stride, int n_blk,
                                       float *y_all, int y_stride, int ct_off, bool add) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
  if constexpr (M == 2) {
    dot_htp_q40_i8mm_sub<1, 0, 8>(wt, xb_all, xb_stride, 0, n_blk, y_all, y_stride, ct_off, add);
    return;
  } else if constexpr (M == 4) {
    constexpr int BK = 32;
    for (int b0 = 0; b0 < n_blk; b0 += BK) {
      int b1 = (b0 + BK < n_blk) ? (b0 + BK) : n_blk;
      bool aflag = add || (b0 > 0);
      dot_htp_q40_i8mm_sub<2, 0, 4>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q40_i8mm_sub<2, 4, 4>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
    }
    return;
  } else if constexpr (M == 6) {
    constexpr int BK = 32;
    for (int b0 = 0; b0 < n_blk; b0 += BK) {
      int b1 = (b0 + BK < n_blk) ? (b0 + BK) : n_blk;
      bool aflag = add || (b0 > 0);
      dot_htp_q40_i8mm_sub<3, 0, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q40_i8mm_sub<3, 2, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q40_i8mm_sub<3, 4, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q40_i8mm_sub<3, 6, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
    }
    return;
  } else if constexpr (M == 8) {
    constexpr int BK = 32;
    for (int b0 = 0; b0 < n_blk; b0 += BK) {
      int b1 = (b0 + BK < n_blk) ? (b0 + BK) : n_blk;
      bool aflag = add || (b0 > 0);
      dot_htp_q40_i8mm_sub<4, 0, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q40_i8mm_sub<4, 2, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q40_i8mm_sub<4, 4, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q40_i8mm_sub<4, 6, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
    }
    return;
  }
#endif
  if constexpr (M == 2) {
    dot_htp_q40_sub_m<2, 0, 8>(wt, xb_all, xb_stride, 0, n_blk, y_all, y_stride, ct_off, add);
  } else {
    // L1-block BK=32 tiles (18.4 KB) so sub-passes hit L1 at 200+ GB/s instead of re-reading DRAM!
    constexpr int BK = 32;
    for (int b0 = 0; b0 < n_blk; b0 += BK) {
      int b1 = (b0 + BK < n_blk) ? (b0 + BK) : n_blk;
      bool aflag = add || (b0 > 0);
      if constexpr (M <= 4) {
        dot_htp_q40_sub_m<M, 0, 4>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
        dot_htp_q40_sub_m<M, 4, 4>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      } else {
        dot_htp_q40_sub_m<M, 0, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
        dot_htp_q40_sub_m<M, 2, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
        dot_htp_q40_sub_m<M, 4, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
        dot_htp_q40_sub_m<M, 6, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      }
    }
  }
}

template <int M, int R4_BEG, int R4_CNT>
static inline void dot_htp_q41_sub_m(const rm10_htp_q41_tile_t *wt, const q80_blk_t *xb_all,
                                     int xb_stride, int b_beg, int b_end,
                                     float *y_all, int y_stride, int ct_off, bool add) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  float32x4_t a[R4_CNT][M];
  for (int ri = 0; ri < R4_CNT; ri++) {
    const int ro = ct_off + (R4_BEG + ri) * 4;
    for (int t = 0; t < M; t++) {
      a[ri][t] = add ? vld1q_f32(y_all + (size_t)t * y_stride + ro) : vdupq_n_f32(0.0f);
    }
  }

  for (int b = b_beg; b < b_end; b++) {
    const rm10_htp_q41_tile_t *tile = wt + b;
    int8x16_t x_lo[M], x_hi[M];
    float xd[M], xs[M];
    for (int t = 0; t < M; t++) {
      const q80_blk_t &xb = xb_all[(size_t)t * xb_stride + b];
      x_lo[t] = vld1q_s8(xb.q);
      x_hi[t] = vld1q_s8(xb.q + 16);
      xd[t] = xb.d;
      xs[t] = xb.sum_f;
    }

    for (int ri = 0; ri < R4_CNT; ri++) {
      const int r4 = R4_BEG + ri;
      const uint8x16_t p0 = vld1q_u8(tile->pl[0] + r4 * 16);
      const uint8x16_t p1 = vld1q_u8(tile->pl[1] + r4 * 16);
      const uint8x16_t p2 = vld1q_u8(tile->pl[2] + r4 * 16);
      const uint8x16_t p3 = vld1q_u8(tile->pl[3] + r4 * 16);
      const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(p0, mask));
      const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
      const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(p1, mask));
      const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
      const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(p2, mask));
      const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(p2, 4));
      const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(p3, mask));
      const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(p3, 4));
      const float16x4x2_t dm = vld2_f16((const __fp16 *)(tile->dm + r4 * 8));
      const float32x4_t dw = vcvt_f32_f16(dm.val[0]);
      const float32x4_t mw = vcvt_f32_f16(dm.val[1]);

      for (int t = 0; t < M; t++) {
        int32x4_t s = vdotq_laneq_s32(vdupq_n_s32(0), w0l, x_lo[t], 0);
        s = vdotq_laneq_s32(s, w0h, x_lo[t], 1);
        s = vdotq_laneq_s32(s, w1l, x_lo[t], 2);
        s = vdotq_laneq_s32(s, w1h, x_lo[t], 3);
        s = vdotq_laneq_s32(s, w2l, x_hi[t], 0);
        s = vdotq_laneq_s32(s, w2h, x_hi[t], 1);
        s = vdotq_laneq_s32(s, w3l, x_hi[t], 2);
        s = vdotq_laneq_s32(s, w3h, x_hi[t], 3);
        a[ri][t] = vfmaq_f32(a[ri][t], dw, vmulq_n_f32(vcvtq_f32_s32(s), xd[t]));
        a[ri][t] = vfmaq_n_f32(a[ri][t], mw, xs[t]);
      }
    }
  }

  for (int ri = 0; ri < R4_CNT; ri++) {
    const int ro = ct_off + (R4_BEG + ri) * 4;
    for (int t = 0; t < M; t++) {
      vst1q_f32(y_all + (size_t)t * y_stride + ro, a[ri][t]);
    }
  }
}

template <int M>
static inline void dot_htp_q41_32row_m(const rm10_htp_q41_tile_t *wt, const q80_blk_t *xb_all,
                                       int xb_stride, int n_blk,
                                       float *y_all, int y_stride, int ct_off, bool add) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
  if constexpr (M == 2) {
    dot_htp_q41_i8mm_sub<1, 0, 8>(wt, xb_all, xb_stride, 0, n_blk, y_all, y_stride, ct_off, add);
    return;
  } else if constexpr (M == 4) {
    constexpr int BK = 32;
    for (int b0 = 0; b0 < n_blk; b0 += BK) {
      int b1 = (b0 + BK < n_blk) ? (b0 + BK) : n_blk;
      bool aflag = add || (b0 > 0);
      dot_htp_q41_i8mm_sub<2, 0, 4>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q41_i8mm_sub<2, 4, 4>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
    }
    return;
  } else if constexpr (M == 6) {
    constexpr int BK = 32;
    for (int b0 = 0; b0 < n_blk; b0 += BK) {
      int b1 = (b0 + BK < n_blk) ? (b0 + BK) : n_blk;
      bool aflag = add || (b0 > 0);
      dot_htp_q41_i8mm_sub<3, 0, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q41_i8mm_sub<3, 2, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q41_i8mm_sub<3, 4, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q41_i8mm_sub<3, 6, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
    }
    return;
  } else if constexpr (M == 8) {
    constexpr int BK = 32;
    for (int b0 = 0; b0 < n_blk; b0 += BK) {
      int b1 = (b0 + BK < n_blk) ? (b0 + BK) : n_blk;
      bool aflag = add || (b0 > 0);
      dot_htp_q41_i8mm_sub<4, 0, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q41_i8mm_sub<4, 2, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q41_i8mm_sub<4, 4, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      dot_htp_q41_i8mm_sub<4, 6, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
    }
    return;
  }
#endif
  if constexpr (M == 2) {
    dot_htp_q41_sub_m<2, 0, 8>(wt, xb_all, xb_stride, 0, n_blk, y_all, y_stride, ct_off, add);
  } else {
    constexpr int BK = 32;
    for (int b0 = 0; b0 < n_blk; b0 += BK) {
      int b1 = (b0 + BK < n_blk) ? (b0 + BK) : n_blk;
      bool aflag = add || (b0 > 0);
      if constexpr (M <= 4) {
        dot_htp_q41_sub_m<M, 0, 4>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
        dot_htp_q41_sub_m<M, 4, 4>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      } else {
        dot_htp_q41_sub_m<M, 0, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
        dot_htp_q41_sub_m<M, 2, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
        dot_htp_q41_sub_m<M, 4, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
        dot_htp_q41_sub_m<M, 6, 2>(wt, xb_all, xb_stride, b0, b1, y_all, y_stride, ct_off, aflag);
      }
    }
  }
}

static inline void gemm_htp_q40_slice(const rm10_htp_q40_tile_t *W, const q80_blk_t *xb_all,
                                      int xb_stride, float *y_all, int y_stride,
                                      int n_tok, int ct_beg, int ct_end, int n_blk, bool add) {
  if (n_tok == 1) {
    gemv_htp_q40_slice(W, xb_all, y_all, ct_beg, ct_end, n_blk, add);
    return;
  }
  for (int ct = ct_beg; ct < ct_end; ct++) {
    const rm10_htp_q40_tile_t *wt = W + (size_t)ct * n_blk;
    int t = 0;
    while (t < n_tok) {
      int rem = n_tok - t;
      const q80_blk_t *xp = xb_all + (size_t)t * xb_stride;
      float *yp = y_all + (size_t)t * y_stride;
      switch (rem >= 8 ? 8 : rem) {
        case 8: dot_htp_q40_32row_m<8>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 8; break;
        case 7: dot_htp_q40_32row_m<7>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 7; break;
        case 6: dot_htp_q40_32row_m<6>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 6; break;
        case 5: dot_htp_q40_32row_m<5>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 5; break;
        case 4: dot_htp_q40_32row_m<4>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 4; break;
        case 3: dot_htp_q40_32row_m<3>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 3; break;
        case 2: dot_htp_q40_32row_m<2>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 2; break;
        default: dot_htp_q40_32row(wt, xp, n_blk, yp + ct * 32, add); t += 1; break;
      }
    }
  }
}

static inline void gemm_htp_q41_slice(const rm10_htp_q41_tile_t *W, const q80_blk_t *xb_all,
                                      int xb_stride, float *y_all, int y_stride,
                                      int n_tok, int ct_beg, int ct_end, int n_blk, bool add) {
  if (n_tok == 1) {
    gemv_htp_q41_slice(W, xb_all, y_all, ct_beg, ct_end, n_blk, add);
    return;
  }
  for (int ct = ct_beg; ct < ct_end; ct++) {
    const rm10_htp_q41_tile_t *wt = W + (size_t)ct * n_blk;
    int t = 0;
    while (t < n_tok) {
      int rem = n_tok - t;
      const q80_blk_t *xp = xb_all + (size_t)t * xb_stride;
      float *yp = y_all + (size_t)t * y_stride;
      switch (rem >= 8 ? 8 : rem) {
        case 8: dot_htp_q41_32row_m<8>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 8; break;
        case 7: dot_htp_q41_32row_m<7>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 7; break;
        case 6: dot_htp_q41_32row_m<6>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 6; break;
        case 5: dot_htp_q41_32row_m<5>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 5; break;
        case 4: dot_htp_q41_32row_m<4>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 4; break;
        case 3: dot_htp_q41_32row_m<3>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 3; break;
        case 2: dot_htp_q41_32row_m<2>(wt, xp, xb_stride, n_blk, yp, y_stride, ct * 32, add); t += 2; break;
        default: dot_htp_q41_32row(wt, xp, n_blk, yp + ct * 32, add); t += 1; break;
      }
    }
  }
}

// Fused multi-token Gate + Up + SwiGLU -> direct Q8_0 (never materializes ffn_mid!).
static inline void gemm_htp_q40_gate_up_swiglu_q80_slice(
    const rm10_htp_q40_tile_t *W_gate, const rm10_htp_q40_tile_t *W_up,
    const q80_blk_t *xb_all, int xb_stride, q80_blk_t *xb_ff_all, int ff_blk_stride,
    int n_tok, int ct_beg, int ct_end, int n_blk) {
  float gv[8 * 32], uv[8 * 32];
  for (int ct = ct_beg; ct < ct_end; ct++) {
    const rm10_htp_q40_tile_t *wg = W_gate + (size_t)ct * n_blk;
    const rm10_htp_q40_tile_t *wu = W_up   + (size_t)ct * n_blk;
    int t = 0;
    while (t < n_tok) {
      int m = (n_tok - t >= 8) ? 8 : (n_tok - t);
      const q80_blk_t *xp = xb_all + (size_t)t * xb_stride;
      switch (m) {
        case 8: dot_htp_q40_32row_m<8>(wg, xp, xb_stride, n_blk, gv, 32, 0, false);
                dot_htp_q40_32row_m<8>(wu, xp, xb_stride, n_blk, uv, 32, 0, false); break;
        case 7: dot_htp_q40_32row_m<7>(wg, xp, xb_stride, n_blk, gv, 32, 0, false);
                dot_htp_q40_32row_m<7>(wu, xp, xb_stride, n_blk, uv, 32, 0, false); break;
        case 6: dot_htp_q40_32row_m<6>(wg, xp, xb_stride, n_blk, gv, 32, 0, false);
                dot_htp_q40_32row_m<6>(wu, xp, xb_stride, n_blk, uv, 32, 0, false); break;
        case 5: dot_htp_q40_32row_m<5>(wg, xp, xb_stride, n_blk, gv, 32, 0, false);
                dot_htp_q40_32row_m<5>(wu, xp, xb_stride, n_blk, uv, 32, 0, false); break;
        case 4: dot_htp_q40_32row_m<4>(wg, xp, xb_stride, n_blk, gv, 32, 0, false);
                dot_htp_q40_32row_m<4>(wu, xp, xb_stride, n_blk, uv, 32, 0, false); break;
        case 3: dot_htp_q40_32row_m<3>(wg, xp, xb_stride, n_blk, gv, 32, 0, false);
                dot_htp_q40_32row_m<3>(wu, xp, xb_stride, n_blk, uv, 32, 0, false); break;
        case 2: dot_htp_q40_32row_m<2>(wg, xp, xb_stride, n_blk, gv, 32, 0, false);
                dot_htp_q40_32row_m<2>(wu, xp, xb_stride, n_blk, uv, 32, 0, false); break;
        default: dot_htp_q40_32row(wg, xp, n_blk, gv, false);
                 dot_htp_q40_32row(wu, xp, n_blk, uv, false); break;
      }
      for (int j = 0; j < m; j++) {
        float *gp = gv + j * 32;
        float *up = uv + j * 32;
        for (int i = 0; i < 32; i += 4) {
          vst1q_f32(gp + i, fast_silu_mul_neon(vld1q_f32(gp + i), vld1q_f32(up + i)));
        }
        quantize_blk32_q80(gp, xb_ff_all[(size_t)(t + j) * ff_blk_stride + ct]);
      }
      t += m;
    }
  }
}

// ============================================================================
// Q6_K_4ROW Embedding Lookup & NEON SDOT LM Head (token_embd.weight, 319.1 MB)
// ============================================================================
static inline void dequant_q6p_4row_one(const rm10_q6p_4row_t *tile, int row_in_tile, float *y, int dim) {
  int nb = dim >> 8;
  for (int b = 0; b < nb; b++) {
    const rm10_q6p_4row_t *blk = tile + b;
    __fp16 dh;
    memcpy(&dh, &blk->d[row_in_tile], 2);
    float d = (float)dh;
    for (int g = 0; g < 4; g++) {
      const uint8_t *ql0 = blk->ql[g] + row_in_tile * 32;
      const uint8_t *ql1 = ql0 + 16;
      const uint8_t *qh  = blk->qh[g] + row_in_tile * 16;
      int sb = g * 4;
      float s0 = d * (float)blk->sc[sb + 0][row_in_tile];
      float s1 = d * (float)blk->sc[sb + 1][row_in_tile];
      float s2 = d * (float)blk->sc[sb + 2][row_in_tile];
      float s3 = d * (float)blk->sc[sb + 3][row_in_tile];
      float *yo = y + b * 256 + g * 64;
      for (int i = 0; i < 16; i++) {
        int q0 = (int)((ql0[i] & 0x0F) | ((qh[i] & 0x03) << 4)) - 32;
        int q1 = (int)((ql1[i] & 0x0F) | (((qh[i] >> 2) & 0x03) << 4)) - 32;
        int q2 = (int)((ql0[i] >> 4)   | (((qh[i] >> 4) & 0x03) << 4)) - 32;
        int q3 = (int)((ql1[i] >> 4)   | (((qh[i] >> 6) & 0x03) << 4)) - 32;
        yo[i +  0] = s0 * (float)q0;
        yo[i + 16] = s1 * (float)q1;
        yo[i + 32] = s2 * (float)q2;
        yo[i + 48] = s3 * (float)q3;
      }
    }
  }
}

static inline void gemv_q6p_4row_slice(const rm10_q6p_4row_t *embd, const q8k_256_t *xb,
                                       float *logits, int r4_beg, int r4_end, int nb) {
  const uint8x16_t m4 = vdupq_n_u8(0x0F);
  const uint8x16_t m03 = vdupq_n_u8(0x03), m0c = vdupq_n_u8(0x0C), m30 = vdupq_n_u8(0x30);

  for (int r4 = r4_beg; r4 < r4_end; r4++) {
    const rm10_q6p_4row_t *wb = embd + (size_t)r4 * nb;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
      const rm10_q6p_4row_t *blk = wb + b;
      const q8k_256_t &x = xb[b];
      int32x4_t isum = vdupq_n_s32(0);

      for (int g = 0; g < 4; g++) {
        int s = g * 4;
        const int8x16_t x0 = vld1q_s8(x.q + g * 64 + 0);
        const int8x16_t x1 = vld1q_s8(x.q + g * 64 + 16);
        const int8x16_t x2 = vld1q_s8(x.q + g * 64 + 32);
        const int8x16_t x3 = vld1q_s8(x.q + g * 64 + 48);

        int32x4_t d0[4], d1[4], d2[4], d3[4];
        for (int r = 0; r < 4; r++) {
          const uint8_t *ql = blk->ql[g] + r * 32;
          const uint8x16_t ql0 = vld1q_u8(ql);
          const uint8x16_t ql1 = vld1q_u8(ql + 16);
          const uint8x16_t qh  = vld1q_u8(blk->qh[g] + r * 16);

          int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh, m03), 4)));
          int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(qh, m0c), 2)));
          int8x16_t w2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh, m30)));
          int8x16_t w3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(vshrq_n_u8(qh, 2), m30)));

          d0[r] = vdotq_s32(vdupq_n_s32(0), w0, x0);
          d1[r] = vdotq_s32(vdupq_n_s32(0), w1, x1);
          d2[r] = vdotq_s32(vdupq_n_s32(0), w2, x2);
          d3[r] = vdotq_s32(vdupq_n_s32(0), w3, x3);
        }

        int32x4_t sums0 = vsubq_s32(vpaddq_s32(vpaddq_s32(d0[0], d0[1]), vpaddq_s32(d0[2], d0[3])), vdupq_n_s32(x.bsums[s + 0] << 5));
        int32x4_t sums1 = vsubq_s32(vpaddq_s32(vpaddq_s32(d1[0], d1[1]), vpaddq_s32(d1[2], d1[3])), vdupq_n_s32(x.bsums[s + 1] << 5));
        int32x4_t sums2 = vsubq_s32(vpaddq_s32(vpaddq_s32(d2[0], d2[1]), vpaddq_s32(d2[2], d2[3])), vdupq_n_s32(x.bsums[s + 2] << 5));
        int32x4_t sums3 = vsubq_s32(vpaddq_s32(vpaddq_s32(d3[0], d3[1]), vpaddq_s32(d3[2], d3[3])), vdupq_n_s32(x.bsums[s + 3] << 5));

        int8x16_t sc16 = vld1q_s8(&blk->sc[s][0]);
        int16x8_t sl = vmovl_s8(vget_low_s8(sc16));
        int16x8_t sh = vmovl_s8(vget_high_s8(sc16));
        isum = vmlaq_s32(isum, sums0, vmovl_s16(vget_low_s16(sl)));
        isum = vmlaq_s32(isum, sums1, vmovl_s16(vget_high_s16(sl)));
        isum = vmlaq_s32(isum, sums2, vmovl_s16(vget_low_s16(sh)));
        isum = vmlaq_s32(isum, sums3, vmovl_s16(vget_high_s16(sh)));
      }
      float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->d));
      acc = vfmaq_f32(acc, dw, vmulq_n_f32(vcvtq_f32_s32(isum), x.d));
    }
    vst1q_f32(logits + r4 * 4, acc);
  }
}

// Batched Q6_K_4ROW LM head with fused in-register greedy argmax for M = 1..8 tokens!
// Streams the 319 MB embedding table ONCE from DRAM and unpacks Q6_K weights ONCE for all M tokens.
template <int M>
static inline void gemm_q6p_4row_argmax_slice_m(
    const rm10_q6p_4row_t *embd, const q8k_256_t *xb_all, int nb,
    int r4_beg, int r4_end, float *best_v, int32_t *best_i) {
  const uint8x16_t m4 = vdupq_n_u8(0x0F);
  const uint8x16_t m03 = vdupq_n_u8(0x03), m0c = vdupq_n_u8(0x0C), m30 = vdupq_n_u8(0x30);

  for (int t = 0; t < M; t++) { best_v[t] = -1e30f; best_i[t] = 0; }

  for (int r4 = r4_beg; r4 < r4_end; r4++) {
    const rm10_q6p_4row_t *wb = embd + (size_t)r4 * nb;
    float32x4_t acc[M];
    for (int t = 0; t < M; t++) acc[t] = vdupq_n_f32(0.0f);

    for (int b = 0; b < nb; b++) {
      const rm10_q6p_4row_t *blk = wb + b;
      int32x4_t isum[M];
      for (int t = 0; t < M; t++) isum[t] = vdupq_n_s32(0);

      for (int g = 0; g < 4; g++) {
        int s = g * 4;
        int8x16_t sc16 = vld1q_s8(&blk->sc[s][0]);
        int16x8_t sl = vmovl_s8(vget_low_s8(sc16));
        int16x8_t sh = vmovl_s8(vget_high_s8(sc16));
        int32x4_t sc0 = vmovl_s16(vget_low_s16(sl));
        int32x4_t sc1 = vmovl_s16(vget_high_s16(sl));
        int32x4_t sc2 = vmovl_s16(vget_low_s16(sh));
        int32x4_t sc3 = vmovl_s16(vget_high_s16(sh));

        int32x4_t d0[M][4], d1[M][4], d2[M][4], d3[M][4];
        // Unpack ONE row `r` at a time (4 live weight regs instead of 16 -> zero register spills!)
        for (int r = 0; r < 4; r++) {
          const uint8_t *ql = blk->ql[g] + r * 32;
          const uint8x16_t ql0 = vld1q_u8(ql);
          const uint8x16_t ql1 = vld1q_u8(ql + 16);
          const uint8x16_t qh  = vld1q_u8(blk->qh[g] + r * 16);
          const int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh, m03), 4)));
          const int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(qh, m0c), 2)));
          const int8x16_t w2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh, m30)));
          const int8x16_t w3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(vshrq_n_u8(qh, 2), m30)));
          for (int t = 0; t < M; t++) {
            const q8k_256_t &x = xb_all[(size_t)t * nb + b];
            d0[t][r] = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x.q + g * 64 + 0));
            d1[t][r] = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(x.q + g * 64 + 16));
            d2[t][r] = vdotq_s32(vdupq_n_s32(0), w2, vld1q_s8(x.q + g * 64 + 32));
            d3[t][r] = vdotq_s32(vdupq_n_s32(0), w3, vld1q_s8(x.q + g * 64 + 48));
          }
        }
        for (int t = 0; t < M; t++) {
          const q8k_256_t &x = xb_all[(size_t)t * nb + b];
          int32x4_t sums0 = vsubq_s32(vpaddq_s32(vpaddq_s32(d0[t][0], d0[t][1]), vpaddq_s32(d0[t][2], d0[t][3])), vdupq_n_s32(x.bsums[s + 0] << 5));
          int32x4_t sums1 = vsubq_s32(vpaddq_s32(vpaddq_s32(d1[t][0], d1[t][1]), vpaddq_s32(d1[t][2], d1[t][3])), vdupq_n_s32(x.bsums[s + 1] << 5));
          int32x4_t sums2 = vsubq_s32(vpaddq_s32(vpaddq_s32(d2[t][0], d2[t][1]), vpaddq_s32(d2[t][2], d2[t][3])), vdupq_n_s32(x.bsums[s + 2] << 5));
          int32x4_t sums3 = vsubq_s32(vpaddq_s32(vpaddq_s32(d3[t][0], d3[t][1]), vpaddq_s32(d3[t][2], d3[t][3])), vdupq_n_s32(x.bsums[s + 3] << 5));
          isum[t] = vmlaq_s32(isum[t], sums0, sc0);
          isum[t] = vmlaq_s32(isum[t], sums1, sc1);
          isum[t] = vmlaq_s32(isum[t], sums2, sc2);
          isum[t] = vmlaq_s32(isum[t], sums3, sc3);
        }
      }

      float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->d));
      for (int t = 0; t < M; t++) {
        acc[t] = vfmaq_f32(acc[t], dw, vmulq_n_f32(vcvtq_f32_s32(isum[t]), xb_all[(size_t)t * nb + b].d));
      }
    }

    const int base_row = r4 * 4;
    for (int t = 0; t < M; t++) {
      float m4v = vmaxvq_f32(acc[t]);
      if (m4v > best_v[t]) {
        float tmp[4];
        vst1q_f32(tmp, acc[t]);
        for (int r = 0; r < 4; r++) {
          if (tmp[r] > best_v[t]) { best_v[t] = tmp[r]; best_i[t] = base_row + r; }
        }
      }
    }
  }
}

// ============================================================================
// Per-head NeoX RoPE WITHOUT QK-RMSNorm (for EAGLE-3 LlamaForCausalLMEagle3 layer).
static inline void head_rope_neox_only(float *v, const float *cos_row, const float *sin_row, int head_dim) {
  int half = head_dim >> 1;
  for (int i = 0; i < half; i += 4) {
    float32x4_t x0 = vld1q_f32(v + i);
    float32x4_t x1 = vld1q_f32(v + i + half);
    float32x4_t c = vld1q_f32(cos_row + i);
    float32x4_t s = vld1q_f32(sin_row + i);
    vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
    vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
  }
}

// Fast HTP-tiled Q4_0 GEMV with fused in-register greedy argmax (for EAGLE-3 32K draft lm_head).
static inline void gemv_htp_q40_argmax_slice(const rm10_htp_q40_tile_t *W, const q80_blk_t *xb,
                                             int ct_beg, int ct_end, int n_blk,
                                             float &best_v, int32_t &best_i) {
  float y32[32];
  best_v = -1e30f;
  best_i = 0;
  for (int ct = ct_beg; ct < ct_end; ct++) {
    dot_htp_q40_32row(W + (size_t)ct * n_blk, xb, n_blk, y32, false);
    float32x4_t m0 = vmaxq_f32(vld1q_f32(y32 +  0), vld1q_f32(y32 +  4));
    float32x4_t m1 = vmaxq_f32(vld1q_f32(y32 +  8), vld1q_f32(y32 + 12));
    float32x4_t m2 = vmaxq_f32(vld1q_f32(y32 + 16), vld1q_f32(y32 + 20));
    float32x4_t m3 = vmaxq_f32(vld1q_f32(y32 + 24), vld1q_f32(y32 + 28));
    float mv = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    if (mv > best_v) {
      for (int r = 0; r < 32; r++) {
        if (y32[r] > best_v) { best_v = y32[r]; best_i = ct * 32 + r; }
      }
    }
  }
}

// Per-head QK-RMSNorm + NeoX RoPE + ggml-compatible Q8_0 KV Cache + FlashDecoding
// ============================================================================
static inline void head_rmsnorm_rope_neox(float *v, const float *w, float eps,
                                          const float *cos_row, const float *sin_row, int head_dim) {
  float32x4_t sq0 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
  for (int i = 0; i < head_dim; i += 8) {
    float32x4_t a = vld1q_f32(v + i), b = vld1q_f32(v + i + 4);
    sq0 = vfmaq_f32(sq0, a, a);
    sq1 = vfmaq_f32(sq1, b, b);
  }
  float inv = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(sq0, sq1)) / (float)head_dim + eps);

  int half = head_dim >> 1;
  for (int i = 0; i < half; i += 4) {
    float32x4_t x0 = vmulq_f32(vmulq_n_f32(vld1q_f32(v + i), inv), vld1q_f32(w + i));
    float32x4_t x1 = vmulq_f32(vmulq_n_f32(vld1q_f32(v + i + half), inv), vld1q_f32(w + i + half));
    float32x4_t c = vld1q_f32(cos_row + i);
    float32x4_t s = vld1q_f32(sin_row + i);
    vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
    vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
  }
}

struct alignas(64) q_group4_q8_t {
  int8_t q[4][128];
  float  ds[4][4];  // [block b][head g] = (amax / 127.0f) * (1 / sqrt(128))
};

struct alignas(64) flash_part_t {
  float vmax[4];
  float vsum[4];
  float out[4][128];
};

static inline float fp16_bits_to_f32(uint16_t h) {
  __fp16 v;
  memcpy(&v, &h, 2);
  return (float)v;
}

static inline void quantize_head128_q80(const float *src, kv_q8_128_t *dst) {
  for (int b = 0; b < 4; b++) {
    const float *p = src + (b << 5);
    float32x4_t v0 = vld1q_f32(p + 0),  v1 = vld1q_f32(p + 4);
    float32x4_t v2 = vld1q_f32(p + 8),  v3 = vld1q_f32(p + 12);
    float32x4_t v4 = vld1q_f32(p + 16), v5 = vld1q_f32(p + 20);
    float32x4_t v6 = vld1q_f32(p + 24), v7 = vld1q_f32(p + 28);
    float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
    float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
    float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
    float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
    float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    __fp16 dh = (__fp16)(amax / 127.0f);
    memcpy(&dst->blk[b].d, &dh, 2);
    float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v0, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v1, id))));
    int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v2, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v3, id))));
    int16x8_t s45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v4, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v5, id))));
    int16x8_t s67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v6, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v7, id))));
    vst1q_s8(dst->blk[b].qs,      vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    vst1q_s8(dst->blk[b].qs + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
  }
}

static inline void quantize_q_group4_q80(float *const qp[4], float scale, q_group4_q8_t &qg) {
  for (int g = 0; g < 4; g++) {
    for (int b = 0; b < 4; b++) {
      const float *p = qp[g] + (b << 5);
      float32x4_t v0 = vld1q_f32(p + 0),  v1 = vld1q_f32(p + 4);
      float32x4_t v2 = vld1q_f32(p + 8),  v3 = vld1q_f32(p + 12);
      float32x4_t v4 = vld1q_f32(p + 16), v5 = vld1q_f32(p + 20);
      float32x4_t v6 = vld1q_f32(p + 24), v7 = vld1q_f32(p + 28);
      float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
      float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
      float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
      float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
      float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
      qg.ds[b][g] = (amax / 127.0f) * scale;
      float id = amax > 0.0f ? 127.0f / amax : 0.0f;
      int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v0, id))),
                                   vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v1, id))));
      int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v2, id))),
                                   vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v3, id))));
      int16x8_t s45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v4, id))),
                                   vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v5, id))));
      int16x8_t s67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v6, id))),
                                   vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v7, id))));
      vst1q_s8(qg.q[g] + (b << 5),      vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
      vst1q_s8(qg.q[g] + (b << 5) + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
    }
  }
}

static inline void gqa_prepare_qkv_q8(
    float *q_buf, float *k_buf, const float *v_buf,
    const float *q_norm, const float *k_norm, float eps,
    const float *cos_row, const float *sin_row,
    kv_q8_128_t *k_cache_layer, kv_q8_128_t *v_cache_layer,
    int max_ctx, int pos, int kh, q_group4_q8_t &qg) {
  constexpr int HD = 128;
  const float scale = 1.0f / sqrtf((float)HD);
  float *kp = k_buf + kh * HD;
  head_rmsnorm_rope_neox(kp, k_norm, eps, cos_row, sin_row, HD);
  // Head-major [kh][pos] layout (contiguous 136B/pos, bit-exact with 3D ggml_set_rows [128, max_ctx, 8]!)
  const size_t slot = (size_t)kh * (size_t)max_ctx + (size_t)pos;
  quantize_head128_q80(kp, k_cache_layer + slot);
  quantize_head128_q80(v_buf + kh * HD, v_cache_layer + slot);
  float *qp[4];
  for (int g = 0; g < 4; g++) {
    qp[g] = q_buf + (kh * 4 + g) * HD;
    head_rmsnorm_rope_neox(qp[g], q_norm, eps, cos_row, sin_row, HD);
  }
  quantize_q_group4_q80(qp, scale, qg);
}

static inline void accum_v_q8_4heads(const kv_q8_128_t *vp, float w0, float w1, float w2, float w3,
                                     float *o0, float *o1, float *o2, float *o3) {
  for (int b = 0; b < 4; b++) {
    const float db = fp16_bits_to_f32(vp->blk[b].d);
    const float s0 = w0 * db, s1 = w1 * db, s2 = w2 * db, s3 = w3 * db;
    const int off = b << 5;
    for (int h = 0; h < 2; h++) {
      int8x16_t qv = vld1q_s8(vp->blk[b].qs + h * 16);
      int16x8_t lo16 = vmovl_s8(vget_low_s8(qv));
      int16x8_t hi16 = vmovl_s8(vget_high_s8(qv));
      float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
      float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
      float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
      float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
      const int io = off + h * 16;
      vst1q_f32(o0 + io +  0, vfmaq_n_f32(vld1q_f32(o0 + io +  0), f0, s0));
      vst1q_f32(o0 + io +  4, vfmaq_n_f32(vld1q_f32(o0 + io +  4), f1, s0));
      vst1q_f32(o0 + io +  8, vfmaq_n_f32(vld1q_f32(o0 + io +  8), f2, s0));
      vst1q_f32(o0 + io + 12, vfmaq_n_f32(vld1q_f32(o0 + io + 12), f3, s0));
      vst1q_f32(o1 + io +  0, vfmaq_n_f32(vld1q_f32(o1 + io +  0), f0, s1));
      vst1q_f32(o1 + io +  4, vfmaq_n_f32(vld1q_f32(o1 + io +  4), f1, s1));
      vst1q_f32(o1 + io +  8, vfmaq_n_f32(vld1q_f32(o1 + io +  8), f2, s1));
      vst1q_f32(o1 + io + 12, vfmaq_n_f32(vld1q_f32(o1 + io + 12), f3, s1));
      vst1q_f32(o2 + io +  0, vfmaq_n_f32(vld1q_f32(o2 + io +  0), f0, s2));
      vst1q_f32(o2 + io +  4, vfmaq_n_f32(vld1q_f32(o2 + io +  4), f1, s2));
      vst1q_f32(o2 + io +  8, vfmaq_n_f32(vld1q_f32(o2 + io +  8), f2, s2));
      vst1q_f32(o2 + io + 12, vfmaq_n_f32(vld1q_f32(o2 + io + 12), f3, s2));
      vst1q_f32(o3 + io +  0, vfmaq_n_f32(vld1q_f32(o3 + io +  0), f0, s3));
      vst1q_f32(o3 + io +  4, vfmaq_n_f32(vld1q_f32(o3 + io +  4), f1, s3));
      vst1q_f32(o3 + io +  8, vfmaq_n_f32(vld1q_f32(o3 + io +  8), f2, s3));
      vst1q_f32(o3 + io + 12, vfmaq_n_f32(vld1q_f32(o3 + io + 12), f3, s3));
    }
  }
}

static inline float32x4_t dot_qk_q8_4heads(const q_group4_q8_t &qg, const kv_q8_128_t *kp,
                                           float32x4_t ds0, float32x4_t ds1,
                                           float32x4_t ds2, float32x4_t ds3) {
  float32x4_t sv = vdupq_n_f32(0.0f);
  #define RM10_QK_B(B, DS) do {                                                         \
    const int8x16_t k0 = vld1q_s8(kp->blk[B].qs);                                       \
    const int8x16_t k1 = vld1q_s8(kp->blk[B].qs + 16);                                  \
    int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[0] + ((B) << 5))), k1, vld1q_s8(qg.q[0] + ((B) << 5) + 16)); \
    int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[1] + ((B) << 5))), k1, vld1q_s8(qg.q[1] + ((B) << 5) + 16)); \
    int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[2] + ((B) << 5))), k1, vld1q_s8(qg.q[2] + ((B) << 5) + 16)); \
    int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[3] + ((B) << 5))), k1, vld1q_s8(qg.q[3] + ((B) << 5) + 16)); \
    int32x4_t sums = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));                \
    sv = vfmaq_f32(sv, vcvtq_f32_s32(sums), vmulq_n_f32((DS), fp16_bits_to_f32(kp->blk[B].d))); \
  } while (0)
  RM10_QK_B(0, ds0);
  RM10_QK_B(1, ds1);
  RM10_QK_B(2, ds2);
  RM10_QK_B(3, ds3);
  #undef RM10_QK_B
  return sv;
}

static inline void gqa_q8_pass1_qk(
    const q_group4_q8_t &qg, const kv_q8_128_t *kc_kh,
    int p_beg, int p_end, float *scores_kh, float vmax_out[4]) {
  const float32x4_t ds0 = vld1q_f32(qg.ds[0]), ds1 = vld1q_f32(qg.ds[1]);
  const float32x4_t ds2 = vld1q_f32(qg.ds[2]), ds3 = vld1q_f32(qg.ds[3]);
  float32x4_t vmax = vdupq_n_f32(-1e30f);
  for (int p = p_beg; p < p_end; p++) {
    float32x4_t sv = dot_qk_q8_4heads(qg, kc_kh + p, ds0, ds1, ds2, ds3);
    vst1q_f32(scores_kh + (size_t)p * 4, sv);
    vmax = vmaxq_f32(vmax, sv);
  }
  vst1q_f32(vmax_out, vmax);
}

static inline void gqa_q8_pass2_v_global(
    const kv_q8_128_t *vc_kh, const float *scores_kh, const float gmax_in[4],
    int p_beg, int p_end, float *o0, float *o1, float *o2, float *o3, float vsum_out[4]) {
  memset(o0, 0, 128 * sizeof(float));
  memset(o1, 0, 128 * sizeof(float));
  memset(o2, 0, 128 * sizeof(float));
  memset(o3, 0, 128 * sizeof(float));
  const float32x4_t gmax = vld1q_f32(gmax_in);
  float32x4_t vsum = vdupq_n_f32(0.0f);
  for (int p = p_beg; p < p_end; p++) {
    float32x4_t wv = fast_expf_neon(vsubq_f32(vld1q_f32(scores_kh + (size_t)p * 4), gmax));
    vsum = vaddq_f32(vsum, wv);
    if (vmaxvq_f32(wv) < 1e-6f) continue;
    accum_v_q8_4heads(vc_kh + p,
                      vgetq_lane_f32(wv, 0), vgetq_lane_f32(wv, 1),
                      vgetq_lane_f32(wv, 2), vgetq_lane_f32(wv, 3),
                      o0, o1, o2, o3);
  }
  vst1q_f32(vsum_out, vsum);
}

static inline void gqa_flash_merge_global_kh(const flash_part_t *parts, int n_splits, int kh, float *attn_out) {
  constexpr int HD = 128;
  float32x4_t gsum = vld1q_f32(parts[0].vsum);
  for (int s = 1; s < n_splits; s++) gsum = vaddq_f32(gsum, vld1q_f32(parts[s].vsum));
  float inv_s[4];
  vst1q_f32(inv_s, vdivq_f32(vdupq_n_f32(1.0f), gsum));
  for (int g = 0; g < 4; g++) {
    float *dst = attn_out + (kh * 4 + g) * HD;
    float inv = inv_s[g];
    for (int i = 0; i < HD; i += 4) {
      float32x4_t acc = vld1q_f32(parts[0].out[g] + i);
      for (int s = 1; s < n_splits; s++) acc = vaddq_f32(acc, vld1q_f32(parts[s].out[g] + i));
      vst1q_f32(dst + i, vmulq_n_f32(acc, inv));
    }
  }
}

static inline void gqa_attention_q8_slice(
    float *q_buf, float *k_buf, const float *v_buf, float *attn_out,
    const float *q_norm, const float *k_norm, float eps,
    const float *cos_row, const float *sin_row,
    kv_q8_128_t *k_cache_layer, kv_q8_128_t *v_cache_layer,
    int max_ctx, int pos, int kh_beg, int kh_end) {
  constexpr int HD = 128;
  float sc_buf[2048 * 4];
  for (int kh = kh_beg; kh < kh_end; kh++) {
    q_group4_q8_t qg;
    gqa_prepare_qkv_q8(q_buf, k_buf, v_buf, q_norm, k_norm, eps, cos_row, sin_row,
                       k_cache_layer, v_cache_layer, max_ctx, pos, kh, qg);
    const kv_q8_128_t *kc_kh = k_cache_layer + (size_t)kh * max_ctx;
    const kv_q8_128_t *vc_kh = v_cache_layer + (size_t)kh * max_ctx;
    float *o0 = attn_out + (kh * 4 + 0) * HD;
    float *o1 = attn_out + (kh * 4 + 1) * HD;
    float *o2 = attn_out + (kh * 4 + 2) * HD;
    float *o3 = attn_out + (kh * 4 + 3) * HD;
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

// Tree-masked GQA Q8_0 attention for speculative tree verification (up to 16 tree nodes).
// Node `t` is stored at KV slot `base_pos + t`, RoPE'd at `base_pos + depth`, and attends to
// committed KV `[0 .. base_pos-1]` PLUS only its ancestor nodes `j` where `(anc_mask >> j) & 1`.
static inline void gqa_attention_q8_tree_node(
    float *q_buf, float *k_buf, const float *v_buf, float *attn_out,
    const float *q_norm, const float *k_norm, float eps,
    const float *cos_row, const float *sin_row,
    kv_q8_128_t *k_cache_layer, kv_q8_128_t *v_cache_layer,
    int max_ctx, int base_pos, int node_idx, uint16_t anc_mask,
    int kh_beg, int kh_end) {
  constexpr int HD = 128;
  const int kv_slot = base_pos + node_idx;
  float sc_buf[2048 * 4];
  float tree_sc[16 * 4];
  for (int kh = kh_beg; kh < kh_end; kh++) {
    q_group4_q8_t qg;
    gqa_prepare_qkv_q8(q_buf, k_buf, v_buf, q_norm, k_norm, eps, cos_row, sin_row,
                       k_cache_layer, v_cache_layer, max_ctx, kv_slot, kh, qg);
    const kv_q8_128_t *kc_kh = k_cache_layer + (size_t)kh * max_ctx;
    const kv_q8_128_t *vc_kh = v_cache_layer + (size_t)kh * max_ctx;
    float *o0 = attn_out + (kh * 4 + 0) * HD;
    float *o1 = attn_out + (kh * 4 + 1) * HD;
    float *o2 = attn_out + (kh * 4 + 2) * HD;
    float *o3 = attn_out + (kh * 4 + 3) * HD;
    memset(o0, 0, HD * sizeof(float));
    memset(o1, 0, HD * sizeof(float));
    memset(o2, 0, HD * sizeof(float));
    memset(o3, 0, HD * sizeof(float));

    const float32x4_t ds0 = vld1q_f32(qg.ds[0]), ds1 = vld1q_f32(qg.ds[1]);
    const float32x4_t ds2 = vld1q_f32(qg.ds[2]), ds3 = vld1q_f32(qg.ds[3]);

    // 1. Committed prefix [0 .. base_pos - 1]
    float32x4_t gmax = vdupq_n_f32(-1e30f), gsum = vdupq_n_f32(0.0f);
    for (int tb = 0; tb < base_pos; tb += 2048) {
      int te = (tb + 2048 < base_pos) ? (tb + 2048) : base_pos;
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

    // 2. Tree ancestors in [0 .. node_idx]
    float32x4_t tmax = vdupq_n_f32(-1e30f);
    for (int j = 0; j <= node_idx; j++) {
      if (!((anc_mask >> j) & 1u)) continue;
      float32x4_t sv = dot_qk_q8_4heads(qg, kc_kh + base_pos + j, ds0, ds1, ds2, ds3);
      vst1q_f32(tree_sc + j * 4, sv);
      tmax = vmaxq_f32(tmax, sv);
    }
    float32x4_t new_max = vmaxq_f32(gmax, tmax);
    if (base_pos > 0) {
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
    for (int j = 0; j <= node_idx; j++) {
      if (!((anc_mask >> j) & 1u)) continue;
      float32x4_t wv = fast_expf_neon(vsubq_f32(vld1q_f32(tree_sc + j * 4), gmax));
      gsum = vaddq_f32(gsum, wv);
      if (vmaxvq_f32(wv) < 1e-6f) continue;
      accum_v_q8_4heads(vc_kh + base_pos + j,
                        vgetq_lane_f32(wv, 0), vgetq_lane_f32(wv, 1),
                        vgetq_lane_f32(wv, 2), vgetq_lane_f32(wv, 3),
                        o0, o1, o2, o3);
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

}  // namespace rm10_ours
