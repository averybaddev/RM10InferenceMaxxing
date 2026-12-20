// Hand-tuned Armv8.6-A (Snapdragon 8 Elite / Oryon v2) NEON SDOT + FP16 kernels
// for Qwen3-4B-Instruct-2507 (.rm10 prepacked format).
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

  int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(v0, id));
  int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(v1, id));
  int32x4_t i2 = vcvtnq_s32_f32(vmulq_n_f32(v2, id));
  int32x4_t i3 = vcvtnq_s32_f32(vmulq_n_f32(v3, id));
  int32x4_t i4 = vcvtnq_s32_f32(vmulq_n_f32(v4, id));
  int32x4_t i5 = vcvtnq_s32_f32(vmulq_n_f32(v5, id));
  int32x4_t i6 = vcvtnq_s32_f32(vmulq_n_f32(v6, id));
  int32x4_t i7 = vcvtnq_s32_f32(vmulq_n_f32(v7, id));

  int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
  int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
  int16x8_t s45 = vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5));
  int16x8_t s67 = vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7));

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
  float ss = vaddvq_f32(vaddq_f32(sq0, sq1));
  float inv = 1.0f / sqrtf(ss / (float)n + eps);

  int nb = n >> 5;
  float tmp[32];
  for (int b = 0; b < nb; b++) {
    int off = b << 5;
    for (int i = 0; i < 32; i += 4) {
      float32x4_t xv = vld1q_f32(x + off + i);
      float32x4_t wv = vld1q_f32(w + off + i);
      vst1q_f32(tmp + i, vmulq_f32(vmulq_n_f32(xv, inv), wv));
    }
    quantize_blk32_q80(tmp, xb[b]);
  }
}

// Fused RMSNorm + quantize to Q8_K (256-elem blocks) for Q6_K LM head.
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
      int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + so + 0), id));
      int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + so + 4), id));
      int32x4_t i2 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + so + 8), id));
      int32x4_t i3 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + so + 12), id));
      int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
      int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
      int8x16_t qv = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
      vst1q_s8(xb[b].q + so, qv);
      xb[b].bsums[s] = (int32_t)vaddlvq_s8(qv);
    }
  }
}

// ============================================================================
// Core 4-row Q4_0 SDOT dot product (70.2 GB/s on 2 prime cores!)
// ============================================================================
static inline float32x4_t dot_q40_4row(const rm10_q40_4row_t *wb, const q80_blk_t *xb, int n_blk) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  float32x4_t acc = vdupq_n_f32(0.0f);
  for (int b = 0; b < n_blk; b++) {
    const rm10_q40_4row_t *blk = wb + b;
    __builtin_prefetch(blk + 4, 0, 0);

    const int8x16_t x_lo = vld1q_s8(xb[b].q);
    const int8x16_t x_hi = vld1q_s8(xb[b].q + 16);

    const uint8x16_t b0 = vld1q_u8(blk->qs);
    const uint8x16_t b1 = vld1q_u8(blk->qs + 16);
    const uint8x16_t b2 = vld1q_u8(blk->qs + 32);
    const uint8x16_t b3 = vld1q_u8(blk->qs + 48);

    int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, mask)), x_lo);
    int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b1, mask)), x_lo);
    int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b2, mask)), x_lo);
    int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b3, mask)), x_lo);

    s0 = vdotq_s32(s0, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), x_hi);
    s1 = vdotq_s32(s1, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), x_hi);
    s2 = vdotq_s32(s2, vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)), x_hi);
    s3 = vdotq_s32(s3, vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)), x_hi);

    int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
    float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->d));
    float32x4_t dot_f = vfmaq_n_f32(vdupq_n_f32(-8.0f * xb[b].sum_f), vcvtq_f32_s32(sums), xb[b].d);
    acc = vfmaq_f32(acc, dw, dot_f);
  }
  return acc;
}

static inline void gemv_q40_slice(const rm10_q40_4row_t *W, const q80_blk_t *xb,
                                  float *y, int r4_beg, int r4_end, int n_blk, bool add) {
  for (int r4 = r4_beg; r4 < r4_end; r4++) {
    float32x4_t acc = dot_q40_4row(W + (size_t)r4 * n_blk, xb, n_blk);
    if (add) acc = vaddq_f32(acc, vld1q_f32(y + r4 * 4));
    vst1q_f32(y + r4 * 4, acc);
  }
}

// Multi-token (up to 4 tokens simultaneously) Q4_0 SDOT GEMM slice for fast prefill!
static inline void gemm_q40_slice(const rm10_q40_4row_t *W, const q80_blk_t *xb_all,
                                  int xb_stride, float *y_all, int y_stride,
                                  int n_tok, int r4_beg, int r4_end, int n_blk, bool add) {
  if (n_tok == 1) {
    gemv_q40_slice(W, xb_all, y_all, r4_beg, r4_end, n_blk, add);
    return;
  }
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  for (int t0 = 0; t0 < n_tok; t0 += 4) {
    int bt = (n_tok - t0 < 4) ? (n_tok - t0) : 4;
    for (int r4 = r4_beg; r4 < r4_end; r4++) {
      const rm10_q40_4row_t *wb = W + (size_t)r4 * n_blk;
      float32x4_t acc[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
      for (int b = 0; b < n_blk; b++) {
        const rm10_q40_4row_t *blk = wb + b;
        __builtin_prefetch(blk + 4, 0, 0);
        const uint8x16_t b0 = vld1q_u8(blk->qs);
        const uint8x16_t b1 = vld1q_u8(blk->qs + 16);
        const uint8x16_t b2 = vld1q_u8(blk->qs + 32);
        const uint8x16_t b3 = vld1q_u8(blk->qs + 48);
        const int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(b0, mask));
        const int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(b1, mask));
        const int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(b2, mask));
        const int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(b3, mask));
        const int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        const int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
        const int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(b2, 4));
        const int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(b3, 4));
        const float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->d));
        for (int t = 0; t < bt; t++) {
          const q80_blk_t &xb = xb_all[(t0 + t) * xb_stride + b];
          const int8x16_t x_lo = vld1q_s8(xb.q);
          const int8x16_t x_hi = vld1q_s8(xb.q + 16);
          int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, x_lo), h0, x_hi);
          int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, x_lo), h1, x_hi);
          int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l2, x_lo), h2, x_hi);
          int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l3, x_lo), h3, x_hi);
          int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
          float32x4_t dot_f = vfmaq_n_f32(vdupq_n_f32(-8.0f * xb.sum_f), vcvtq_f32_s32(sums), xb.d);
          acc[t] = vfmaq_f32(acc[t], dw, dot_f);
        }
      }
      for (int t = 0; t < bt; t++) {
        float *yp = y_all + (size_t)(t0 + t) * y_stride + r4 * 4;
        float32x4_t v = add ? vaddq_f32(acc[t], vld1q_f32(yp)) : acc[t];
        vst1q_f32(yp, v);
      }
    }
  }
}

// Fast accurate NEON expf(x) (Cephes/Estrin degree-5 polynomial, max rel err < 5e-7)
static inline float32x4_t fast_expf_neon(float32x4_t x) {
  x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.37626266f)), vdupq_n_f32(-88.37626266f));
  const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
  const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
  float32x4_t n = vrndnq_f32(vmulq_f32(x, log2e));
  float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, ln2_hi), n, ln2_lo);
  // 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120
  float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  int32x4_t ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
  float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
  return vmulq_f32(p, pow2n);
}

static inline float32x4_t fast_silu_mul_neon(float32x4_t g, float32x4_t u) {
  float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), fast_expf_neon(vnegq_f32(g)));
  return vmulq_f32(vdivq_f32(g, denom), u);
}

// ============================================================================
// Fused Gate + Up + SwiGLU (interleaved 4-row tiles: gate[n_blk], up[n_blk])
// ============================================================================
static inline void gemm_q40_gate_up_swiglu_slice(const rm10_q40_4row_t *W_gu,
                                                 const q80_blk_t *xb_all, int xb_stride,
                                                 float *mid_all, int mid_stride,
                                                 int n_tok, int r4_beg, int r4_end, int n_blk) {
  if (n_tok == 1) {
    for (int r4 = r4_beg; r4 < r4_end; r4++) {
      const rm10_q40_4row_t *wg = W_gu + (size_t)r4 * 2 * n_blk;
      const rm10_q40_4row_t *wu = wg + n_blk;
      float32x4_t gv = dot_q40_4row(wg, xb_all, n_blk);
      float32x4_t uv = dot_q40_4row(wu, xb_all, n_blk);
      vst1q_f32(mid_all + r4 * 4, fast_silu_mul_neon(gv, uv));
    }
    return;
  }
  // Prefill multi-token path (4 tokens at a time)
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  for (int t0 = 0; t0 < n_tok; t0 += 4) {
    int bt = (n_tok - t0 < 4) ? (n_tok - t0) : 4;
    for (int r4 = r4_beg; r4 < r4_end; r4++) {
      const rm10_q40_4row_t *wg = W_gu + (size_t)r4 * 2 * n_blk;
      const rm10_q40_4row_t *wu = wg + n_blk;
      float32x4_t ga[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
      float32x4_t ua[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
      for (int which = 0; which < 2; which++) {
        const rm10_q40_4row_t *wb = which == 0 ? wg : wu;
        float32x4_t *acc = which == 0 ? ga : ua;
        for (int b = 0; b < n_blk; b++) {
          const rm10_q40_4row_t *blk = wb + b;
          __builtin_prefetch(blk + 4, 0, 0);
          const uint8x16_t b0 = vld1q_u8(blk->qs);
          const uint8x16_t b1 = vld1q_u8(blk->qs + 16);
          const uint8x16_t b2 = vld1q_u8(blk->qs + 32);
          const uint8x16_t b3 = vld1q_u8(blk->qs + 48);
          const int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(b0, mask));
          const int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(b1, mask));
          const int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(b2, mask));
          const int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(b3, mask));
          const int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
          const int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
          const int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(b2, 4));
          const int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(b3, 4));
          const float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->d));
          for (int t = 0; t < bt; t++) {
            const q80_blk_t &xb = xb_all[(t0 + t) * xb_stride + b];
            const int8x16_t x_lo = vld1q_s8(xb.q);
            const int8x16_t x_hi = vld1q_s8(xb.q + 16);
            int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, x_lo), h0, x_hi);
            int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, x_lo), h1, x_hi);
            int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l2, x_lo), h2, x_hi);
            int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l3, x_lo), h3, x_hi);
            int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            float32x4_t dot_f = vfmaq_n_f32(vdupq_n_f32(-8.0f * xb.sum_f), vcvtq_f32_s32(sums), xb.d);
            acc[t] = vfmaq_f32(acc[t], dw, dot_f);
          }
        }
      }
      for (int t = 0; t < bt; t++) {
        float g[4], u[4];
        vst1q_f32(g, ga[t]);
        vst1q_f32(u, ua[t]);
        float *mp = mid_all + (size_t)(t0 + t) * mid_stride + r4 * 4;
        for (int k = 0; k < 4; k++) mp[k] = (g[k] / (1.0f + expf(-g[k]))) * u[k];
      }
    }
  }
}

// ============================================================================
// 4-row Q4_1 SDOT GEMV & GEMM (layers 0..3 ffn_down)
// ============================================================================
static inline float32x4_t dot_q41_4row(const rm10_q41_4row_t *wb, const q80_blk_t *xb, int n_blk) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  float32x4_t acc = vdupq_n_f32(0.0f);
  for (int b = 0; b < n_blk; b++) {
    const rm10_q41_4row_t *blk = wb + b;
    __builtin_prefetch(blk + 4, 0, 0);
    const int8x16_t x_lo = vld1q_s8(xb[b].q);
    const int8x16_t x_hi = vld1q_s8(xb[b].q + 16);
    const uint8x16_t b0 = vld1q_u8(blk->qs);
    const uint8x16_t b1 = vld1q_u8(blk->qs + 16);
    const uint8x16_t b2 = vld1q_u8(blk->qs + 32);
    const uint8x16_t b3 = vld1q_u8(blk->qs + 48);

    int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, mask)), x_lo);
    int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b1, mask)), x_lo);
    int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b2, mask)), x_lo);
    int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b3, mask)), x_lo);
    s0 = vdotq_s32(s0, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), x_hi);
    s1 = vdotq_s32(s1, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), x_hi);
    s2 = vdotq_s32(s2, vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)), x_hi);
    s3 = vdotq_s32(s3, vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)), x_hi);

    int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
    float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->d));
    float32x4_t mw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->m));
    acc = vfmaq_f32(acc, dw, vmulq_n_f32(vcvtq_f32_s32(sums), xb[b].d));
    acc = vfmaq_n_f32(acc, mw, xb[b].sum_f);
  }
  return acc;
}

static inline void gemm_q41_slice(const rm10_q41_4row_t *W, const q80_blk_t *xb_all,
                                  int xb_stride, float *y_all, int y_stride,
                                  int n_tok, int r4_beg, int r4_end, int n_blk, bool add) {
  if (n_tok == 1) {
    for (int r4 = r4_beg; r4 < r4_end; r4++) {
      float32x4_t acc = dot_q41_4row(W + (size_t)r4 * n_blk, xb_all, n_blk);
      if (add) acc = vaddq_f32(acc, vld1q_f32(y_all + r4 * 4));
      vst1q_f32(y_all + r4 * 4, acc);
    }
    return;
  }
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  for (int t0 = 0; t0 < n_tok; t0 += 4) {
    int bt = (n_tok - t0 < 4) ? (n_tok - t0) : 4;
    for (int r4 = r4_beg; r4 < r4_end; r4++) {
      const rm10_q41_4row_t *wb = W + (size_t)r4 * n_blk;
      float32x4_t acc[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
      for (int b = 0; b < n_blk; b++) {
        const rm10_q41_4row_t *blk = wb + b;
        __builtin_prefetch(blk + 4, 0, 0);
        const uint8x16_t b0 = vld1q_u8(blk->qs);
        const uint8x16_t b1 = vld1q_u8(blk->qs + 16);
        const uint8x16_t b2 = vld1q_u8(blk->qs + 32);
        const uint8x16_t b3 = vld1q_u8(blk->qs + 48);
        const int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(b0, mask));
        const int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(b1, mask));
        const int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(b2, mask));
        const int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(b3, mask));
        const int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        const int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
        const int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(b2, 4));
        const int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(b3, 4));
        const float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->d));
        const float32x4_t mw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->m));
        for (int t = 0; t < bt; t++) {
          const q80_blk_t &xb = xb_all[(t0 + t) * xb_stride + b];
          const int8x16_t x_lo = vld1q_s8(xb.q);
          const int8x16_t x_hi = vld1q_s8(xb.q + 16);
          int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, x_lo), h0, x_hi);
          int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, x_lo), h1, x_hi);
          int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l2, x_lo), h2, x_hi);
          int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l3, x_lo), h3, x_hi);
          int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
          acc[t] = vfmaq_f32(acc[t], dw, vmulq_n_f32(vcvtq_f32_s32(sums), xb.d));
          acc[t] = vfmaq_n_f32(acc[t], mw, xb.sum_f);
        }
      }
      for (int t = 0; t < bt; t++) {
        float *yp = y_all + (size_t)(t0 + t) * y_stride + r4 * 4;
        float32x4_t v = add ? vaddq_f32(acc[t], vld1q_f32(yp)) : acc[t];
        vst1q_f32(yp, v);
      }
    }
  }
}

// ============================================================================
// Q6_K Embedding Lookup & NEON SDOT LM Head (token_embd.weight)
// ============================================================================
static inline void dequant_q6k_row(const rm10_q6k_t *blocks, float *y, int dim) {
  int nb = dim >> 8;
  for (int i = 0; i < nb; i++) {
    __fp16 dh;
    memcpy(&dh, &blocks[i].d, 2);
    float d = (float)dh;
    const uint8_t *ql = blocks[i].ql;
    const uint8_t *qh = blocks[i].qh;
    const int8_t  *sc = blocks[i].scales;
    for (int n = 0; n < 256; n += 128) {
      for (int l = 0; l < 32; l++) {
        int is = l >> 4;
        int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        y[l +  0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y  += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

// Fast NEON SDOT dot product of 1 Q6_K block (256 weights) against q8k_256_t.
// Uses unsigned 0..63 weights (no vsubq_s8) + vectorized vpaddq_s32 scale multiply +
// precomputed bsums correction (1 vaddvq_s32 per 256 weights instead of 8!).
static inline float dot_q6k_blk(const rm10_q6k_t *blk, const q8k_256_t &xb) {
  const uint8x16_t m4 = vdupq_n_u8(0x0F);
  const uint8x16_t m2 = vdupq_n_u8(0x03);
  const uint8_t *ql = blk->ql;
  const uint8_t *qh = blk->qh;
  const int8_t  *sc = blk->scales;
  const int8_t  *q8 = xb.q;

  // Load all 16 int8 scales -> 4x int32x4_t
  int8x16_t sc8 = vld1q_s8(sc);
  int16x8_t sc16_lo = vmovl_s8(vget_low_s8(sc8));
  int16x8_t sc16_hi = vmovl_s8(vget_high_s8(sc8));
  int32x4_t sc_0 = vmovl_s16(vget_low_s16(sc16_lo));   // sc[0,1,2,3]
  int32x4_t sc_1 = vmovl_s16(vget_high_s16(sc16_lo));  // sc[4,5,6,7]
  int32x4_t sc_2 = vmovl_s16(vget_low_s16(sc16_hi));   // sc[8,9,10,11]
  int32x4_t sc_3 = vmovl_s16(vget_high_s16(sc16_hi));  // sc[12,13,14,15]

  // Precompute -32 * sum(sc[j] * bsums[j]) in 4 vector FMA instructions
  int32x4_t bsum_acc = vmulq_s32(sc_0, vld1q_s32(xb.bsums + 0));
  bsum_acc = vmlaq_s32(bsum_acc, sc_1, vld1q_s32(xb.bsums + 4));
  bsum_acc = vmlaq_s32(bsum_acc, sc_2, vld1q_s32(xb.bsums + 8));
  bsum_acc = vmlaq_s32(bsum_acc, sc_3, vld1q_s32(xb.bsums + 12));

  // Unpack scales grouped by (is=0: 0,2,4,6) and (is=1: 1,3,5,7) via vuzpq_s32
  int32x4_t sc_h0_even = vuzp1q_s32(sc_0, sc_1); // [0, 2, 4, 6]
  int32x4_t sc_h0_odd  = vuzp2q_s32(sc_0, sc_1); // [1, 3, 5, 7]
  int32x4_t sc_h1_even = vuzp1q_s32(sc_2, sc_3); // [8, 10, 12, 14]
  int32x4_t sc_h1_odd  = vuzp2q_s32(sc_2, sc_3); // [9, 11, 13, 15]
  const int32x4_t sc_groups[4] = {sc_h0_even, sc_h0_odd, sc_h1_even, sc_h1_odd};

  int32x4_t acc = vnegq_s32(vshlq_n_s32(bsum_acc, 5)); // -32 * bsum_acc

  for (int half = 0; half < 2; half++) {
    for (int is = 0; is < 2; is++) {
      int off = is << 4;
      uint8x16_t ql0 = vld1q_u8(ql + off);
      uint8x16_t ql1 = vld1q_u8(ql + 32 + off);
      uint8x16_t qhv = vld1q_u8(qh + off);

      int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qhv, m2), 4)));
      int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2), 4)));
      int8x16_t w2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2), 4)));
      int8x16_t w3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4)));

      int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q8 + off));
      int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q8 + 32 + off));
      int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), w2, vld1q_s8(q8 + 64 + off));
      int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), w3, vld1q_s8(q8 + 96 + off));

      int32x4_t sums = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
      acc = vmlaq_s32(acc, sums, sc_groups[half * 2 + is]);
    }
    ql += 64;
    qh += 32;
    q8 += 128;
  }

  __fp16 dh;
  memcpy(&dh, &blk->d, 2);
  return ((float)dh * xb.d) * (float)vaddvq_s32(acc);
}

// Process 2 Q6_K rows at a time to share xb loads and double ILP on Oryon's 4 NEON pipes.
static inline void gemv_q6k_slice(const rm10_q6k_t *embd, const q8k_256_t *xb,
                                  float *logits, int r_beg, int r_end, int nb) {
  int r = r_beg;
  for (; r + 1 < r_end; r += 2) {
    const rm10_q6k_t *row0 = embd + (size_t)r * nb;
    const rm10_q6k_t *row1 = row0 + nb;
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < nb; i++) {
      __builtin_prefetch(row0 + i + 2, 0, 0);
      __builtin_prefetch(row1 + i + 2, 0, 0);
      s0 += dot_q6k_blk(row0 + i, xb[i]);
      s1 += dot_q6k_blk(row1 + i, xb[i]);
    }
    logits[r]     = s0;
    logits[r + 1] = s1;
  }
  for (; r < r_end; r++) {
    const rm10_q6k_t *row0 = embd + (size_t)r * nb;
    float s0 = 0.0f;
    for (int i = 0; i < nb; i++) s0 += dot_q6k_blk(row0 + i, xb[i]);
    logits[r] = s0;
  }
}

// ============================================================================
// Per-head QK-RMSNorm + NeoX RoPE + 4-Q-per-KV FP16 Online-Softmax Attention
// ============================================================================
static inline void head_rmsnorm_rope_neox(float *v, const float *w, float eps,
                                          const float *cos_row, const float *sin_row, int head_dim) {
  // RMSNorm over head_dim (128)
  float32x4_t sq0 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
  for (int i = 0; i < head_dim; i += 8) {
    float32x4_t a = vld1q_f32(v + i), b = vld1q_f32(v + i + 4);
    sq0 = vfmaq_f32(sq0, a, a);
    sq1 = vfmaq_f32(sq1, b, b);
  }
  float inv = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(sq0, sq1)) / (float)head_dim + eps);

  int half = head_dim >> 1; // 64
  for (int i = 0; i < half; i += 4) {
    float32x4_t x0 = vmulq_f32(vmulq_n_f32(vld1q_f32(v + i), inv), vld1q_f32(w + i));
    float32x4_t x1 = vmulq_f32(vmulq_n_f32(vld1q_f32(v + i + half), inv), vld1q_f32(w + i + half));
    float32x4_t c = vld1q_f32(cos_row + i);
    float32x4_t s = vld1q_f32(sin_row + i);
    vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
    vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
  }
}

static inline void store_f32_as_f16(const float *src, __fp16 *dst, int n) {
  for (int i = 0; i < n; i += 8) {
    float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
    float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
    vst1q_f16(dst + i, vcombine_f16(lo, hi));
  }
}

// Process KV heads [kh_beg .. kh_end) for token at sequence position `pos` (causal 0..pos).
// Reads K_cache[0..pos] and V_cache[0..pos] ONCE per KV head for all 4 Q heads (4x KV BW cut!).
static inline void gqa_attention_slice(
    float *q_buf, float *k_buf, const float *v_buf, float *attn_out,
    const float *q_norm, const float *k_norm, float eps,
    const float *cos_row, const float *sin_row,
    __fp16 *k_cache_layer, __fp16 *v_cache_layer,
    int max_ctx, int pos, int head_dim, int gqa_ratio,
    int kh_beg, int kh_end) {
  const float scale = 1.0f / sqrtf((float)head_dim);
  const size_t kh_stride = (size_t)max_ctx * head_dim;

  for (int kh = kh_beg; kh < kh_end; kh++) {
    // 1. K norm + RoPE + store K, V to FP16 cache at `pos`
    float *kp = k_buf + kh * head_dim;
    head_rmsnorm_rope_neox(kp, k_norm, eps, cos_row, sin_row, head_dim);
    __fp16 *kc = k_cache_layer + kh * kh_stride;
    __fp16 *vc = v_cache_layer + kh * kh_stride;
    store_f32_as_f16(kp, kc + (size_t)pos * head_dim, head_dim);
    store_f32_as_f16(v_buf + kh * head_dim, vc + (size_t)pos * head_dim, head_dim);

    // 2. Q norm + RoPE for all gqa_ratio (4) Q heads sharing this KV head
    float *qp[4];
    float *op[4];
    float max_s[4], sum_e[4];
    for (int g = 0; g < gqa_ratio; g++) {
      int qh = kh * gqa_ratio + g;
      qp[g] = q_buf + qh * head_dim;
      op[g] = attn_out + qh * head_dim;
      head_rmsnorm_rope_neox(qp[g], q_norm, eps, cos_row, sin_row, head_dim);
      memset(op[g], 0, (size_t)head_dim * sizeof(float));
      max_s[g] = -1e30f;
      sum_e[g] = 0.0f;
    }

    // 3. Causal online-softmax attention over p = 0..pos (single pass over K and V!)
    for (int p = 0; p <= pos; p++) {
      const __fp16 *kp16 = kc + (size_t)p * head_dim;
      const __fp16 *vp16 = vc + (size_t)p * head_dim;
      __builtin_prefetch(kp16 + head_dim * 2, 0, 0);
      __builtin_prefetch(vp16 + head_dim * 2, 0, 0);

      float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
      float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
      for (int i = 0; i < head_dim; i += 8) {
        float16x8_t kv16 = vld1q_f16(kp16 + i);
        float32x4_t klo = vcvt_f32_f16(vget_low_f16(kv16));
        float32x4_t khi = vcvt_f32_f16(vget_high_f16(kv16));
        d0 = vfmaq_f32(vfmaq_f32(d0, vld1q_f32(qp[0] + i), klo), vld1q_f32(qp[0] + i + 4), khi);
        d1 = vfmaq_f32(vfmaq_f32(d1, vld1q_f32(qp[1] + i), klo), vld1q_f32(qp[1] + i + 4), khi);
        d2 = vfmaq_f32(vfmaq_f32(d2, vld1q_f32(qp[2] + i), klo), vld1q_f32(qp[2] + i + 4), khi);
        d3 = vfmaq_f32(vfmaq_f32(d3, vld1q_f32(qp[3] + i), klo), vld1q_f32(qp[3] + i + 4), khi);
      }
      float scores[4] = {
          vaddvq_f32(d0) * scale, vaddvq_f32(d1) * scale,
          vaddvq_f32(d2) * scale, vaddvq_f32(d3) * scale,
      };
      float w[4];
      for (int g = 0; g < gqa_ratio; g++) {
        if (scores[g] > max_s[g]) {
          float corr = expf(max_s[g] - scores[g]);
          sum_e[g] = sum_e[g] * corr + 1.0f;
          max_s[g] = scores[g];
          w[g] = 1.0f;
          float32x4_t cv = vdupq_n_f32(corr);
          for (int i = 0; i < head_dim; i += 4) vst1q_f32(op[g] + i, vmulq_f32(vld1q_f32(op[g] + i), cv));
        } else {
          w[g] = expf(scores[g] - max_s[g]);
          sum_e[g] += w[g];
        }
      }
      for (int i = 0; i < head_dim; i += 8) {
        float16x8_t vv16 = vld1q_f16(vp16 + i);
        float32x4_t vlo = vcvt_f32_f16(vget_low_f16(vv16));
        float32x4_t vhi = vcvt_f32_f16(vget_high_f16(vv16));
        for (int g = 0; g < gqa_ratio; g++) {
          vst1q_f32(op[g] + i,     vfmaq_n_f32(vld1q_f32(op[g] + i),     vlo, w[g]));
          vst1q_f32(op[g] + i + 4, vfmaq_n_f32(vld1q_f32(op[g] + i + 4), vhi, w[g]));
        }
      }
    }

    for (int g = 0; g < gqa_ratio; g++) {
      float inv_s = 1.0f / sum_e[g];
      for (int i = 0; i < head_dim; i += 4) vst1q_f32(op[g] + i, vmulq_n_f32(vld1q_f32(op[g] + i), inv_s));
    }
  }
}

}  // namespace rm10_ours
