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

// Packed pair of Q8_0 activation blocks (2 tokens x 32 cols) for Armv8.6 i8mm vmmlaq_s32.
struct alignas(64) q80_pair_t {
  int8_t q[4][16];  // 4 K-chunks of 8 cols: [tok0(8B), tok1(8B)]
  float  d0, d1;
  float  s0, s1;    // sum_f for tok0, tok1
};

static inline void pack_q80_pair(const q80_blk_t *a, const q80_blk_t *b, q80_pair_t *out, int n_blk) {
  for (int k = 0; k < n_blk; k++) {
    int8x16_t a0 = vld1q_s8(a[k].q), a1 = vld1q_s8(a[k].q + 16);
    int8x16_t b0 = vld1q_s8(b[k].q), b1 = vld1q_s8(b[k].q + 16);
    vst1q_s8(out[k].q[0], vcombine_s8(vget_low_s8(a0),  vget_low_s8(b0)));
    vst1q_s8(out[k].q[1], vcombine_s8(vget_high_s8(a0), vget_high_s8(b0)));
    vst1q_s8(out[k].q[2], vcombine_s8(vget_low_s8(a1),  vget_low_s8(b1)));
    vst1q_s8(out[k].q[3], vcombine_s8(vget_high_s8(a1), vget_high_s8(b1)));
    out[k].d0 = a[k].d;
    out[k].d1 = b[k].d;
    out[k].s0 = a[k].sum_f;
    out[k].s1 = b[k].sum_f;
  }
}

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
// Core 4-row Q4_0 SDOT dot product (2-block unrolled with dual accumulators)
// ============================================================================
static inline float32x4_t dot_q40_4row(const rm10_q40_4row_t *wb, const q80_blk_t *xb, int n_blk) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  int b = 0;
  for (; b + 1 < n_blk; b += 2) {
    const rm10_q40_4row_t *blk0 = wb + b;
    const rm10_q40_4row_t *blk1 = wb + b + 1;

    const int8x16_t x0_lo = vld1q_s8(xb[b].q);
    const int8x16_t x0_hi = vld1q_s8(xb[b].q + 16);
    const uint8x16_t a0 = vld1q_u8(blk0->qs);
    const uint8x16_t a1 = vld1q_u8(blk0->qs + 16);
    const uint8x16_t a2 = vld1q_u8(blk0->qs + 32);
    const uint8x16_t a3 = vld1q_u8(blk0->qs + 48);

    int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a0, mask)), x0_lo);
    int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a1, mask)), x0_lo);
    int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a2, mask)), x0_lo);
    int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a3, mask)), x0_lo);
    s0 = vdotq_s32(s0, vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)), x0_hi);
    s1 = vdotq_s32(s1, vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)), x0_hi);
    s2 = vdotq_s32(s2, vreinterpretq_s8_u8(vshrq_n_u8(a2, 4)), x0_hi);
    s3 = vdotq_s32(s3, vreinterpretq_s8_u8(vshrq_n_u8(a3, 4)), x0_hi);

    const int8x16_t x1_lo = vld1q_s8(xb[b + 1].q);
    const int8x16_t x1_hi = vld1q_s8(xb[b + 1].q + 16);
    const uint8x16_t c0 = vld1q_u8(blk1->qs);
    const uint8x16_t c1 = vld1q_u8(blk1->qs + 16);
    const uint8x16_t c2 = vld1q_u8(blk1->qs + 32);
    const uint8x16_t c3 = vld1q_u8(blk1->qs + 48);

    int32x4_t sums0 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
    float32x4_t dw0 = vcvt_f32_f16(vld1_f16((const __fp16 *)blk0->d));
    acc0 = vfmaq_f32(acc0, dw0, vfmaq_n_f32(vdupq_n_f32(-8.0f * xb[b].sum_f), vcvtq_f32_s32(sums0), xb[b].d));

    int32x4_t t0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(c0, mask)), x1_lo);
    int32x4_t t1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(c1, mask)), x1_lo);
    int32x4_t t2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(c2, mask)), x1_lo);
    int32x4_t t3 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(c3, mask)), x1_lo);
    t0 = vdotq_s32(t0, vreinterpretq_s8_u8(vshrq_n_u8(c0, 4)), x1_hi);
    t1 = vdotq_s32(t1, vreinterpretq_s8_u8(vshrq_n_u8(c1, 4)), x1_hi);
    t2 = vdotq_s32(t2, vreinterpretq_s8_u8(vshrq_n_u8(c2, 4)), x1_hi);
    t3 = vdotq_s32(t3, vreinterpretq_s8_u8(vshrq_n_u8(c3, 4)), x1_hi);

    int32x4_t sums1 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
    float32x4_t dw1 = vcvt_f32_f16(vld1_f16((const __fp16 *)blk1->d));
    acc1 = vfmaq_f32(acc1, dw1, vfmaq_n_f32(vdupq_n_f32(-8.0f * xb[b + 1].sum_f), vcvtq_f32_s32(sums1), xb[b + 1].d));
  }
  float32x4_t acc = vaddq_f32(acc0, acc1);
  for (; b < n_blk; b++) {
    const rm10_q40_4row_t *blk = wb + b;
    const int8x16_t x_lo = vld1q_s8(xb[b].q);
    const int8x16_t x_hi = vld1q_s8(xb[b].q + 16);
    const uint8x16_t b0 = vld1q_u8(blk->qs);
    const uint8x16_t b1 = vld1q_u8(blk->qs + 16);
    const uint8x16_t b2 = vld1q_u8(blk->qs + 32);
    const uint8x16_t b3 = vld1q_u8(blk->qs + 48);
    int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, mask)), x_lo), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), x_hi);
    int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b1, mask)), x_lo), vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), x_hi);
    int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b2, mask)), x_lo), vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)), x_hi);
    int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b3, mask)), x_lo), vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)), x_hi);
    int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
    float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)blk->d));
    acc = vfmaq_f32(acc, dw, vfmaq_n_f32(vdupq_n_f32(-8.0f * xb[b].sum_f), vcvtq_f32_s32(sums), xb[b].d));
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

// Helper macro: one i8mm pair step on 4 weight rows x 2 tokens (Q4_0)
#define RM10_I8MM_Q40_PAIR(ACC0, ACC1, XP) do {                                   \
  const int8x16_t x0 = vld1q_s8((XP).q[0]);                                       \
  const int8x16_t x1 = vld1q_s8((XP).q[1]);                                       \
  const int8x16_t x2 = vld1q_s8((XP).q[2]);                                       \
  const int8x16_t x3 = vld1q_s8((XP).q[3]);                                       \
  int32x4_t s01 = vmmlaq_s32(vdupq_n_s32(0), w01_0, x0);                          \
  int32x4_t s23 = vmmlaq_s32(vdupq_n_s32(0), w23_0, x0);                          \
  s01 = vmmlaq_s32(s01, w01_1, x1);                                               \
  s23 = vmmlaq_s32(s23, w23_1, x1);                                               \
  s01 = vmmlaq_s32(s01, w01_2, x2);                                               \
  s23 = vmmlaq_s32(s23, w23_2, x2);                                               \
  s01 = vmmlaq_s32(s01, w01_3, x3);                                               \
  s23 = vmmlaq_s32(s23, w23_3, x3);                                               \
  int32x4_t sum0 = vuzp1q_s32(s01, s23);                                          \
  int32x4_t sum1 = vuzp2q_s32(s01, s23);                                          \
  (ACC0) = vfmaq_f32((ACC0), dw, vfmaq_n_f32(vdupq_n_f32(-8.0f * (XP).s0), vcvtq_f32_s32(sum0), (XP).d0)); \
  (ACC1) = vfmaq_f32((ACC1), dw, vfmaq_n_f32(vdupq_n_f32(-8.0f * (XP).s1), vcvtq_f32_s32(sum1), (XP).d1)); \
} while (0)

#define RM10_I8MM_Q41_PAIR(ACC0, ACC1, XP) do {                                   \
  const int8x16_t x0 = vld1q_s8((XP).q[0]);                                       \
  const int8x16_t x1 = vld1q_s8((XP).q[1]);                                       \
  const int8x16_t x2 = vld1q_s8((XP).q[2]);                                       \
  const int8x16_t x3 = vld1q_s8((XP).q[3]);                                       \
  int32x4_t s01 = vmmlaq_s32(vdupq_n_s32(0), w01_0, x0);                          \
  int32x4_t s23 = vmmlaq_s32(vdupq_n_s32(0), w23_0, x0);                          \
  s01 = vmmlaq_s32(s01, w01_1, x1);                                               \
  s23 = vmmlaq_s32(s23, w23_1, x1);                                               \
  s01 = vmmlaq_s32(s01, w01_2, x2);                                               \
  s23 = vmmlaq_s32(s23, w23_2, x2);                                               \
  s01 = vmmlaq_s32(s01, w01_3, x3);                                               \
  s23 = vmmlaq_s32(s23, w23_3, x3);                                               \
  int32x4_t sum0 = vuzp1q_s32(s01, s23);                                          \
  int32x4_t sum1 = vuzp2q_s32(s01, s23);                                          \
  (ACC0) = vfmaq_f32((ACC0), dw, vmulq_n_f32(vcvtq_f32_s32(sum0), (XP).d0));      \
  (ACC0) = vfmaq_n_f32((ACC0), mw, (XP).s0);                                      \
  (ACC1) = vfmaq_f32((ACC1), dw, vmulq_n_f32(vcvtq_f32_s32(sum1), (XP).d1));      \
  (ACC1) = vfmaq_n_f32((ACC1), mw, (XP).s1);                                      \
} while (0)

#define RM10_UNPACK_Q4_I8MM(BLK)                                                  \
  const uint8x16_t b0 = vld1q_u8((BLK)->qs);                                      \
  const uint8x16_t b1 = vld1q_u8((BLK)->qs + 16);                                 \
  const uint8x16_t b2 = vld1q_u8((BLK)->qs + 32);                                 \
  const uint8x16_t b3 = vld1q_u8((BLK)->qs + 48);                                 \
  const int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(b0, mask));                   \
  const int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(b1, mask));                   \
  const int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(b2, mask));                   \
  const int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(b3, mask));                   \
  const int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));                    \
  const int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));                    \
  const int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(b2, 4));                    \
  const int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(b3, 4));                    \
  const int8x16_t w01_0 = vcombine_s8(vget_low_s8(l0),  vget_low_s8(l1));         \
  const int8x16_t w01_1 = vcombine_s8(vget_high_s8(l0), vget_high_s8(l1));        \
  const int8x16_t w01_2 = vcombine_s8(vget_low_s8(h0),  vget_low_s8(h1));         \
  const int8x16_t w01_3 = vcombine_s8(vget_high_s8(h0), vget_high_s8(h1));        \
  const int8x16_t w23_0 = vcombine_s8(vget_low_s8(l2),  vget_low_s8(l3));         \
  const int8x16_t w23_1 = vcombine_s8(vget_high_s8(l2), vget_high_s8(l3));        \
  const int8x16_t w23_2 = vcombine_s8(vget_low_s8(h2),  vget_low_s8(h3));         \
  const int8x16_t w23_3 = vcombine_s8(vget_high_s8(h2), vget_high_s8(h3));        \
  const float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16 *)(BLK)->d))

// Pack up to 4 token pairs (8 tokens) contiguously per block: out[b*4 + p] for p in 0..3.
static inline void pack_q80_group4(const q80_blk_t *xb_all, int xb_stride, int t_base,
                                   int n_tok, q80_pair_t *out, int n_blk) {
  const int n_rem = n_tok - t_base;
  const int np = (n_rem >= 8) ? 4 : ((n_rem + 1) >> 1);
  for (int b = 0; b < n_blk; b++) {
    q80_pair_t *dst = out + (size_t)b * 4;
    for (int p = 0; p < np; p++) {
      int t0 = t_base + p * 2;
      int t1 = (t0 + 1 < n_tok) ? (t0 + 1) : t0;
      const q80_blk_t &a = xb_all[(size_t)t0 * xb_stride + b];
      const q80_blk_t &c = xb_all[(size_t)t1 * xb_stride + b];
      int8x16_t a0 = vld1q_s8(a.q), a1 = vld1q_s8(a.q + 16);
      int8x16_t c0 = vld1q_s8(c.q), c1 = vld1q_s8(c.q + 16);
      vst1q_s8(dst[p].q[0], vcombine_s8(vget_low_s8(a0),  vget_low_s8(c0)));
      vst1q_s8(dst[p].q[1], vcombine_s8(vget_high_s8(a0), vget_high_s8(c0)));
      vst1q_s8(dst[p].q[2], vcombine_s8(vget_low_s8(a1),  vget_low_s8(c1)));
      vst1q_s8(dst[p].q[3], vcombine_s8(vget_high_s8(a1), vget_high_s8(c1)));
      dst[p].d0 = a.d;
      dst[p].d1 = c.d;
      dst[p].s0 = a.sum_f;
      dst[p].s1 = c.sum_f;
    }
  }
}

// Armv8.6 i8mm (vmmlaq_s32) multi-token Q4_0 GEMM slice (4 rows x 8 tokens, r4-outer L1-resident W,
// zero register spills, contiguous [pg][b][0..3] xpair stream).
static inline void gemm_q40_i8mm_slice(const rm10_q40_4row_t *W, const q80_pair_t *xpair,
                                       float *y_all, int y_stride,
                                       int n_tok, int r4_beg, int r4_end, int n_blk, bool add) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int n_groups = (n_tok + 7) >> 3;
  for (int r4 = r4_beg; r4 < r4_end; r4++) {
    const rm10_q40_4row_t *wb = W + (size_t)r4 * n_blk;
    for (int g = 0; g < n_groups; g++) {
      const int t_base = g * 8;
      const int bt = (n_tok - t_base < 8) ? (n_tok - t_base) : 8;
      const q80_pair_t *xg = xpair + (size_t)g * n_blk * 4;
      float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
      float32x4_t a4 = vdupq_n_f32(0), a5 = vdupq_n_f32(0), a6 = vdupq_n_f32(0), a7 = vdupq_n_f32(0);
      if (bt == 8) {
        for (int b = 0; b < n_blk; b++) {
          RM10_UNPACK_Q4_I8MM(wb + b);
          const q80_pair_t *xp = xg + (size_t)b * 4;
          RM10_I8MM_Q40_PAIR(a0, a1, xp[0]);
          RM10_I8MM_Q40_PAIR(a2, a3, xp[1]);
          RM10_I8MM_Q40_PAIR(a4, a5, xp[2]);
          RM10_I8MM_Q40_PAIR(a6, a7, xp[3]);
        }
      } else {
        const int np = (bt + 1) >> 1;
        for (int b = 0; b < n_blk; b++) {
          RM10_UNPACK_Q4_I8MM(wb + b);
          const q80_pair_t *xp = xg + (size_t)b * 4;
          if (np >= 1) RM10_I8MM_Q40_PAIR(a0, a1, xp[0]);
          if (np >= 2) RM10_I8MM_Q40_PAIR(a2, a3, xp[1]);
          if (np >= 3) RM10_I8MM_Q40_PAIR(a4, a5, xp[2]);
          if (np >= 4) RM10_I8MM_Q40_PAIR(a6, a7, xp[3]);
        }
      }
      float32x4_t outv[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
      for (int t = 0; t < bt; t++) {
        float *yp = y_all + (size_t)(t_base + t) * y_stride + r4 * 4;
        float32x4_t v = add ? vaddq_f32(outv[t], vld1q_f32(yp)) : outv[t];
        vst1q_f32(yp, v);
      }
    }
  }
}

// Multi-token (up to 4 tokens simultaneously) Q4_0 SDOT GEMM slice (fallback)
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
// Fused Gate + Up + SwiGLU + direct-to-Q8_0 quantization (B=1 decode!)
// Processes multiples of 8 r4-tiles (= 32 outputs = 1 exact q80_blk_t), never
// writing or re-reading ffn_mid in memory.
// ============================================================================
static inline void gemv_q40_gate_up_swiglu_q80_slice(const rm10_q40_4row_t *W_gu,
                                                     const q80_blk_t *xb,
                                                     q80_blk_t *xb_ff_out,
                                                     int r4_beg, int r4_end, int n_blk) {
  float tmp[32];
  for (int r4 = r4_beg; r4 < r4_end; r4 += 8) {
    for (int k = 0; k < 8; k++) {
      const rm10_q40_4row_t *wg = W_gu + (size_t)(r4 + k) * 2 * n_blk;
      const rm10_q40_4row_t *wu = wg + n_blk;
      float32x4_t gv = dot_q40_4row(wg, xb, n_blk);
      float32x4_t uv = dot_q40_4row(wu, xb, n_blk);
      vst1q_f32(tmp + k * 4, fast_silu_mul_neon(gv, uv));
    }
    quantize_blk32_q80(tmp, xb_ff_out[r4 >> 3]);
  }
}

// Armv8.6 i8mm Fused Gate + Up + SwiGLU (zero spills, contiguous [pg][b][0..3] xpair).
static inline void gemm_q40_gate_up_swiglu_i8mm_slice(const rm10_q40_4row_t *W_gu,
                                                      const q80_pair_t *xpair,
                                                      float *mid_all, int mid_stride,
                                                      int n_tok, int r4_beg, int r4_end, int n_blk) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int n_groups = (n_tok + 7) >> 3;
  for (int r4 = r4_beg; r4 < r4_end; r4++) {
    const rm10_q40_4row_t *wg = W_gu + (size_t)r4 * 2 * n_blk;
    const rm10_q40_4row_t *wu = wg + n_blk;
    for (int g = 0; g < n_groups; g++) {
      const int t_base = g * 8;
      const int bt = (n_tok - t_base < 8) ? (n_tok - t_base) : 8;
      const q80_pair_t *xg = xpair + (size_t)g * n_blk * 4;
      float32x4_t g0 = vdupq_n_f32(0), g1 = vdupq_n_f32(0), g2 = vdupq_n_f32(0), g3 = vdupq_n_f32(0);
      float32x4_t g4 = vdupq_n_f32(0), g5 = vdupq_n_f32(0), g6 = vdupq_n_f32(0), g7 = vdupq_n_f32(0);
      float32x4_t u0 = vdupq_n_f32(0), u1 = vdupq_n_f32(0), u2 = vdupq_n_f32(0), u3 = vdupq_n_f32(0);
      float32x4_t u4 = vdupq_n_f32(0), u5 = vdupq_n_f32(0), u6 = vdupq_n_f32(0), u7 = vdupq_n_f32(0);
      if (bt == 8) {
        for (int b = 0; b < n_blk; b++) {
          RM10_UNPACK_Q4_I8MM(wg + b);
          const q80_pair_t *xp = xg + (size_t)b * 4;
          RM10_I8MM_Q40_PAIR(g0, g1, xp[0]);
          RM10_I8MM_Q40_PAIR(g2, g3, xp[1]);
          RM10_I8MM_Q40_PAIR(g4, g5, xp[2]);
          RM10_I8MM_Q40_PAIR(g6, g7, xp[3]);
        }
        for (int b = 0; b < n_blk; b++) {
          RM10_UNPACK_Q4_I8MM(wu + b);
          const q80_pair_t *xp = xg + (size_t)b * 4;
          RM10_I8MM_Q40_PAIR(u0, u1, xp[0]);
          RM10_I8MM_Q40_PAIR(u2, u3, xp[1]);
          RM10_I8MM_Q40_PAIR(u4, u5, xp[2]);
          RM10_I8MM_Q40_PAIR(u6, u7, xp[3]);
        }
      } else {
        const int np = (bt + 1) >> 1;
        for (int b = 0; b < n_blk; b++) {
          RM10_UNPACK_Q4_I8MM(wg + b);
          const q80_pair_t *xp = xg + (size_t)b * 4;
          if (np >= 1) RM10_I8MM_Q40_PAIR(g0, g1, xp[0]);
          if (np >= 2) RM10_I8MM_Q40_PAIR(g2, g3, xp[1]);
          if (np >= 3) RM10_I8MM_Q40_PAIR(g4, g5, xp[2]);
          if (np >= 4) RM10_I8MM_Q40_PAIR(g6, g7, xp[3]);
        }
        for (int b = 0; b < n_blk; b++) {
          RM10_UNPACK_Q4_I8MM(wu + b);
          const q80_pair_t *xp = xg + (size_t)b * 4;
          if (np >= 1) RM10_I8MM_Q40_PAIR(u0, u1, xp[0]);
          if (np >= 2) RM10_I8MM_Q40_PAIR(u2, u3, xp[1]);
          if (np >= 3) RM10_I8MM_Q40_PAIR(u4, u5, xp[2]);
          if (np >= 4) RM10_I8MM_Q40_PAIR(u6, u7, xp[3]);
        }
      }
      float32x4_t gv[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
      float32x4_t uv[8] = {u0, u1, u2, u3, u4, u5, u6, u7};
      for (int t = 0; t < bt; t++) {
        vst1q_f32(mid_all + (size_t)(t_base + t) * mid_stride + r4 * 4, fast_silu_mul_neon(gv[t], uv[t]));
      }
    }
  }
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

// Armv8.6 i8mm Q4_1 GEMM slice (layers 0..3 ffn_down, zero spills, contiguous [pg][b][0..3] xpair).
static inline void gemm_q41_i8mm_slice(const rm10_q41_4row_t *W, const q80_pair_t *xpair,
                                       float *y_all, int y_stride,
                                       int n_tok, int r4_beg, int r4_end, int n_blk, bool add) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int n_groups = (n_tok + 7) >> 3;
  for (int r4 = r4_beg; r4 < r4_end; r4++) {
    const rm10_q41_4row_t *wb = W + (size_t)r4 * n_blk;
    for (int g = 0; g < n_groups; g++) {
      const int t_base = g * 8;
      const int bt = (n_tok - t_base < 8) ? (n_tok - t_base) : 8;
      const q80_pair_t *xg = xpair + (size_t)g * n_blk * 4;
      float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
      float32x4_t a4 = vdupq_n_f32(0), a5 = vdupq_n_f32(0), a6 = vdupq_n_f32(0), a7 = vdupq_n_f32(0);
      if (bt == 8) {
        for (int b = 0; b < n_blk; b++) {
          RM10_UNPACK_Q4_I8MM(wb + b);
          const float32x4_t mw = vcvt_f32_f16(vld1_f16((const __fp16 *)(wb + b)->m));
          const q80_pair_t *xp = xg + (size_t)b * 4;
          RM10_I8MM_Q41_PAIR(a0, a1, xp[0]);
          RM10_I8MM_Q41_PAIR(a2, a3, xp[1]);
          RM10_I8MM_Q41_PAIR(a4, a5, xp[2]);
          RM10_I8MM_Q41_PAIR(a6, a7, xp[3]);
        }
      } else {
        const int np = (bt + 1) >> 1;
        for (int b = 0; b < n_blk; b++) {
          RM10_UNPACK_Q4_I8MM(wb + b);
          const float32x4_t mw = vcvt_f32_f16(vld1_f16((const __fp16 *)(wb + b)->m));
          const q80_pair_t *xp = xg + (size_t)b * 4;
          if (np >= 1) RM10_I8MM_Q41_PAIR(a0, a1, xp[0]);
          if (np >= 2) RM10_I8MM_Q41_PAIR(a2, a3, xp[1]);
          if (np >= 3) RM10_I8MM_Q41_PAIR(a4, a5, xp[2]);
          if (np >= 4) RM10_I8MM_Q41_PAIR(a6, a7, xp[3]);
        }
      }
      float32x4_t outv[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
      for (int t = 0; t < bt; t++) {
        float *yp = y_all + (size_t)(t_base + t) * y_stride + r4 * 4;
        float32x4_t v = add ? vaddq_f32(outv[t], vld1q_f32(yp)) : outv[t];
        vst1q_f32(yp, v);
      }
    }
  }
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

// Ultra-fast 4-row Q6_K_4ROW SDOT GEMV slice: unsigned 0..63 weights (zero vsubq_s8)
// + bsums correction, 100% sequential 319 MB stream.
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

          // Unsigned 0..63 fits in signed int8 -> ZERO vsubq_s8 needed!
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

        // Load 16 int8 scales for subblocks s..s+3 x 4 rows in ONE 16B load!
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

// ============================================================================
// Q8_0 KV Cache (136 B / 128-dim head = 1.88x smaller than FP16) + SDOT Q*K
// + Sparse-Skip V + Split-K FlashDecoding (24 balanced tasks across 6 cores!)
// ============================================================================
struct __attribute__((packed)) kv_q8_128_t {
  int8_t   q[128];
  uint16_t d[4];   // binary16 scales for 4 blocks of 32 dims
};
static_assert(sizeof(kv_q8_128_t) == 136, "kv_q8_128_t size mismatch");

struct alignas(64) q_group4_q8_t {
  int8_t q[4][128]; // 4 Q heads sharing 1 KV head
  float  ds[4][4];  // [block b][head g] = (amax / 127.0f) * (1 / sqrt(128))
};

struct alignas(64) flash_part_t {
  float vmax[4];
  float vsum[4];
  float out[4][128];
};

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
    memcpy(&dst->d[b], &dh, 2);
    float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v0, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v1, id))));
    int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v2, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v3, id))));
    int16x8_t s45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v4, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v5, id))));
    int16x8_t s67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v6, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v7, id))));
    vst1q_s8(dst->q + (b << 5),      vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    vst1q_s8(dst->q + (b << 5) + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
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

// Prepare 1 KV head at `pos`: K/Q RMSNorm + NeoX RoPE, store K & V to Q8_0 cache, quantize Q group.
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
  kv_q8_128_t *kc = k_cache_layer + (size_t)kh * max_ctx;
  kv_q8_128_t *vc = v_cache_layer + (size_t)kh * max_ctx;
  quantize_head128_q80(kp, kc + pos);
  quantize_head128_q80(v_buf + kh * HD, vc + pos);
  float *qp[4];
  for (int g = 0; g < 4; g++) {
    qp[g] = q_buf + (kh * 4 + g) * HD;
    head_rmsnorm_rope_neox(qp[g], q_norm, eps, cos_row, sin_row, HD);
  }
  quantize_q_group4_q80(qp, scale, qg);
}

// Accumulate one Q8_0 V vector into 4 Q-head output buffers with weights w[0..3].
static inline void accum_v_q8_4heads(const kv_q8_128_t *vp, float w0, float w1, float w2, float w3,
                                     float *o0, float *o1, float *o2, float *o3) {
  float32x4_t vd = vcvt_f32_f16(vld1_f16((const __fp16 *)vp->d));
  float vda[4];
  vst1q_f32(vda, vd);
  for (int b = 0; b < 4; b++) {
    const float db = vda[b];
    const float s0 = w0 * db, s1 = w1 * db, s2 = w2 * db, s3 = w3 * db;
    const int off = b << 5;
    for (int h = 0; h < 2; h++) {
      int8x16_t qv = vld1q_s8(vp->q + off + h * 16);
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

// 2-pass SDOT Q*K + sparse-skip Q8_0 V attention over [p_beg .. p_end).
// Outputs unnormalized o0..o3, vmax_out[4], vsum_out[4]. Handles arbitrary range via 2048-token tiles.
static inline void gqa_q8_scan_range(
    const q_group4_q8_t &qg,
    const kv_q8_128_t *kc, const kv_q8_128_t *vc,
    int p_beg, int p_end,
    float *o0, float *o1, float *o2, float *o3,
    float vmax_out[4], float vsum_out[4]) {
  memset(o0, 0, 128 * sizeof(float));
  memset(o1, 0, 128 * sizeof(float));
  memset(o2, 0, 128 * sizeof(float));
  memset(o3, 0, 128 * sizeof(float));
  if (p_beg >= p_end) {
    for (int g = 0; g < 4; g++) { vmax_out[g] = -1e30f; vsum_out[g] = 0.0f; }
    return;
  }

  const float32x4_t ds0 = vld1q_f32(qg.ds[0]);
  const float32x4_t ds1 = vld1q_f32(qg.ds[1]);
  const float32x4_t ds2 = vld1q_f32(qg.ds[2]);
  const float32x4_t ds3 = vld1q_f32(qg.ds[3]);

  float sc_buf[2048 * 4];
  float32x4_t gmax = vdupq_n_f32(-1e30f);
  float32x4_t gsum = vdupq_n_f32(0.0f);

  for (int tb = p_beg; tb < p_end; tb += 2048) {
    const int te = (tb + 2048 < p_end) ? (tb + 2048) : p_end;
    float32x4_t tmax = vdupq_n_f32(-1e30f);

    // Pass 1: SDOT Q*K over [tb..te)
    for (int p = tb; p < te; p++) {
      const kv_q8_128_t *kp = kc + p;
      float32x4_t kd = vcvt_f32_f16(vld1_f16((const __fp16 *)kp->d));
      float32x4_t sv = vdupq_n_f32(0.0f);

      #define RM10_QK_BLK(B, DS, LANE) do {                                             \
        const int8x16_t k0 = vld1q_s8(kp->q + ((B) << 5));                              \
        const int8x16_t k1 = vld1q_s8(kp->q + ((B) << 5) + 16);                         \
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[0] + ((B) << 5))), k1, vld1q_s8(qg.q[0] + ((B) << 5) + 16)); \
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[1] + ((B) << 5))), k1, vld1q_s8(qg.q[1] + ((B) << 5) + 16)); \
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[2] + ((B) << 5))), k1, vld1q_s8(qg.q[2] + ((B) << 5) + 16)); \
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[3] + ((B) << 5))), k1, vld1q_s8(qg.q[3] + ((B) << 5) + 16)); \
        int32x4_t sums = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));            \
        sv = vfmaq_f32(sv, vcvtq_f32_s32(sums), vmulq_laneq_f32((DS), kd, (LANE)));     \
      } while (0)

      RM10_QK_BLK(0, ds0, 0);
      RM10_QK_BLK(1, ds1, 1);
      RM10_QK_BLK(2, ds2, 2);
      RM10_QK_BLK(3, ds3, 3);
      #undef RM10_QK_BLK

      vst1q_f32(sc_buf + (p - tb) * 4, sv);
      tmax = vmaxq_f32(tmax, sv);
    }

    // Rescale previous tile accumulators if multi-tile (> 2048 tokens)
    float32x4_t new_max = vmaxq_f32(gmax, tmax);
    if (tb > p_beg) {
      float32x4_t corr = fast_expf_neon(vsubq_f32(gmax, new_max));
      gsum = vmulq_f32(gsum, corr);
      float ca[4];
      vst1q_f32(ca, corr);
      float *ops[4] = {o0, o1, o2, o3};
      for (int g = 0; g < 4; g++) {
        float32x4_t cv = vdupq_n_f32(ca[g]);
        for (int i = 0; i < 128; i += 4) vst1q_f32(ops[g] + i, vmulq_f32(vld1q_f32(ops[g] + i), cv));
      }
    }
    gmax = new_max;

    // Pass 2: softmax + sparse-skip Q8_0 V accumulation
    for (int p = tb; p < te; p++) {
      float32x4_t wv = fast_expf_neon(vsubq_f32(vld1q_f32(sc_buf + (p - tb) * 4), gmax));
      gsum = vaddq_f32(gsum, wv);
      if (vmaxvq_f32(wv) < 1e-6f) continue;
      accum_v_q8_4heads(vc + p,
                        vgetq_lane_f32(wv, 0), vgetq_lane_f32(wv, 1),
                        vgetq_lane_f32(wv, 2), vgetq_lane_f32(wv, 3),
                        o0, o1, o2, o3);
    }
  }
  vst1q_f32(vmax_out, gmax);
  vst1q_f32(vsum_out, gsum);
}

// Single-split Q8_0 GQA attention for KV heads [kh_beg..kh_end) (used for prefill & short decode).
static inline void gqa_attention_q8_slice(
    float *q_buf, float *k_buf, const float *v_buf, float *attn_out,
    const float *q_norm, const float *k_norm, float eps,
    const float *cos_row, const float *sin_row,
    kv_q8_128_t *k_cache_layer, kv_q8_128_t *v_cache_layer,
    int max_ctx, int pos, int kh_beg, int kh_end) {
  constexpr int HD = 128;
  for (int kh = kh_beg; kh < kh_end; kh++) {
    q_group4_q8_t qg;
    gqa_prepare_qkv_q8(q_buf, k_buf, v_buf, q_norm, k_norm, eps, cos_row, sin_row,
                       k_cache_layer, v_cache_layer, max_ctx, pos, kh, qg);
    float *o0 = attn_out + (kh * 4 + 0) * HD;
    float *o1 = attn_out + (kh * 4 + 1) * HD;
    float *o2 = attn_out + (kh * 4 + 2) * HD;
    float *o3 = attn_out + (kh * 4 + 3) * HD;
    float vmax[4], vsum[4];
    gqa_q8_scan_range(qg, k_cache_layer + (size_t)kh * max_ctx,
                      v_cache_layer + (size_t)kh * max_ctx,
                      0, pos + 1, o0, o1, o2, o3, vmax, vsum);
    float *ops[4] = {o0, o1, o2, o3};
    for (int g = 0; g < 4; g++) {
      float inv_s = 1.0f / vsum[g];
      for (int i = 0; i < HD; i += 4) vst1q_f32(ops[g] + i, vmulq_n_f32(vld1q_f32(ops[g] + i), inv_s));
    }
  }
}

// Split-K FlashDecoding Pass 1: SDOT Q*K over [p_beg..p_end), writes scores[p*4 + 0..3], returns local max.
static inline void gqa_q8_pass1_qk(
    const q_group4_q8_t &qg, const kv_q8_128_t *kc,
    int p_beg, int p_end, float *scores_kh, float vmax_out[4]) {
  const float32x4_t ds0 = vld1q_f32(qg.ds[0]);
  const float32x4_t ds1 = vld1q_f32(qg.ds[1]);
  const float32x4_t ds2 = vld1q_f32(qg.ds[2]);
  const float32x4_t ds3 = vld1q_f32(qg.ds[3]);
  float32x4_t vmax = vdupq_n_f32(-1e30f);

  for (int p = p_beg; p < p_end; p++) {
    const kv_q8_128_t *kp = kc + p;
    float32x4_t kd = vcvt_f32_f16(vld1_f16((const __fp16 *)kp->d));
    float32x4_t sv = vdupq_n_f32(0.0f);

    #define RM10_QK_BLK(B, DS, LANE) do {                                             \
      const int8x16_t k0 = vld1q_s8(kp->q + ((B) << 5));                              \
      const int8x16_t k1 = vld1q_s8(kp->q + ((B) << 5) + 16);                         \
      int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[0] + ((B) << 5))), k1, vld1q_s8(qg.q[0] + ((B) << 5) + 16)); \
      int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[1] + ((B) << 5))), k1, vld1q_s8(qg.q[1] + ((B) << 5) + 16)); \
      int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[2] + ((B) << 5))), k1, vld1q_s8(qg.q[2] + ((B) << 5) + 16)); \
      int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(qg.q[3] + ((B) << 5))), k1, vld1q_s8(qg.q[3] + ((B) << 5) + 16)); \
      int32x4_t sums = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));            \
      sv = vfmaq_f32(sv, vcvtq_f32_s32(sums), vmulq_laneq_f32((DS), kd, (LANE)));     \
    } while (0)

    RM10_QK_BLK(0, ds0, 0);
    RM10_QK_BLK(1, ds1, 1);
    RM10_QK_BLK(2, ds2, 2);
    RM10_QK_BLK(3, ds3, 3);
    #undef RM10_QK_BLK

    vst1q_f32(scores_kh + (size_t)p * 4, sv);
    vmax = vmaxq_f32(vmax, sv);
  }
  vst1q_f32(vmax_out, vmax);
}

// Split-K FlashDecoding Pass 2 with GLOBAL vmax: skips 90%+ of V tokens across ALL splits!
static inline void gqa_q8_pass2_v_global(
    const kv_q8_128_t *vc, const float *scores_kh, const float gmax_in[4],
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
    accum_v_q8_4heads(vc + p,
                      vgetq_lane_f32(wv, 0), vgetq_lane_f32(wv, 1),
                      vgetq_lane_f32(wv, 2), vgetq_lane_f32(wv, 3),
                      o0, o1, o2, o3);
  }
  vst1q_f32(vsum_out, vsum);
}

// Merge S Global-Max FlashDecoding partials (zero exp rescaling needed!).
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

// Merge S FlashDecoding partial outputs for one KV head `kh` into attn_out.
static inline void gqa_flash_merge_kh(const flash_part_t *parts, int n_splits, int kh, float *attn_out) {
  constexpr int HD = 128;
  float32x4_t gmax = vdupq_n_f32(-1e30f);
  for (int s = 0; s < n_splits; s++) {
    gmax = vmaxq_f32(gmax, vld1q_f32(parts[s].vmax));
  }
  float32x4_t gsum = vdupq_n_f32(0.0f);
  float corr_s[8][4];
  for (int s = 0; s < n_splits; s++) {
    float32x4_t c = fast_expf_neon(vsubq_f32(vld1q_f32(parts[s].vmax), gmax));
    gsum = vfmaq_f32(gsum, vld1q_f32(parts[s].vsum), c);
    vst1q_f32(corr_s[s], c);
  }
  float inv_s[4];
  vst1q_f32(inv_s, vdivq_f32(vdupq_n_f32(1.0f), gsum));
  for (int g = 0; g < 4; g++) {
    float *dst = attn_out + (kh * 4 + g) * HD;
    float w0 = corr_s[0][g] * inv_s[g];
    for (int i = 0; i < HD; i += 4) {
      float32x4_t acc = vmulq_n_f32(vld1q_f32(parts[0].out[g] + i), w0);
      for (int s = 1; s < n_splits; s++) {
        acc = vfmaq_n_f32(acc, vld1q_f32(parts[s].out[g] + i), corr_s[s][g] * inv_s[g]);
      }
      vst1q_f32(dst + i, acc);
    }
  }
}

}  // namespace rm10_ours
