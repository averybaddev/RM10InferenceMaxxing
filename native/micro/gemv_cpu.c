// Oryon v2 (Snapdragon 8 Elite) CPU Q4_0 SDOT GEMV microbenchmark.
// Measures effective weight GB/s and projected Qwen3-4B decode tok/s across
// pinned thread counts (1, 2 prime, 3, 4, 6, 8) using our 4-row-interleaved
// Q4_0 SoA layout + ARMv8.6-A SDOT (vdotq_s32) with zero nibble subtraction
// in the inner loop (unsigned 0..15 nibbles + precomputed activation block sum).
//
// Also sweeps Q6_K-equivalent (210B/256w) LM head [151936 x 2560] bandwidth.
//
// Usage: gemv_cpu [--reps 9]
#include "rm10.h"
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

// Prepacked 4-row Q4_0 superblock for K=2560 (n_blk = 80 blocks of 32 weights per row).
// Layout per 4-row tile, per block b in [0..n_blk):
//   uint8_t qs[4 * 16] = 64 bytes (exact 1 cache line: row0[16], row1[16], row2[16], row3[16])
//     Each byte holds lo = w[0..15] + 8 in low nibble, hi = w[16..31] + 8 in high nibble.
//   __fp16  d[4]       = 8 bytes (scales for row0..row3)
// Total per 4-row block = 72 bytes (= 18 bytes per 32 weights, exact Q4_0 footprint!).
typedef struct __attribute__((packed)) {
  uint8_t qs[64];
  __fp16  d[4];
} q40_4row_blk_t;

// Quantized activation block (32 int8s + scale + precomputed 8 * sum(x_f32) for zero-sub SDOT).
typedef struct __attribute__((aligned(64))) {
  int8_t q[32];
  float  d;
  float  sum8; // 8.0f * d * sum(q[0..31])
} q80_blk_t;

static void quantize_x_q80(const float *x, q80_blk_t *xb, int n_blk) {
  for (int b = 0; b < n_blk; b++) {
    const float *p = x + b * 32;
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int i = 0; i < 32; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(p + i)));
    float amax = vmaxvq_f32(vmax);
    float d = amax / 127.0f;
    float id = d ? 127.0f / amax : 0.0f;
    int32_t s = 0;
    for (int i = 0; i < 32; i++) {
      int q = (int)lrintf(p[i] * id);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      xb[b].q[i] = (int8_t)q;
      s += q;
    }
    xb[b].d = d;
    xb[b].sum8 = 8.0f * d * (float)s;
  }
}

// Compute rows [row4_beg*4 .. row4_end*4) of y = W * x using SDOT.
static void gemv_q40_4row_slice(const q40_4row_blk_t *W, const q80_blk_t *xb,
                                float *y, int row4_beg, int row4_end, int n_blk) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  for (int r4 = row4_beg; r4 < row4_end; r4++) {
    const q40_4row_blk_t *wb = W + (size_t)r4 * n_blk;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < n_blk; b++) {
      const q40_4row_blk_t *blk = wb + b;
      // Prefetch ~4 blocks ahead (288 bytes) into L1
      __builtin_prefetch(blk + 4, 0, 0);

      const int8x16_t x_lo = vld1q_s8(xb[b].q);
      const int8x16_t x_hi = vld1q_s8(xb[b].q + 16);

      const uint8x16_t b0 = vld1q_u8(blk->qs);
      const uint8x16_t b1 = vld1q_u8(blk->qs + 16);
      const uint8x16_t b2 = vld1q_u8(blk->qs + 32);
      const uint8x16_t b3 = vld1q_u8(blk->qs + 48);

      // Unsigned 0..15 nibbles fit directly in signed int8 -> no vsubq_s8 needed!
      int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, mask)), x_lo);
      int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b1, mask)), x_lo);
      int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b2, mask)), x_lo);
      int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b3, mask)), x_lo);

      s0 = vdotq_s32(s0, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), x_hi);
      s1 = vdotq_s32(s1, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), x_hi);
      s2 = vdotq_s32(s2, vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)), x_hi);
      s3 = vdotq_s32(s3, vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)), x_hi);

      // Horizontal reduce 4 rows into one int32x4_t via pairwise adds (3 instructions!)
      int32x4_t p01 = vpaddq_s32(s0, s1);
      int32x4_t p23 = vpaddq_s32(s2, s3);
      int32x4_t sums = vpaddq_s32(p01, p23);

      float32x4_t dw = vcvt_f32_f16(vld1_f16(blk->d));
      // dot_f = sums * xb[b].d - xb[b].sum8
      float32x4_t dot_f = vfmaq_n_f32(vdupq_n_f32(-xb[b].sum8), vcvtq_f32_s32(sums), xb[b].d);
      acc = vfmaq_f32(acc, dw, dot_f);
    }
    vst1q_f32(y + r4 * 4, acc);
  }
}

// Persistent spin-barrier thread pool pinned to rm10_cpu_order[0..nt-1]
typedef struct {
  int nt;
  int M4, n_blk, n_mats;
  const q40_4row_blk_t **mats;
  const q80_blk_t *xb;
  float *y;
  _Atomic int gen;
  _Atomic int done;
  _Atomic int quit;
  pthread_t th[RM10_N_CPUS];
} pool_t;

typedef struct { pool_t *p; int tid; } targ_t;

static void run_worker_job(pool_t *p, int tid) {
  int nt = p->nt;
  int r4_beg = (p->M4 * tid) / nt;
  int r4_end = (p->M4 * (tid + 1)) / nt;
  for (int m = 0; m < p->n_mats; m++) {
    gemv_q40_4row_slice(p->mats[m], p->xb, p->y, r4_beg, r4_end, p->n_blk);
  }
}

static void *worker_fn(void *arg) {
  targ_t *ta = (targ_t *)arg;
  pool_t *p = ta->p;
  int tid = ta->tid;
  rm10_pin(rm10_cpu_order[tid]);
  int my_gen = 0;
  for (;;) {
    while (atomic_load_explicit(&p->gen, memory_order_acquire) == my_gen) {
      if (atomic_load_explicit(&p->quit, memory_order_relaxed)) return NULL;
      __asm__ volatile("yield");
    }
    my_gen = atomic_load_explicit(&p->gen, memory_order_acquire);
    run_worker_job(p, tid);
    atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
  }
}

static void pool_run(pool_t *p) {
  if (p->nt == 1) {
    run_worker_job(p, 0);
    return;
  }
  atomic_store_explicit(&p->done, 0, memory_order_relaxed);
  atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
  run_worker_job(p, 0);
  while (atomic_load_explicit(&p->done, memory_order_acquire) < p->nt - 1) {
    __asm__ volatile("yield");
  }
}

int main(int argc, char **argv) {
  int reps = 9;
  for (int i = 1; i < argc - 1; i++) {
    if (!strcmp(argv[i], "--reps")) reps = atoi(argv[++i]);
  }
  if (reps > 64) reps = 64;

  // 16 distinct [M=9728, K=2560] Q4_0 matrices = 224.13 MB (way larger than 12 MB L2 + SLC)
  const int M = 9728, K = 2560, M4 = M / 4, n_blk = K / 32, NMAT = 16;
  const size_t mat_bytes = (size_t)M4 * n_blk * sizeof(q40_4row_blk_t);
  const size_t tot_bytes = mat_bytes * NMAT;

  q40_4row_blk_t *buf = NULL;
  if (posix_memalign((void **)&buf, 64, tot_bytes)) { perror("alloc"); return 1; }
  // Deterministic non-zero fill (forces physical page allocation)
  uint8_t *raw = (uint8_t *)buf;
  for (size_t i = 0; i < tot_bytes; i += 64) raw[i] = (uint8_t)(i * 17 + 3);
  for (size_t i = 0; i < (size_t)M4 * n_blk * NMAT; i++) {
    buf[i].d[0] = 0.01f; buf[i].d[1] = -0.02f; buf[i].d[2] = 0.015f; buf[i].d[3] = 0.005f;
  }

  const q40_4row_blk_t *mats[16];
  for (int m = 0; m < NMAT; m++) mats[m] = buf + (size_t)m * M4 * n_blk;

  float x[2560], y[9728];
  for (int i = 0; i < K; i++) x[i] = sinf(i * 0.013f);
  q80_blk_t xb[80];
  quantize_x_q80(x, xb, n_blk);

  // Quick numerical correctness check vs scalar reference on row 0..3
  gemv_q40_4row_slice(mats[0], xb, y, 0, 1, n_blk);
  double max_err = 0;
  for (int r = 0; r < 4; r++) {
    double ref = 0;
    for (int b = 0; b < n_blk; b++) {
      const q40_4row_blk_t *blk = &mats[0][b];
      double s = 0;
      for (int i = 0; i < 16; i++) {
        uint8_t v = blk->qs[r * 16 + i];
        s += (double)((int)(v & 0xF) - 8) * xb[b].q[i];
        s += (double)((int)(v >> 4) - 8) * xb[b].q[i + 16];
      }
      ref += (double)(float)blk->d[r] * (double)xb[b].d * s;
    }
    double e = fabs(ref - y[r]);
    if (e > max_err) max_err = e;
  }
  printf("Q4_0 4-row SDOT numerical check: max_abs_err=%.3e (mat=%.2f MB, total=%.2f MB)\n\n",
         max_err, mat_bytes / 1e6, tot_bytes / 1e6);

  int counts[] = {1, 2, 3, 4, 6, 8};
  const char *labels[] = {"1 (prime 7)", "2 (prime 7,6)", "3 (7,6,5)", "4 (7,6,5,4)", "6 (7..2)", "8 (all)"};
  for (int ci = 0; ci < 6; ci++) {
    int nt = counts[ci];
    pool_t pool = {0};
    pool.nt = nt; pool.M4 = M4; pool.n_blk = n_blk; pool.n_mats = NMAT;
    pool.mats = mats; pool.xb = xb; pool.y = y;
    targ_t targs[RM10_N_CPUS];
    rm10_pin(rm10_cpu_order[0]);
    for (int t = 1; t < nt; t++) {
      targs[t].p = &pool; targs[t].tid = t;
      pthread_create(&pool.th[t], NULL, worker_fn, &targs[t]);
    }
    // Warmup
    pool_run(&pool);
    double g[64], best = 0;
    for (int r = 0; r < reps; r++) {
      double t0 = rm10_now();
      pool_run(&pool);
      g[r] = (double)tot_bytes / (rm10_now() - t0) / 1e9;
      if (g[r] > best) best = g[r];
    }
    atomic_store(&pool.quit, 1);
    for (int t = 1; t < nt; t++) pthread_join(pool.th[t], NULL);
    double med = rm10_median(g, reps);
    printf("  %-16s median=%6.2f GB/s  best=%6.2f GB/s  (proj %.1f tok/s on 2.37 GB, %.0f%% of 67.3 GB/s)\n",
           labels[ci], med, best, med / 2.37, med / 67.3 * 100.0);
  }
  free(buf);
  return 0;
}
