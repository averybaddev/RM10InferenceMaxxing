// CPU memory-bandwidth microbenchmark for the Snapdragon 8 Elite.
//
// Measures read / write / copy bandwidth with 1, 2, 6 and 8 pinned threads,
// plus a single-core read sweep over working-set sizes (finds L1/L2/SLC edges
// for tile tuning). Prints one JSON object to stdout.
//
// Usage: membw [--mb 1024] [--reps 7]
#include "rm10.h"
#include <arm_neon.h>
#include <pthread.h>
#include <sys/mman.h>

typedef enum { M_READ, M_WRITE, M_COPY } mode_t_;
static const char *mode_name[] = {"read", "write", "copy"};

typedef struct {
  int cpu;
  uint8_t *src, *dst;
  size_t bytes;
  mode_t_ mode;
  int inner;  // passes over the slice per timed rep
  pthread_barrier_t *start, *stop;
  int reps;
  uint64_t sink;
} worker_t;

static uint64_t k_read(const uint8_t *p, size_t n) {
  uint64x2_t a0 = vdupq_n_u64(0), a1 = a0, a2 = a0, a3 = a0;
  for (size_t i = 0; i < n; i += 128) {
    const uint64_t *q = (const uint64_t *)(p + i);
    a0 = veorq_u64(a0, vld1q_u64(q + 0));
    a1 = veorq_u64(a1, vld1q_u64(q + 2));
    a2 = veorq_u64(a2, vld1q_u64(q + 4));
    a3 = veorq_u64(a3, vld1q_u64(q + 6));
    a0 = veorq_u64(a0, vld1q_u64(q + 8));
    a1 = veorq_u64(a1, vld1q_u64(q + 10));
    a2 = veorq_u64(a2, vld1q_u64(q + 12));
    a3 = veorq_u64(a3, vld1q_u64(q + 14));
  }
  a0 = veorq_u64(veorq_u64(a0, a1), veorq_u64(a2, a3));
  return vgetq_lane_u64(a0, 0) ^ vgetq_lane_u64(a0, 1);
}

static void k_write(uint8_t *p, size_t n, uint64_t v) {
  uint64x2_t x = vdupq_n_u64(v);
  for (size_t i = 0; i < n; i += 128) {
    uint64_t *q = (uint64_t *)(p + i);
    vst1q_u64(q + 0, x); vst1q_u64(q + 2, x); vst1q_u64(q + 4, x); vst1q_u64(q + 6, x);
    vst1q_u64(q + 8, x); vst1q_u64(q + 10, x); vst1q_u64(q + 12, x); vst1q_u64(q + 14, x);
  }
}

static void k_copy(uint8_t *d, const uint8_t *s, size_t n) {
  for (size_t i = 0; i < n; i += 128) {
    const uint64_t *a = (const uint64_t *)(s + i);
    uint64_t *b = (uint64_t *)(d + i);
    uint64x2_t r0 = vld1q_u64(a + 0), r1 = vld1q_u64(a + 2), r2 = vld1q_u64(a + 4), r3 = vld1q_u64(a + 6);
    uint64x2_t r4 = vld1q_u64(a + 8), r5 = vld1q_u64(a + 10), r6 = vld1q_u64(a + 12), r7 = vld1q_u64(a + 14);
    vst1q_u64(b + 0, r0); vst1q_u64(b + 2, r1); vst1q_u64(b + 4, r2); vst1q_u64(b + 6, r3);
    vst1q_u64(b + 8, r4); vst1q_u64(b + 10, r5); vst1q_u64(b + 12, r6); vst1q_u64(b + 14, r7);
  }
}

static void *worker(void *arg) {
  worker_t *w = arg;
  rm10_pin(w->cpu);
  for (int r = 0; r < w->reps; r++) {
    pthread_barrier_wait(w->start);
    for (int k = 0; k < w->inner; k++) {
      switch (w->mode) {
        case M_READ: w->sink ^= k_read(w->src, w->bytes); break;
        case M_WRITE: k_write(w->dst, w->bytes, (uint64_t)r + k); break;
        case M_COPY: k_copy(w->dst, w->src, w->bytes); break;
      }
    }
    pthread_barrier_wait(w->stop);
  }
  return NULL;
}

static void *big_alloc(size_t n) {
  void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) { perror("mmap"); exit(1); }
  madvise(p, n, MADV_HUGEPAGE);
  memset(p, 1, n);  // fault everything in before timing
  return p;
}

// Returns median GB/s (bytes moved per second; copy counts read + write).
static double run(int nthreads, mode_t_ mode, uint8_t *src, uint8_t *dst, size_t bytes,
                  int inner, int reps, double *best_out) {
  pthread_t th[RM10_N_CPUS];
  worker_t w[RM10_N_CPUS];
  pthread_barrier_t start, stop;
  pthread_barrier_init(&start, NULL, nthreads + 1);
  pthread_barrier_init(&stop, NULL, nthreads + 1);
  size_t slice = (bytes / nthreads) & ~(size_t)4095;
  for (int i = 0; i < nthreads; i++) {
    w[i] = (worker_t){.cpu = rm10_cpu_order[i], .src = src + i * slice, .dst = dst + i * slice,
                      .bytes = slice, .mode = mode, .inner = inner, .start = &start,
                      .stop = &stop, .reps = reps};
    pthread_create(&th[i], NULL, worker, &w[i]);
  }
  double t[64];
  for (int r = 0; r < reps; r++) {
    pthread_barrier_wait(&start);
    double t0 = rm10_now();
    pthread_barrier_wait(&stop);
    t[r] = rm10_now() - t0;
  }
  uint64_t sink = 0;
  for (int i = 0; i < nthreads; i++) { pthread_join(th[i], NULL); sink ^= w[i].sink; }
  pthread_barrier_destroy(&start);
  pthread_barrier_destroy(&stop);
  double moved = (double)slice * nthreads * inner * (mode == M_COPY ? 2 : 1);
  double gbs[64];
  for (int r = 0; r < reps; r++) gbs[r] = moved / t[r] / 1e9;
  double best = 0;
  for (int r = 0; r < reps; r++) if (gbs[r] > best) best = gbs[r];
  if (best_out) *best_out = best;
  if (sink == 0x123456789abcdefULL) fprintf(stderr, ".");  // keep reads alive
  return rm10_median(gbs, reps);
}

int main(int argc, char **argv) {
  size_t mb = 1024;
  int reps = 7;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--mb") && i + 1 < argc) mb = atol(argv[++i]);
    else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
  }
  if (reps > 64) reps = 64;
  size_t bytes = mb << 20;
  uint8_t *src = big_alloc(bytes), *dst = big_alloc(bytes);

  printf("{\n  \"tool\": \"membw\",\n  \"buffer_mb\": %zu,\n  \"reps\": %d,\n", mb, reps);
  printf("  \"cpu_order\": [7,6,5,4,3,2,1,0],\n  \"dram\": [\n");
  static const int threads[] = {1, 2, 6, 8};
  int first = 1;
  for (int ti = 0; ti < 4; ti++)
    for (int m = 0; m < 3; m++) {
      double best, med = run(threads[ti], (mode_t_)m, src, dst, bytes, 1, reps, &best);
      printf("%s    {\"threads\": %d, \"mode\": \"%s\", \"gbps_median\": %.2f, \"gbps_best\": %.2f}",
             first ? "" : ",\n", threads[ti], mode_name[m], med, best);
      fflush(stdout);
      first = 0;
    }
  printf("\n  ],\n  \"cache_sweep_prime_core_read\": [\n");
  // Working-set sweep on one prime core: 16 KiB .. 256 MiB.
  first = 1;
  for (size_t ws = 16 << 10; ws <= ((size_t)256 << 20) && ws <= bytes; ws *= 2) {
    int inner = (int)(((size_t)512 << 20) / ws);
    if (inner < 1) inner = 1;
    double best, med = run(1, M_READ, src, dst, ws, inner, reps, &best);
    printf("%s    {\"kib\": %zu, \"gbps_median\": %.2f, \"gbps_best\": %.2f}", first ? "" : ",\n",
           ws >> 10, med, best);
    fflush(stdout);
    first = 0;
  }
  printf("\n  ]\n}\n");
  return 0;
}
