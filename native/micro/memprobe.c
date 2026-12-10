// Memory-ceiling probe.
//
// Allocates and touches anonymous memory in steps and logs, per step, how much
// it holds and what the kernel says is still available. Each step is written as
// one JSON line to stdout and appended+fsynced to a log file, so the data
// survives if the low-memory killer ends us.
//
// It first raises its own oom_score_adj to 1000 so that, if anything gets
// killed, it is this probe and not one of your apps (adb shell children would
// otherwise inherit adbd's protected score).
//
// Usage: memprobe [--step-mb 128] [--max-mb 8192] [--floor-mb 300]
//                 [--hold-s 10] [--log results/memprobe.jsonl]
//   Stops when it reaches --max-mb, or MemAvailable drops below --floor-mb.
//   Then holds the memory for --hold-s seconds, re-touching it, to see whether
//   it survives at that level.
#include "rm10.h"
#include <fcntl.h>
#include <sys/mman.h>

static int logfd = -1;

static void emit(const char *line) {
  fputs(line, stdout);
  fflush(stdout);
  if (logfd >= 0) { (void)!write(logfd, line, strlen(line)); fsync(logfd); }
}

static void snapshot(const char *phase, size_t held_mb, double t0) {
  char buf[512];
  snprintf(buf, sizeof buf,
           "{\"phase\":\"%s\",\"t\":%.2f,\"held_mb\":%zu,\"rss_mb\":%ld,\"swap_mb\":%ld,"
           "\"mem_available_mb\":%ld,\"mem_free_mb\":%ld,\"cached_mb\":%ld,\"swap_free_mb\":%ld}\n",
           phase, rm10_now() - t0, held_mb, rm10_self_status_kb("VmRSS") / 1024,
           rm10_self_status_kb("VmSwap") / 1024, rm10_meminfo_kb("MemAvailable") / 1024,
           rm10_meminfo_kb("MemFree") / 1024, rm10_meminfo_kb("Cached") / 1024,
           rm10_meminfo_kb("SwapFree") / 1024);
  emit(buf);
}

int main(int argc, char **argv) {
  size_t step_mb = 128, max_mb = 8192;
  long floor_mb = 300;
  int hold_s = 10;
  const char *log = "results/memprobe.jsonl";
  for (int i = 1; i < argc - 1; i++) {
    if (!strcmp(argv[i], "--step-mb")) step_mb = atol(argv[++i]);
    else if (!strcmp(argv[i], "--max-mb")) max_mb = atol(argv[++i]);
    else if (!strcmp(argv[i], "--floor-mb")) floor_mb = atol(argv[++i]);
    else if (!strcmp(argv[i], "--hold-s")) hold_s = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--log")) log = argv[++i];
  }

  int adj = open("/proc/self/oom_score_adj", O_WRONLY);
  if (adj >= 0) { (void)!write(adj, "1000", 4); close(adj); }
  logfd = open(log, O_WRONLY | O_CREAT | O_TRUNC, 0644);

  double t0 = rm10_now();
  snapshot("start", 0, t0);
  size_t step = step_mb << 20, held = 0;
  void *chunks[1024];
  int n = 0;
  while (held + step_mb <= max_mb && n < 1024) {
    if (rm10_meminfo_kb("MemAvailable") / 1024 < floor_mb) break;
    void *p = mmap(NULL, step, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { emit("{\"phase\":\"mmap_failed\"}\n"); break; }
    // Non-zero, non-uniform data so zram cannot compress it to nothing.
    uint64_t *q = p, x = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n;
    for (size_t i = 0; i < step / 8; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; q[i] = x; }
    chunks[n++] = p;
    held += step_mb;
    snapshot("alloc", held, t0);
  }
  for (int s = 0; s < hold_s; s++) {
    sleep(1);
    for (int c = 0; c < n; c++)  // touch one word per page so pages stay hot
      for (size_t o = 0; o < step; o += 4096) ((volatile uint8_t *)chunks[c])[o]++;
    snapshot("hold", held, t0);
  }
  snapshot("done", held, t0);
  return 0;
}
