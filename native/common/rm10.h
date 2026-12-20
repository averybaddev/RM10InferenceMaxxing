// Shared helpers for the RedMagic 10 Pro (Snapdragon 8 Elite) only.
// CPU layout on this chip: cpu0-5 = performance cluster, cpu6-7 = prime cluster.
// (Confirmed per-device by devinfo.sh reading cpufreq max; see results/device_facts.json.)
#pragma once
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define RM10_N_CPUS 8
#define RM10_PRIME0 6
#define RM10_PRIME1 7

static inline double rm10_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline int rm10_pin(int cpu) {
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpu, &s);
  return sched_setaffinity(0, sizeof s, &s);
}

// Pinning order: prime cores first, then performance cores from the top down.
static const int rm10_cpu_order[RM10_N_CPUS] = {7, 6, 5, 4, 3, 2, 1, 0};

// Reads one numeric field (in kB) from /proc/meminfo, or -1.
static inline long rm10_meminfo_kb(const char *key) {
  FILE *f = fopen("/proc/meminfo", "r");
  if (!f) return -1;
  char line[256];
  long v = -1;
  size_t n = strlen(key);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, n) && line[n] == ':') { v = atol(line + n + 1); break; }
  fclose(f);
  return v;
}

// Reads a field (kB) from /proc/self/status, e.g. "VmRSS".
static inline long rm10_self_status_kb(const char *key) {
  FILE *f = fopen("/proc/self/status", "r");
  if (!f) return -1;
  char line[256];
  long v = -1;
  size_t n = strlen(key);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, n) && line[n] == ':') { v = atol(line + n + 1); break; }
  fclose(f);
  return v;
}

static int rm10_cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static inline double rm10_median(double *v, int n) {
  qsort(v, n, sizeof *v, rm10_cmp_double);
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
