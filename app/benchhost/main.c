// RM10 Bench Host: a pure-native foreground app for benchmark sessions.
//
// - Marked as a game in the manifest, so RedMagic's game space can apply
//   performance mode / fan settings while command-line benchmarks run.
// - Keeps the screen on.
// - Once a second logs device state to logcat (tag RM10) as one JSON line:
//   thermal status, thermal headroom (10 s forecast), battery, free memory.
//   tools/adb/step0.sh records these lines alongside each run.
// - Screen colour = thermal status (green none/light, amber moderate,
//   red severe or worse); the white bar's height = remaining thermal headroom.
#include <android/log.h>
#include <android/native_window.h>
#include <android/thermal.h>
#include <android/window.h>
#include <android_native_app_glue.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TAG "RM10"

static long read_long(const char *path) {
  FILE *f = fopen(path, "r");
  if (!f) return -999999;
  long v = -999999;
  if (fscanf(f, "%ld", &v) != 1) v = -999999;
  fclose(f);
  return v;
}

static long mem_available_mb(void) {
  FILE *f = fopen("/proc/meminfo", "r");
  if (!f) return -1;
  char line[128];
  long v = -1;
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, "MemAvailable:", 13)) { v = atol(line + 13) / 1024; break; }
  fclose(f);
  return v;
}

typedef struct {
  AThermalManager *thermal;
  int status;
  float headroom;
  int tick;
} state_t;

static void sample(state_t *s) {
  s->status = s->thermal ? (int)AThermal_getCurrentThermalStatus(s->thermal) : -1;
  s->headroom = s->thermal ? AThermal_getThermalHeadroom(s->thermal, 10) : -1.f;
  const char *ps = "/sys/class/power_supply/battery/";
  char p[128];
  snprintf(p, sizeof p, "%scapacity", ps);    long cap = read_long(p);
  snprintf(p, sizeof p, "%stemp", ps);        long temp = read_long(p);
  snprintf(p, sizeof p, "%scurrent_now", ps); long cur = read_long(p);
  snprintf(p, sizeof p, "%svoltage_now", ps); long volt = read_long(p);
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  __android_log_print(ANDROID_LOG_INFO, TAG,
                      "{\"unix\":%ld.%03ld,\"thermal_status\":%d,\"headroom10s\":%.3f,"
                      "\"battery_pct\":%ld,\"battery_temp_dc\":%ld,\"current_ua\":%ld,"
                      "\"voltage_uv\":%ld,\"mem_available_mb\":%ld}",
                      (long)ts.tv_sec, ts.tv_nsec / 1000000, s->status, s->headroom, cap, temp,
                      cur, volt, mem_available_mb());
}

static void draw(struct android_app *app, state_t *s) {
  if (!app->window) return;
  ANativeWindow_setBuffersGeometry(app->window, 0, 0, WINDOW_FORMAT_RGBX_8888);
  ANativeWindow_Buffer b;
  if (ANativeWindow_lock(app->window, &b, NULL) < 0) return;
  uint32_t bg = 0xFF2E7D32;                           // green (ABGR in memory: R in low byte)
  if (s->status == 2) bg = 0xFF0090FF;                // amber
  else if (s->status >= 3 || s->status < 0) bg = 0xFF2828D0;  // red
  float h = s->headroom;
  if (!(h >= 0)) h = 0;
  if (h > 1) h = 1;
  int bar_top = b.height - (int)((1.0f - h) * b.height);  // taller bar = more headroom left
  int bar_x0 = b.width * 2 / 5, bar_x1 = b.width * 3 / 5;
  int beat = (s->tick & 1) ? 40 : 0;  // small blinking square = app is alive
  for (int y = 0; y < b.height; y++) {
    uint32_t *row = (uint32_t *)b.bits + (size_t)y * b.stride;
    for (int x = 0; x < b.width; x++) {
      uint32_t c = bg;
      if (x >= bar_x0 && x < bar_x1 && y >= bar_top) c = 0xFFF0F0F0;
      if (beat && x < beat && y < beat) c = 0xFFFFFFFF;
      row[x] = c;
    }
  }
  ANativeWindow_unlockAndPost(app->window);
}

static void on_cmd(struct android_app *app, int32_t cmd) {
  state_t *s = app->userData;
  if (cmd == APP_CMD_INIT_WINDOW || cmd == APP_CMD_WINDOW_REDRAW_NEEDED) draw(app, s);
}

void android_main(struct android_app *app) {
  state_t s = {.thermal = AThermal_acquireManager(), .status = 0, .headroom = 1.f};
  app->userData = &s;
  app->onAppCmd = on_cmd;
  ANativeActivity_setWindowFlags(app->activity, AWINDOW_FLAG_KEEP_SCREEN_ON, 0);
  __android_log_print(ANDROID_LOG_INFO, TAG, "{\"event\":\"bench_host_start\"}");
  struct timespec last = {0};
  while (!app->destroyRequested) {
    struct android_poll_source *src = NULL;
    int r = ALooper_pollOnce(250, NULL, NULL, (void **)&src);
    if (r >= 0 && src) src->process(app, src);
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    if (now.tv_sec != last.tv_sec) {
      last = now;
      s.tick++;
      sample(&s);
      draw(app, &s);
    }
  }
  if (s.thermal) AThermal_releaseManager(s.thermal);
  __android_log_print(ANDROID_LOG_INFO, TAG, "{\"event\":\"bench_host_stop\"}");
}
