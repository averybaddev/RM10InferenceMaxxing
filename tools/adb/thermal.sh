# Thermal safety + cooldown gating. Sourced by benchmark runners (after common.sh).
# Reads the bench host's once-a-second RM10 logcat line, so the bench host must be running.
#
# Battery limits protect the phone's silicon-carbon battery (the owner has seen
# 52-53 C under heavy load; we stop well before that, never above 44 C):
#   BATT_ABORT_C=44   watchdog kills the running benchmark at or above this (hard-capped at 44)
#   BATT_RESUME_C=37  wait_cool will not start a run above this
#   COOL_HEADROOM=0.65  ... nor while 10 s thermal headroom is above this
#   COOL_TIMEOUT_S=1800 give up waiting after this long
#   BATT_MIN_PCT=15   watchdog stops the run below this charge: Qualcomm's
#                     low-battery throttle (socd) goes severe near 10%, which
#                     would skew results (bypass charging does not charge)
BATT_ABORT_C=${BATT_ABORT_C:-44}
if python3 -c "import sys; sys.exit(not (float(sys.argv[1]) > 44.0))" "$BATT_ABORT_C"; then
  echo "BATT_ABORT_C=${BATT_ABORT_C} exceeds hard safety cap (44 C); clamping to 44" >&2
  BATT_ABORT_C=44
fi
BATT_RESUME_C=${BATT_RESUME_C:-37}
COOL_HEADROOM=${COOL_HEADROOM:-0.65}
COOL_TIMEOUT_S=${COOL_TIMEOUT_S:-1800}
BATT_MIN_PCT=${BATT_MIN_PCT:-15}

# Prints "status headroom batt_c age_s batt_pct" from the newest bench-host sample.
rm10_state() {
  local line now
  line=$(adb logcat -d -s RM10:I 2>/dev/null | grep thermal_status | tail -1)
  now=$(adb shell date +%s 2>/dev/null | tr -d '\r')
  python3 -c '
import json, sys
line, now = sys.argv[1], sys.argv[2]
try:
    r = json.loads(line[line.index("{"):])
    print(r["thermal_status"], r["headroom10s"], r["battery_temp_dc"] / 10, int(float(now) - r["unix"]), r["battery_pct"])
except Exception:
    print("-1 -1 -1 9999 -1")
' "$line" "$now"
}

rm10_ensure_benchhost() {
  if ! adb shell dumpsys activity activities | grep -q 'topResumedActivity=.*dev.rm10.benchhost'; then
    adb shell am start -n dev.rm10.benchhost/android.app.NativeActivity >/dev/null; sleep 3
  fi
  adb shell dumpsys activity activities | grep -q 'topResumedActivity=.*dev.rm10.benchhost' \
    || { echo "Bench host is not in front" >&2; return 1; }
}

# Blocks until thermal status 0, headroom <= COOL_HEADROOM and battery <= BATT_RESUME_C.
rm10_wait_cool() {
  local start=$SECONDS st hr bt age pct
  while :; do
    read -r st hr bt age pct < <(rm10_state)
    if [ "$pct" -ge 0 ] && [ "$pct" -lt "$BATT_MIN_PCT" ]; then
      echo "  battery at ${pct}% (< ${BATT_MIN_PCT}%): not starting another run" >&2; return 1
    fi
    if [ "$age" -gt 10 ]; then
      echo "  bench host log is stale (${age}s); reopening it" >&2
      rm10_ensure_benchhost || return 1; sleep 2; continue
    fi
    if [ "$st" = 0 ] && python3 -c "import sys; sys.exit(not ($hr <= $COOL_HEADROOM and $bt <= $BATT_RESUME_C))"; then
      return 0
    fi
    if [ $((SECONDS - start)) -gt "$COOL_TIMEOUT_S" ]; then
      echo "  still not cool after ${COOL_TIMEOUT_S}s (status=$st headroom=$hr battery=${bt}C)" >&2; return 1
    fi
    printf '  cooling: status=%s headroom=%s battery=%sC (%ss)\r' "$st" "$hr" "$bt" $((SECONDS - start)) >&2
    sleep 10
  done
}

# Background logger: per-core clocks, frequency caps, CPU/GPU/NPU/DDR/skin temperature and battery power
# into CSV file $1, every ${TELEMETRY_S:-2} s (columns: tools/adb/telemetry_device.sh).
# Usage: rm10_telemetry "$out/telemetry.csv" & TM=$!; ...; kill $TM   (the phone side ends with the pipe)
rm10_telemetry() {
  adb push "$ROOT/tools/adb/telemetry_device.sh" $DEV_DIR/ >/dev/null 2>&1 || true
  exec adb shell "sh $DEV_DIR/telemetry_device.sh ${TELEMETRY_S:-2}" > "$1" 2>/dev/null
}

# Fails unless the phone has $1 (or MIN_MEM_MB) MB available; waits up to 60 s for the previous run's
# memory to come back. Genie takes ~6 GB while loading: a start with 6.3 GB available dropped to 454 MB,
# froze the whole phone for ~80 s (2026-12-12) and made Android kill ~20 background apps.
rm10_check_mem() {
  local need=${MIN_MEM_MB:-${1:-4500}} have i
  for i in $(seq 1 12); do
    have=$(( $(adb shell "grep MemAvailable /proc/meminfo" | tr -dc 0-9) / 1024 ))
    [ "$have" -lt "$need" ] || return 0
    sleep 5
  done
  echo "  only ${have} MB available, need ${need} MB: close background apps on the phone" >&2; return 1
}

# Background watchdog: kills processes matching $1 on the phone if the battery
# reaches BATT_ABORT_C, and creates the file $2 so the runner knows.
# Must survive the caller's `set -e`: pkill fails when nothing matches (e.g. the battery is
# still at the limit from an earlier run), and that used to end the watchdog silently.
# Flags the run only when it really killed something.
# Usage: rm10_watchdog llama-bench "$out/ABORTED" & WD=$!; ...; kill $WD
rm10_watchdog() {
  local pattern=$1 flag=$2 st hr bt age pct
  while :; do
    read -r st hr bt age pct < <(rm10_state)
    if [ "$pct" -ge 0 ] && [ "$pct" -lt "$BATT_MIN_PCT" ]; then
      if adb shell "pkill -x $pattern" >/dev/null 2>&1; then
        echo "battery ${pct}% < ${BATT_MIN_PCT}%: killed $pattern at $(date -Is)" >> "$flag"
        echo "  WATCHDOG: battery ${pct}%, benchmark killed" >&2
      fi
    fi
    if python3 -c "import sys; sys.exit(not ($bt >= $BATT_ABORT_C))"; then
      if adb shell "pkill -x $pattern" >/dev/null 2>&1; then
        echo "battery ${bt}C >= ${BATT_ABORT_C}C: killed $pattern at $(date -Is)" >> "$flag"
        echo "  WATCHDOG: battery ${bt}C, benchmark killed" >&2
      fi
    fi
    sleep 3
  done
}

# RedMagic performance/fan state as JSON (NubiaperformanceMode is per app: the
# bench host's entry is what applies while it is in front; 300 seen in Rise mode).
rm10_mode_json() {
  local perf fanm fanmode scene game
  perf=$(adb shell settings get global NubiaperformanceMode | tr ',' '\n' | grep '^dev.rm10.benchhost+' | cut -d+ -f2 | tr -d '\r')
  fanm=$(adb shell settings get system fan_state_of_manual | tr -d '\r')
  fanmode=$(adb shell settings get system fan_state_of_mode | tr -d '\r')
  scene=$(adb shell settings get system nubia_game_scene_package_name | tr -d '\r')
  game=$(adb shell settings get system game_mode_on_off | tr -d '\r')
  printf '{"benchhost_perf_mode":"%s","fan_manual":"%s","fan_mode":"%s","game_scene_pkg":"%s","game_mode_on_off":"%s","usb_powered":"%s"}\n' \
    "$perf" "$fanm" "$fanmode" "$scene" "$game" \
    "$(adb shell dumpsys battery | grep -m1 'USB powered' | awk '{print $3}' | tr -d '\r')"
}
