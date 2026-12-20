#!/system/bin/sh
# Runs ON the phone (mksh, no root), completely detached from USB/adb via setsid.
# Executes one or more staged session run directories sequentially, with:
#   - optional wait-for-USB-unplug + settle + idle baseline power window
#   - on-device telemetry (telemetry_device.sh) + streaming BenchHost logcat
#   - on-device battery watchdog (hard-capped at 44.0 C and BATT_MIN_PCT)
#   - on-device cooldown + memory checks before each rep
#   - Android notification when finished or aborted
#
# Usage (launched by tools/bench/session_unplugged.sh):
#   setsid sh /data/local/tmp/rm10/session_device.sh <batch_file> <run_dir1> [run_dir2 ...]
P=/sys/class/power_supply/battery
DEV_DIR=/data/local/tmp/rm10
BATCH_FILE=$1; shift

log() {
  local ts=${EPOCHREALTIME%.*}
  local msg="[$(date '+%H:%M:%S' 2>/dev/null || echo "$ts")] $*"
  [ -n "${CUR_DIR:-}" ] && echo "$msg" >> "$CUR_DIR/runner.log"
  [ -n "${BATCH_LOG:-}" ] && echo "$msg" >> "$BATCH_LOG"
}

set_state() {
  [ -n "${CUR_DIR:-}" ] && echo "$1" > "$CUR_DIR/STATE"
}

read_sys() {
  local v=
  read -r v < "$1" 2>/dev/null || true
  echo "${v:-0}"
}

fmt_dc() {
  local d=$1 sign=""
  if [ "$d" -lt 0 ]; then sign="-"; d=$((-d)); fi
  echo "${sign}$((d / 10)).$((d % 10))"
}

is_unplugged() {
  dumpsys battery 2>/dev/null | awk '
    /USB powered:/      { seen = 1; if ($3 != "false") bad = 1 }
    /AC powered:/       { if ($3 != "false") bad = 1 }
    /Wireless powered:/ { if ($3 != "false") bad = 1 }
    /Dock powered:/     { if ($3 != "false") bad = 1 }
    END { exit ((seen && !bad) ? 0 : 1) }
  '
}

usb_powered_str() {
  if is_unplugged; then echo "false"; else echo "true"; fi
}

ensure_benchhost() {
  if ! dumpsys activity activities 2>/dev/null | grep -q 'topResumedActivity=.*dev.rm10.benchhost'; then
    am start -n dev.rm10.benchhost/android.app.NativeActivity >/dev/null 2>&1 || true
    sleep 3
  fi
}

mode_json() {
  local perf fanm fanmode scene game usb
  perf=$(settings get global NubiaperformanceMode 2>/dev/null | tr ',' '\n' | grep '^dev.rm10.benchhost+' | cut -d+ -f2 | tr -d '\r')
  fanm=$(settings get system fan_state_of_manual 2>/dev/null | tr -d '\r')
  fanmode=$(settings get system fan_state_of_mode 2>/dev/null | tr -d '\r')
  scene=$(settings get system nubia_game_scene_package_name 2>/dev/null | tr -d '\r')
  game=$(settings get system game_mode_on_off 2>/dev/null | tr -d '\r')
  usb=$(usb_powered_str)
  printf '{"benchhost_perf_mode":"%s","fan_manual":"%s","fan_mode":"%s","game_scene_pkg":"%s","game_mode_on_off":"%s","usb_powered":"%s"}\n' \
    "$perf" "$fanm" "$fanmode" "$scene" "$game" "$usb"
}

read_benchhost_state() {
  local line now_s
  now_s=${EPOCHREALTIME%.*}
  BH_STATUS=-1; BH_HEADROOM=-1; BH_AGE=9999
  line=$(tail -n 30 "$CUR_DIR/benchhost_log.txt" 2>/dev/null | grep 'thermal_status' | tail -n 1)
  if [ -n "$line" ]; then
    eval "$(echo "$line" | awk -v now="$now_s" '
      {
        st = -1; hr = -1; ux = 0
        if (match($0, /"thermal_status":[0-9-]+/)) { st = substr($0, RSTART+17, RLENGTH-17) }
        if (match($0, /"headroom10s":[0-9.-]+/))   { hr = substr($0, RSTART+14, RLENGTH-14) }
        if (match($0, /"unix":[0-9.]+/))           { ux = int(substr($0, RSTART+7, RLENGTH-7)) }
        age = (ux > 0) ? (now - ux) : 9999
        printf "BH_STATUS=%s BH_HEADROOM=%s BH_AGE=%d\n", st, hr, age
      }
    ')"
  fi
  if [ "$BH_AGE" -gt 10 ]; then
    line=$(logcat -d -s RM10:I -t 30 2>/dev/null | grep 'thermal_status' | tail -n 1)
    if [ -n "$line" ]; then
      eval "$(echo "$line" | awk -v now="$now_s" '
        {
          st = -1; hr = -1; ux = 0
          if (match($0, /"thermal_status":[0-9-]+/)) { st = substr($0, RSTART+17, RLENGTH-17) }
          if (match($0, /"headroom10s":[0-9.-]+/))   { hr = substr($0, RSTART+14, RLENGTH-14) }
          if (match($0, /"unix":[0-9.]+/))           { ux = int(substr($0, RSTART+7, RLENGTH-7)) }
          age = (ux > 0) ? (now - ux) : 9999
          printf "BH_STATUS=%s BH_HEADROOM=%s BH_AGE=%d\n", st, hr, age
        }
      ')"
    fi
  fi
}

check_mem_mb() {
  local need=$1 i have
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
    have=$(awk '/^MemAvailable:/ { print int($2 / 1024); exit }' /proc/meminfo 2>/dev/null)
    have=${have:-0}
    if [ "$have" -ge "$need" ]; then
      return 0
    fi
    if [ "$i" = "1" ] || [ "$i" = "6" ]; then
      log "only ${have} MB available (need ${need} MB); running am kill-all to reclaim cached apps"
      am kill-all >/dev/null 2>&1 || true
    fi
    sleep 5
  done
  log "ERROR: only ${have} MB available, need ${need} MB"
  return 1
}

wait_cool() {
  local start_s=${EPOCHREALTIME%.*} elapsed bt_dc pct ok_hr
  set_state "cooling"
  while :; do
    bt_dc=$(read_sys "$P/temp")
    pct=$(read_sys "$P/capacity")
    if [ "$pct" -ge 0 ] && [ "$pct" -lt "$BATT_MIN_PCT" ]; then
      log "ABORT cooldown: battery ${pct}% < ${BATT_MIN_PCT}%"
      echo "battery ${pct}% < ${BATT_MIN_PCT}% during cooldown at $(date '+%Y-%m-%dT%H:%M:%S' 2>/dev/null)" > "$CUR_DIR/ABORTED"
      return 2
    fi
    read_benchhost_state
    if [ "$BH_AGE" -gt 15 ]; then
      log "benchhost log stale (${BH_AGE}s); ensuring benchhost is foreground"
      ensure_benchhost
      sleep 2
      read_benchhost_state
    fi
    ok_hr=0
    if [ "$BH_STATUS" = "0" ] && awk -v hr="$BH_HEADROOM" -v lim="$COOL_HEADROOM" 'BEGIN { exit !(hr >= 0 && hr <= lim) }'; then
      ok_hr=1
    elif [ "$BH_STATUS" = "-1" ]; then
      # Fallback if BenchHost logcat is unavailable: gate on battery temp only.
      ok_hr=1
    fi
    if [ "$bt_dc" -le "$RESUME_DC" ] && [ "$ok_hr" = "1" ]; then
      log "cool ready: batt=$(fmt_dc "$bt_dc")C (${pct}%) status=$BH_STATUS headroom=$BH_HEADROOM"
      return 0
    fi
    elapsed=$(( ${EPOCHREALTIME%.*} - start_s ))
    if [ "$elapsed" -gt "$COOL_TIMEOUT_S" ]; then
      log "ERROR: still not cool after ${COOL_TIMEOUT_S}s (batt=$(fmt_dc "$bt_dc")C status=$BH_STATUS headroom=$BH_HEADROOM)"
      return 1
    fi
    set_state "cooling (batt=$(fmt_dc "$bt_dc")C status=$BH_STATUS hr=$BH_HEADROOM ${elapsed}s)"
    sleep 10
  done
}

watchdog_loop() {
  trap - EXIT INT TERM HUP
  local run_dir=$1 proc_short=$2 abort_dc=$3 min_pct=$4
  local bt_dc pct bpid killed reason
  while [ ! -f "$run_dir/STOP_BG" ]; do
    bt_dc=$(read_sys "$P/temp")
    pct=$(read_sys "$P/capacity")
    reason=""
    if [ "$pct" -ge 0 ] && [ "$pct" -lt "$min_pct" ]; then
      reason="battery ${pct}% < ${min_pct}%"
    elif [ "$bt_dc" -ge "$abort_dc" ]; then
      reason="battery $(fmt_dc "$bt_dc")C >= $(fmt_dc "$abort_dc")C"
    fi
    if [ -n "$reason" ]; then
      killed=0
      if [ -f "$run_dir/bench.pid" ]; then
        read -r bpid < "$run_dir/bench.pid" 2>/dev/null || bpid=""
        if [ -n "$bpid" ] && kill -0 "$bpid" 2>/dev/null; then
          # Write ABORTED before killing so a fast SIGTERM exit never races ahead of wait().
          echo "${reason}: killed ${proc_short} at $(date '+%Y-%m-%dT%H:%M:%S' 2>/dev/null)" >> "$run_dir/ABORTED"
          echo "[watchdog] ${reason}: killed ${proc_short}" >> "$run_dir/runner.log"
          kill -TERM "$bpid" 2>/dev/null || true
          sleep 1
          kill -KILL "$bpid" 2>/dev/null || true
          killed=1
        fi
      fi
      if [ "$killed" = "0" ] && pkill -0 -x "$proc_short" >/dev/null 2>&1; then
        echo "${reason}: killed ${proc_short} at $(date '+%Y-%m-%dT%H:%M:%S' 2>/dev/null)" >> "$run_dir/ABORTED"
        echo "[watchdog] ${reason}: killed ${proc_short}" >> "$run_dir/runner.log"
        pkill -x "$proc_short" >/dev/null 2>&1 || true
        killed=1
      fi
      if [ "$killed" = "1" ]; then
        exit 0
      fi
    fi
    sleep 2
  done
}

stop_bg() {
  local run_dir=$1 pid f
  touch "$run_dir/STOP_BG" 2>/dev/null || true
  # Use SIGKILL for our own background helpers: in Android mksh, sending SIGTERM to a
  # background subshell/shell causes mksh to forward SIGTERM to the whole process group.
  for f in bench.pid watchdog.pid telemetry.pid logcat.pid; do
    if [ -f "$run_dir/$f" ]; then
      read -r pid < "$run_dir/$f" 2>/dev/null || pid=""
      if [ -n "$pid" ]; then
        if [ "$f" = "bench.pid" ]; then
          kill -TERM "$pid" 2>/dev/null || true
          sleep 1
        fi
        kill -KILL "$pid" 2>/dev/null || true
      fi
      rm -f "$run_dir/$f"
    fi
  done
  rm -f "$run_dir/STOP_BG"
}

notify() {
  [ "${NOTIFY:-1}" = "1" ] || return 0
  cmd notification post -t "RM10 Bench" rm10_bench "$1" >/dev/null 2>&1 || true
}

BATCH_DIR=$(dirname "$BATCH_FILE")
BATCH_LOG="$BATCH_DIR/batch.log"
CUR_DIR=""
LOW_BATT_STOP=0
SUMMARY_PARTS=""

cleanup_all() {
  if [ -n "${CUR_DIR:-}" ]; then
    stop_bg "$CUR_DIR"
    if [ ! -f "$CUR_DIR/DONE" ]; then
      echo "{\"unix\":${EPOCHREALTIME%????},\"state\":\"interrupted\"}" > "$CUR_DIR/DONE"
      set_state "interrupted"
    fi
  fi
  rm -f "$BATCH_FILE"
}
trap cleanup_all EXIT
trap 'cleanup_all; exit 143' INT TERM HUP

# Load first job's wait-unplug settings
FIRST_DIR=$1
. "$FIRST_DIR/job.env"
WAIT_UNPLUG=${WAIT_UNPLUG:-1}
WAIT_UNPLUG_S=${WAIT_UNPLUG_S:-180}
SETTLE_S=${SETTLE_S:-3}

echo "$$" > "$BATCH_FILE.pid"
for d in "$@"; do
  echo "$$" > "$d/runner.pid"
  echo "queued" > "$d/STATE"
done

if [ "$WAIT_UNPLUG" = "1" ]; then
  CUR_DIR=$FIRST_DIR
  set_state "waiting_unplug"
  log "armed (pid $$): waiting up to ${WAIT_UNPLUG_S}s for USB to be unplugged"
  t_wait_start=${EPOCHREALTIME%.*}
  unplugged_ok=0
  while :; do
    if is_unplugged; then
      unplugged_ok=1
      break
    fi
    elapsed=$(( ${EPOCHREALTIME%.*} - t_wait_start ))
    if [ "$elapsed" -ge "$WAIT_UNPLUG_S" ]; then
      break
    fi
    set_state "waiting_unplug (${elapsed}/${WAIT_UNPLUG_S}s)"
    sleep 1
  done
  if [ "$unplugged_ok" != "1" ]; then
    log "TIMEOUT waiting for USB unplug after ${WAIT_UNPLUG_S}s"
    for d in "$@"; do
      echo "timeout_waiting_unplug" > "$d/STATE"
      echo "{\"unix\":${EPOCHREALTIME%????},\"state\":\"timeout_waiting_unplug\"}" > "$d/DONE"
    done
    notify "Timed out waiting for USB unplug (${WAIT_UNPLUG_S}s)"
    exit 1
  fi
  log "USB unplugged! Settling for ${SETTLE_S}s..."
  set_state "settling"
  sleep "$SETTLE_S"
fi

for RUN_DIR in "$@"; do
  CUR_DIR=$RUN_DIR
  if [ "$LOW_BATT_STOP" = "1" ]; then
    set_state "skipped_low_battery"
    echo "{\"unix\":${EPOCHREALTIME%????},\"state\":\"skipped_low_battery\"}" > "$RUN_DIR/DONE"
    continue
  fi

  . "$RUN_DIR/job.env"
  # Hard safety cap at 44.0 C (440 decidegrees C) — never exceed.
  ABORT_DC=$(awk -v c="${BATT_ABORT_C:-44}" 'BEGIN { d = int(c * 10 + 0.5); if (d > 440) d = 440; print d }')
  RESUME_DC=$(awk -v c="${BATT_RESUME_C:-37}" 'BEGIN { print int(c * 10 + 0.5) }')
  COOL_HEADROOM=${COOL_HEADROOM:-0.65}
  COOL_TIMEOUT_S=${COOL_TIMEOUT_S:-1800}
  BATT_MIN_PCT=${BATT_MIN_PCT:-15}
  TELEMETRY_S=${TELEMETRY_S:-2}
  IDLE_SAMPLE_S=${IDLE_SAMPLE_S:-10}
  PROC_SHORT=$(echo "$PROC" | cut -c1-15)

  log "=== starting $RUN_ID ($MODE $ENG, reps=$REPS, batt_abort=$(fmt_dc "$ABORT_DC")C, min_pct=${BATT_MIN_PCT}%) ==="
  ensure_benchhost

  # Snapshot device state & mode once unplugged (or immediately if WAIT_UNPLUG=0)
  mode_json > "$RUN_DIR/mode_start.json"
  { dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo; } > "$RUN_DIR/device_state_start.txt" 2>/dev/null

  # Start streaming BenchHost logcat and device telemetry (each in its own session/pgrp)
  rm -f "$RUN_DIR/STOP_BG"
  setsid logcat -s RM10:I -v epoch -T 1 </dev/null > "$RUN_DIR/benchhost_log.txt" 2>/dev/null &
  echo "$!" > "$RUN_DIR/logcat.pid"
  setsid sh "$DEV_DIR/telemetry_device.sh" "$TELEMETRY_S" </dev/null > "$RUN_DIR/telemetry.csv" 2>/dev/null &
  echo "$!" > "$RUN_DIR/telemetry.pid"
  sleep 2

  # Start on-device battery watchdog
  watchdog_loop "$RUN_DIR" "$PROC_SHORT" "$ABORT_DC" "$BATT_MIN_PCT" &
  echo "$!" > "$RUN_DIR/watchdog.pid"

  run_status="done"
  idle_done=0
  r=1
  while [ "$r" -le "$REPS" ]; do
    wait_cool
    wc_rc=$?
    if [ "$wc_rc" = "2" ]; then
      run_status="aborted"
      LOW_BATT_STOP=1
      break
    elif [ "$wc_rc" != "0" ]; then
      run_status="failed_cooldown"
      break
    fi

    # Brief idle baseline power window once cool (before rep 1)
    if [ "$idle_done" = "0" ] && [ "$IDLE_SAMPLE_S" -gt 0 ]; then
      idle_done=1
      set_state "idle_baseline (${IDLE_SAMPLE_S}s)"
      idle_t0=${EPOCHREALTIME%????}
      idle_cc0=$(read_sys "$P/charge_counter")
      log "sampling cool idle baseline for ${IDLE_SAMPLE_S}s..."
      sleep "$IDLE_SAMPLE_S"
      idle_t1=${EPOCHREALTIME%????}
      idle_cc1=$(read_sys "$P/charge_counter")
      printf '{"t0":%s,"t1":%s,"charge_counter_start_uah":%s,"charge_counter_end_uah":%s,"usb_powered":%s}\n' \
        "$idle_t0" "$idle_t1" "$idle_cc0" "$idle_cc1" "$(usb_powered_str)" > "$RUN_DIR/idle.json"
    fi

    if ! check_mem_mb "$MIN_MEM_MB"; then
      run_status="failed_memory"
      break
    fi

    ensure_benchhost
    read_benchhost_state
    bt_dc=$(read_sys "$P/temp")
    pct=$(read_sys "$P/capacity")
    cc0=$(read_sys "$P/charge_counter")
    t0=${EPOCHREALTIME%????}
    usb_start=$(usb_powered_str)

    set_state "running rep $r/$REPS"
    log "$MODE $ENG rep $r/$REPS (start: batt=$(fmt_dc "$bt_dc")C ${pct}% status=$BH_STATUS hr=$BH_HEADROOM usb=$usb_start)"
    printf '{"start_status":%s,"start_headroom":%s,"start_battery_c":%s,"start_battery_pct":%s,"charge_counter_uah":%s,"usb_powered":%s,"unix":%s}\n' \
      "$BH_STATUS" "$BH_HEADROOM" "$(fmt_dc "$bt_dc")" "$pct" "$cc0" "$usb_start" "$t0" > "$RUN_DIR/r$r.start.json"

    if [ "$MODE" = "cold" ] && [ -n "${EVICT_FILES:-}" ]; then
      "$S/evict" $EVICT_FILES > "$RUN_DIR/r$r.evict.txt" 2>&1 || true
    fi

    (
      cd "$MD" || exit 1
      [ -z "${PRE:-}" ] || eval "export $PRE"
      export RM10_T0=$(date +%s%N)
      exec "$S/$PROC" $TOOL $ARGS
    ) > "$RUN_DIR/r$r.jsonl" 2> "$RUN_DIR/r$r.err" &
    bpid=$!
    echo "$bpid" > "$RUN_DIR/bench.pid"
    wait "$bpid"
    rc=$?
    rm -f "$RUN_DIR/bench.pid"

    t1=${EPOCHREALTIME%????}
    bt_end_dc=$(read_sys "$P/temp")
    pct_end=$(read_sys "$P/capacity")
    cc1=$(read_sys "$P/charge_counter")
    usb_end=$(usb_powered_str)
    printf '{"exit_code":%d,"end_battery_c":%s,"end_battery_pct":%s,"charge_counter_uah":%s,"usb_powered":%s,"unix":%s}\n' \
      "$rc" "$(fmt_dc "$bt_end_dc")" "$pct_end" "$cc1" "$usb_end" "$t1" > "$RUN_DIR/r$r.end.json"

    log "rep $r/$REPS finished (rc=$rc, end: batt=$(fmt_dc "$bt_end_dc")C ${pct_end}%)"

    if [ -f "$RUN_DIR/ABORTED" ]; then
      run_status="aborted"
      log "watchdog triggered: $(head -n 1 "$RUN_DIR/ABORTED")"
      if grep -q '< ' "$RUN_DIR/ABORTED" 2>/dev/null; then
        LOW_BATT_STOP=1
      fi
      break
    fi
    r=$((r + 1))
  done

  stop_bg "$RUN_DIR"
  bt_fin_dc=$(read_sys "$P/temp")
  pct_fin=$(read_sys "$P/capacity")
  set_state "$run_status"
  printf '{"unix":%s,"state":"%s","end_battery_c":%s,"end_battery_pct":%s}\n' \
    "${EPOCHREALTIME%????}" "$run_status" "$(fmt_dc "$bt_fin_dc")" "$pct_fin" > "$RUN_DIR/DONE"
  log "=== finished $RUN_ID: $run_status (batt=$(fmt_dc "$bt_fin_dc")C ${pct_fin}%) ==="
  SUMMARY_PARTS="${SUMMARY_PARTS}${SUMMARY_PARTS:+, }${ENG}:${run_status}(${pct_fin}% $(fmt_dc "$bt_fin_dc")C)"
done

CUR_DIR=""
rm -f "$BATCH_FILE" "$BATCH_FILE.pid"
notify "Finished: ${SUMMARY_PARTS}"
