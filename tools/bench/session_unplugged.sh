#!/usr/bin/env bash
# Detached / unplugged benchmark runner for RedMagic 10 Pro.
# Stages and launches benchmarks on the phone with an on-device watchdog (hard-capped at 44 C)
# and on-device telemetry + BenchHost logcat so the USB cable can be unplugged (no charging heat,
# no USB dropouts, real battery energy-per-token).
#
# Usage:
#   tools/bench/session_unplugged.sh start <mode> <engine...>
#     mode:   cold | cold-cached | multiturn | sustained
#     engine: cpu opencl hexagon hexagon-careful genie ours
#   tools/bench/session_unplugged.sh status [run_id]
#   tools/bench/session_unplugged.sh pull [run_id|--all] [--clean]
#   tools/bench/session_unplugged.sh stop
#
# Env (for start):
#   REPS                 default 5 (sustained: 1)
#   SECONDS_SUSTAINED    default 600
#   LABEL                optional tag appended to folder name (default "unplugged" when WAIT_UNPLUG=1)
#   WAIT_UNPLUG          1 (default): wait for USB unplug before starting; 0: start detached immediately
#   WAIT_UNPLUG_S        default 180 (seconds to wait for unplug)
#   SETTLE_S             default 3 (seconds to settle after unplug)
#   IDLE_SAMPLE_S        default 10 (seconds of idle baseline power before rep 1; 0 to disable)
#   TELEMETRY_S          default 2
#   BATT_ABORT_C         default 44 (hard-capped at 44 C)
#   BATT_RESUME_C        default 37
#   BATT_MIN_PCT         default 15
#   COOL_HEADROOM        default 0.65
#   COOL_TIMEOUT_S       default 1800
#   MIN_MEM_MB           override per-engine default (genie: 6500, llama.cpp: 3800)
#   NOTIFY               1 (default): post Android notification when done
set -euo pipefail
source "$(dirname "$0")/../adb/common.sh"
source "$(dirname "$0")/../adb/thermal.sh"

UNPLUG_DIR=$DEV_DIR/unplugged
BATCH_FILE=$UNPLUG_DIR/ACTIVE_BATCH

cmd=${1:?usage: session_unplugged.sh start|status|pull|stop ...}; shift

is_batch_running() {
  local pid
  pid=$(adb shell "cat $BATCH_FILE.pid 2>/dev/null" | tr -d '\r')
  [ -n "$pid" ] && adb shell "kill -0 $pid 2>/dev/null"
}

cmd_start() {
  local mode=${1:?mode (cold|cold-cached|multiturn|sustained)}; shift
  [ $# -ge 1 ] || { echo "specify at least one engine (cpu|opencl|hexagon|hexagon-careful|genie)" >&2; exit 1; }
  local REPS_EFF tool SUS LABEL_EFF
  local _wait_unplug=${WAIT_UNPLUG:-1}
  local _wait_unplug_s=${WAIT_UNPLUG_S:-180}
  local _settle_s=${SETTLE_S:-3}
  local _idle_sample_s=${IDLE_SAMPLE_S:-10}
  local _telemetry_s=${TELEMETRY_S:-2}
  local _notify=${NOTIFY:-1}
  case $mode in
    cold|cold-cached|multiturn) REPS_EFF=${REPS:-5} ;;
    sustained) REPS_EFF=${REPS:-1} ;;
    *) echo "bad mode: $mode" >&2; exit 1 ;;
  esac
  tool=${mode%-cached}
  SUS=${SECONDS_SUSTAINED:-600}
  if [ "${LABEL+x}" = "x" ]; then
    LABEL_EFF=$LABEL
  elif [ "$_wait_unplug" = "1" ]; then
    LABEL_EFF="unplugged"
  else
    LABEL_EFF="detached"
  fi

  if is_batch_running; then
    echo "A detached batch is already running on the phone. Check 'status' or 'stop' first." >&2
    exit 1
  fi

  local S=$DEV_DIR/session M=$DEV_DIR/models/Qwen3-4B-Instruct-2507-Q4_0.gguf
  local MRM=$DEV_DIR/models/Qwen3-4B-Instruct-2507-Q4_0.rm10
  local MD=$DEV_DIR/genie/qwen3_4b_instruct_2507-genie-w4a16-qualcomm_snapdragon_8_elite_for_galaxy
  local GL=$DEV_DIR/genie/lib
  local BASECFG=$ROOT/native/engines/genie/qwen3-4b-greedy.json

  adb shell "mkdir -p $S $UNPLUG_DIR"
  adb push "$ROOT"/build/session/* "$ROOT/native/engines/genie/tokens/pp2048.txt" "$S/" >/dev/null
  [ ! -f "$ROOT/build/android/ours_session" ] || adb push "$ROOT/build/android/ours_session" "$S/" >/dev/null
  for so in libggml.so libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v79.so; do
    [ ! -f "$ROOT/build/llamacpp-hexagon-pkg/lib/$so" ] || adb push "$ROOT/build/llamacpp-hexagon-pkg/lib/$so" "$S/" >/dev/null
  done
  adb push "$ROOT/tools/adb/telemetry_device.sh" "$ROOT/tools/adb/session_device.sh" "$DEV_DIR/" >/dev/null
  adb shell "chmod 755 $S/* $DEV_DIR/telemetry_device.sh $DEV_DIR/session_device.sh"

  rm10_ensure_benchhost; sleep 2
  read -r st hr bt _age pct < <(rm10_state)
  echo "Phone ready: status=$st headroom=$hr battery=${bt}C (${pct}%), watchdog limit=${BATT_ABORT_C}C (min ${BATT_MIN_PCT}%)"
  if [ "$_wait_unplug" = "1" ] && [ "$pct" -ge 0 ] && [ "$pct" -lt 50 ]; then
    echo "  note: battery is ${pct}% (< 50% recommended in PLAN.md for unplugged runs)" >&2
  fi

  local ts run_dirs=()
  ts=$(date +%Y%m%d-%H%M%S)
  STAGE_TMP=$(mktemp -d)
  trap 'rm -rf "${STAGE_TMP:-}"' EXIT

  for eng in "$@"; do
    local run_id="$mode-$eng${LABEL_EFF:+-$LABEL_EFF}-$ts"
    local rdir="$UNPLUG_DIR/$run_id"
    local H=$DEV_DIR/llamacpp-hexagon
    local proc pre args files=$M min_mem
    case $eng in
      cpu)
        proc=llama_session-cpu; pre=""; args="$M $S/pp2048.txt -t 8 -C ff"
        min_mem=${MIN_MEM_MB:-3800} ;;
      opencl)
        proc=llama_session-opencl; pre=""; args="$M $S/pp2048.txt -t 2 -C c0 -ngl 99"
        min_mem=${MIN_MEM_MB:-3800} ;;
      hexagon|hexagon-careful)
        proc=llama_session-hexagon
        pre="LD_LIBRARY_PATH=$H ADSP_LIBRARY_PATH=$H GGML_HEXAGON_MM_SELECT=3"
        [ "$eng" = hexagon ] || pre="$pre GGML_HEXAGON_MM_FWHT=2"
        args="$M $S/pp2048.txt -t 6 -C fc -dev HTP0 -ngl 99 -fa on -ub 2048"
        min_mem=${MIN_MEM_MB:-3800} ;;
      genie)
        proc=genie_session; pre="LD_LIBRARY_PATH=$GL ADSP_LIBRARY_PATH=$GL"
        files=$(adb shell "ls $MD/part*.bin" | tr -d '\r' | tr '\n' ' ')
        python3 - "$BASECFG" "$STAGE_TMP/config-$eng.json" "$tool" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c["dialog"]["max-num-tokens"] = {"cold": 8, "multiturn": 128, "sustained": 1024}[sys.argv[3]]
c["dialog"]["context"]["eos-token"] = 151935
json.dump(c, open(sys.argv[2], "w"), indent=2)
PY
        adb push "$STAGE_TMP/config-$eng.json" "$MD/config-session.json" >/dev/null
        args="config-session.json $S/pp2048.txt"
        min_mem=${MIN_MEM_MB:-6500} ;;
      ours)
        proc=ours_session
        pre="LD_LIBRARY_PATH=$S ADSP_LIBRARY_PATH=$S${OURS_ENV:+ $OURS_ENV}"
        files=$MRM
        args="$MRM $S/pp2048.txt -td ${OURS_TD:-6} -tp ${OURS_TP:-8}"
        min_mem=${MIN_MEM_MB:-3200} ;;
      *) echo "unknown engine $eng" >&2; exit 1 ;;
    esac
    [ "$tool" != sustained ] || args="$args -s $SUS"

    # Check available memory upfront before unplugging (fail fast while cable is still in!)
    rm10_check_mem "$min_mem" || exit 1

    adb shell "mkdir -p $rdir"
    [ "$eng" != genie ] || adb push "$STAGE_TMP/config-$eng.json" "$rdir/config.json" >/dev/null

    echo "$pre $proc $tool $args" > "$STAGE_TMP/command-$eng.txt"
    adb push "$STAGE_TMP/command-$eng.txt" "$rdir/command.txt" >/dev/null

    # Write job.env with proper shell quoting
    RUN_ID="$run_id" MODE="$mode" TOOL="$tool" ENG="$eng" PROC="$proc" \
    REPS_VAL="$REPS_EFF" SUS="$SUS" MD="$MD" S="$S" PRE="$pre" ARGS="$args" \
    EVICT_FILES="$files" MIN_MEM_MB="$min_mem" BATT_ABORT_C="$BATT_ABORT_C" \
    BATT_RESUME_C="$BATT_RESUME_C" COOL_HEADROOM="$COOL_HEADROOM" \
    COOL_TIMEOUT_S="$COOL_TIMEOUT_S" BATT_MIN_PCT="$BATT_MIN_PCT" \
    WAIT_UNPLUG="$_wait_unplug" WAIT_UNPLUG_S="$_wait_unplug_s" \
    SETTLE_S="$_settle_s" IDLE_SAMPLE_S="$_idle_sample_s" \
    TELEMETRY_S="$_telemetry_s" NOTIFY="$_notify" \
    python3 - "$STAGE_TMP/job-$eng.env" <<'PY'
import os, shlex, sys
keys = [
    ("RUN_ID", "RUN_ID"), ("MODE", "MODE"), ("TOOL", "TOOL"), ("ENG", "ENG"),
    ("PROC", "PROC"), ("REPS", "REPS_VAL"), ("SUS", "SUS"), ("MD", "MD"),
    ("S", "S"), ("PRE", "PRE"), ("ARGS", "ARGS"), ("EVICT_FILES", "EVICT_FILES"),
    ("MIN_MEM_MB", "MIN_MEM_MB"), ("BATT_ABORT_C", "BATT_ABORT_C"),
    ("BATT_RESUME_C", "BATT_RESUME_C"), ("COOL_HEADROOM", "COOL_HEADROOM"),
    ("COOL_TIMEOUT_S", "COOL_TIMEOUT_S"), ("BATT_MIN_PCT", "BATT_MIN_PCT"),
    ("WAIT_UNPLUG", "WAIT_UNPLUG"), ("WAIT_UNPLUG_S", "WAIT_UNPLUG_S"),
    ("SETTLE_S", "SETTLE_S"), ("IDLE_SAMPLE_S", "IDLE_SAMPLE_S"),
    ("TELEMETRY_S", "TELEMETRY_S"), ("NOTIFY", "NOTIFY"),
]
with open(sys.argv[1], "w") as f:
    for dst, src in keys:
        f.write(f"{dst}={shlex.quote(os.environ.get(src, ''))}\n")
PY
    adb push "$STAGE_TMP/job-$eng.env" "$rdir/job.env" >/dev/null
    run_dirs+=("$rdir")
  done

  printf '%s\n' "${run_dirs[@]}" > "$STAGE_TMP/ACTIVE_BATCH"
  adb push "$STAGE_TMP/ACTIVE_BATCH" "$BATCH_FILE" >/dev/null
  adb shell "rm -f $UNPLUG_DIR/batch.log"

  # Launch detached on-device runner
  adb shell "setsid sh $DEV_DIR/session_device.sh $BATCH_FILE ${run_dirs[*]} </dev/null >/dev/null 2>&1 &"
  sleep 1
  local pid
  pid=$(adb shell "cat $BATCH_FILE.pid 2>/dev/null" | tr -d '\r')
  if [ -z "$pid" ] || ! adb shell "kill -0 $pid 2>/dev/null"; then
    echo "ERROR: detached runner failed to stay alive. Log:" >&2
    adb shell "cat $UNPLUG_DIR/batch.log 2>/dev/null" >&2 || true
    exit 1
  fi

  echo "Detached runner armed (phone PID $pid):"
  for rdir in "${run_dirs[@]}"; do
    echo "  - $(basename "$rdir")"
  done
  if [ "$_wait_unplug" = "1" ]; then
    echo ""
    echo ">>> UNPLUG USB NOW (within ${_wait_unplug_s}s). Keep the BenchHost screen in front."
    echo ">>> Run will start automatically ${_settle_s}s after unplugging (+ ${_idle_sample_s}s idle power sample)."
    echo ">>> When done (phone will notify), plug USB back in and run:"
    echo ">>>   tools/bench/session_unplugged.sh pull"
  else
    echo ""
    echo ">>> Running detached immediately (WAIT_UNPLUG=0). Check progress with:"
    echo ">>>   tools/bench/session_unplugged.sh status"
  fi
}

cmd_status() {
  local target=${1:-}
  if is_batch_running; then
    local pid
    pid=$(adb shell "cat $BATCH_FILE.pid 2>/dev/null" | tr -d '\r')
    echo "Active detached batch: PID $pid"
  else
    echo "Active detached batch: none"
  fi
  adb shell "
    for d in $UNPLUG_DIR/*; do
      [ -d \"\$d\" ] || continue
      name=\$(basename \"\$d\")
      [ -z \"$target\" ] || [ \"\$name\" = \"$target\" ] || continue
      st=\$(cat \"\$d/STATE\" 2>/dev/null || echo unknown)
      echo \"=== \$name : \$st ===\"
      [ -f \"\$d/ABORTED\" ] && echo \"  ABORTED: \$(head -n 1 \"\$d/ABORTED\")\"
      [ -f \"\$d/DONE\" ] && echo \"  DONE: \$(cat \"\$d/DONE\")\"
      last_j=\$(ls -t \"\$d\"/r*.jsonl 2>/dev/null | head -n 1)
      if [ -n \"\$last_j\" ] && [ -s \"\$last_j\" ]; then
        echo \"  latest \$(basename \"\$last_j\"): \$(tail -n 1 \"\$last_j\")\"
      fi
      if [ -s \"\$d/telemetry.csv\" ]; then
        echo \"  latest telemetry: \$(tail -n 1 \"\$d/telemetry.csv\")\"
      fi
    done
  " | tr -d '\r'
}

cmd_pull() {
  local clean=0 all=0 target=""
  for arg in "$@"; do
    case $arg in
      --clean) clean=1 ;;
      --all) all=1 ;;
      *) target=$arg ;;
    esac
  done
  local dirs
  if [ -n "$target" ]; then
    dirs="$target"
  elif [ "$all" = "1" ]; then
    dirs=$(adb shell "ls -1 $UNPLUG_DIR 2>/dev/null" | tr -d '\r')
  else
    # Pull all runs that have DONE marker (and aren't already pulled, or update them)
    dirs=$(adb shell "for d in $UNPLUG_DIR/*; do [ -f \"\$d/DONE\" ] && basename \"\$d\"; done" | tr -d '\r')
  fi
  if [ -z "$dirs" ]; then
    echo "No completed runs found in $UNPLUG_DIR (use 'status' to check running jobs, or '--all')."
    return 0
  fi
  local name
  for name in $dirs; do
    [ -n "$name" ] || continue
    case $name in ACTIVE_BATCH*|batch.log) continue ;; esac
    local remote="$UNPLUG_DIR/$name"
    local local_dir="$ROOT/results/session/$name"
    adb shell "[ -d '$remote' ]" 2>/dev/null || { echo "Not found on phone: $remote" >&2; continue; }
    mkdir -p "$local_dir"
    echo "Pulling $name -> results/session/$name"
    adb pull -a "$remote/." "$local_dir/" >/dev/null
    # Remove phone-only control/pid artifacts if any
    rm -f "$local_dir"/*.pid "$local_dir/STOP_BG"
    python3 "$ROOT/tools/bench/summarize_session.py" "$local_dir"
    if [ "$clean" = "1" ]; then
      adb shell "rm -rf '$remote'"
    fi
  done
}

cmd_stop() {
  local pid
  pid=$(adb shell "cat $BATCH_FILE.pid 2>/dev/null" | tr -d '\r')
  if [ -n "$pid" ] && adb shell "kill -0 $pid 2>/dev/null"; then
    echo "Stopping detached runner PID $pid..."
    adb shell "kill -TERM $pid 2>/dev/null || true"
    sleep 2
    if adb shell "kill -0 $pid 2>/dev/null"; then
      adb shell "kill -KILL $pid 2>/dev/null || true"
    fi
  else
    echo "No active batch PID found; checking for stray benchmark/logger processes..."
  fi
  # Safety net: clean up any stray child processes from unplugged dirs
  adb shell "
    for d in $UNPLUG_DIR/*; do
      [ -d \"\$d\" ] || continue
      for f in bench.pid watchdog.pid telemetry.pid logcat.pid; do
        [ -f \"\$d/\$f\" ] || continue
        p=\$(cat \"\$d/\$f\" 2>/dev/null)
        [ -n \"\$p\" ] && kill \"\$p\" 2>/dev/null || true
        rm -f \"\$d/\$f\"
      done
    done
    rm -f $BATCH_FILE $BATCH_FILE.pid
  "
  echo "Stopped."
}

case $cmd in
  start)  cmd_start "$@" ;;
  status) cmd_status "$@" ;;
  pull)   cmd_pull "$@" ;;
  stop)   cmd_stop "$@" ;;
  *) echo "unknown command: $cmd (use start|status|pull|stop)" >&2; exit 1 ;;
esac
