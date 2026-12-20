#!/usr/bin/env bash
# Cold-start, multi-turn and sustained tests with native/bench tools, cooldown-gated.
#   tools/bench/session.sh <mode> <engine...>
#     mode:   cold | cold-cached | multiturn | sustained   (scenarios: native/bench/session_common.h)
#             cold evicts the model files from the page cache first; cold-cached leaves them in.
#     engine: cpu opencl hexagon hexagon-careful genie ours
#   Env: REPS (default 5; sustained 1)  SECONDS_SUSTAINED=600  LABEL=  + limits in tools/adb/thermal.sh
# Needs tools/build_session.sh, and tools/bench/{llamacpp,genie}.sh run once (they push engines + models).
# Output: results/session/<mode>-<engine>[-label]-<ts>/r<N>.jsonl, thermal log, telemetry.csv (clocks, throttling, temperatures), summary.json.
set -euo pipefail
source "$(dirname "$0")/../adb/common.sh"
source "$(dirname "$0")/../adb/thermal.sh"
mode=${1:?mode}; shift
case $mode in cold|cold-cached|multiturn) REPS=${REPS:-5} ;; sustained) REPS=${REPS:-1} ;; *) echo "bad mode" >&2; exit 1 ;; esac
tool=${mode%-cached}; SUS=${SECONDS_SUSTAINED:-600}
S=$DEV_DIR/session; M=$DEV_DIR/models/Qwen3-4B-Instruct-2507-Q4_0.gguf
MRM=$DEV_DIR/models/Qwen3-4B-Instruct-2507-Q4_0.rm10
MD=$DEV_DIR/genie/qwen3_4b_instruct_2507-genie-w4a16-qualcomm_snapdragon_8_elite_for_galaxy; GL=$DEV_DIR/genie/lib
BASECFG=$ROOT/native/engines/genie/qwen3-4b-greedy.json
adb shell mkdir -p $S; adb push "$ROOT"/build/session/* "$ROOT/native/engines/genie/tokens/pp2048.txt" $S/ >/dev/null
[ ! -f "$ROOT/build/android/ours_session" ] || adb push "$ROOT/build/android/ours_session" $S/ >/dev/null
for so in libggml.so libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v79.so; do
  [ ! -f "$ROOT/build/llamacpp-hexagon-pkg/lib/$so" ] || adb push "$ROOT/build/llamacpp-hexagon-pkg/lib/$so" $S/ >/dev/null
done
adb shell "chmod 755 $S/*"
rm10_ensure_benchhost; sleep 2

for eng in "$@"; do
  out="$ROOT/results/session/$mode-$eng${LABEL:+-$LABEL}-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"
  H=$DEV_DIR/llamacpp-hexagon; files=$M
  case $eng in
    cpu)     proc=llama_session-cpu; pre=""; args="$M $S/pp2048.txt -t 8 -C ff" ;;
    opencl)  proc=llama_session-opencl; pre=""; args="$M $S/pp2048.txt -t 2 -C c0 -ngl 99" ;;
    hexagon|hexagon-careful) proc=llama_session-hexagon
      pre="LD_LIBRARY_PATH=$H ADSP_LIBRARY_PATH=$H GGML_HEXAGON_MM_SELECT=3"
      [ $eng = hexagon ] || pre="$pre GGML_HEXAGON_MM_FWHT=2"
      args="$M $S/pp2048.txt -t 6 -C fc -dev HTP0 -ngl 99 -fa on -ub 2048" ;;
    genie)   proc=genie_session; pre="LD_LIBRARY_PATH=$GL ADSP_LIBRARY_PATH=$GL"
      files=$(adb shell "ls $MD/part*.bin" | tr -d '\r' | tr '\n' ' ')
      python3 - "$BASECFG" "$out/config.json" "$tool" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c["dialog"]["max-num-tokens"] = {"cold": 8, "multiturn": 128, "sustained": 1024}[sys.argv[3]]
c["dialog"]["context"]["eos-token"] = 151935  # unused id: always generate the full count
json.dump(c, open(sys.argv[2], "w"), indent=2)
PY
      adb push "$out/config.json" $MD/config-session.json >/dev/null
      args="config-session.json $S/pp2048.txt" ;;
    ours)    proc=ours_session; pre="LD_LIBRARY_PATH=$S ADSP_LIBRARY_PATH=$S${OURS_ENV:+ $OURS_ENV}"; files=$MRM; args="$MRM $S/pp2048.txt -td ${OURS_TD:-6} -tp ${OURS_TP:-8}" ;;
    *) echo "unknown engine $eng" >&2; exit 1 ;;
  esac
  [ $tool != sustained ] || args="$args -s $SUS"
  echo "$pre $proc $tool $args" > "$out/command.txt"
  rm10_mode_json > "$out/mode_start.json"
  adb shell "dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo" > "$out/device_state_start.txt"
  adb logcat -c; sleep 2
  rm10_watchdog "${proc:0:15}" "$out/ABORTED" & WD=$!     # comm is truncated to 15 chars
  rm10_telemetry "$out/telemetry.csv" & TM=$!
  trap 'kill $WD $TM 2>/dev/null || true' EXIT
  for r in $(seq 1 "$REPS"); do
    rm10_wait_cool || { echo "aborting: could not cool down" >&2; exit 1; }
    rm10_check_mem $([ $eng = genie ] && echo 6500 || echo 3800) || exit 1
    read -r st hr bt _age _pct < <(rm10_state)
    echo "$mode $eng rep $r/$REPS (start: status=$st headroom=$hr battery=${bt}C)"
    t0=$(adb shell 'echo ${EPOCHREALTIME%????}' | tr -d '\r')
    echo "{\"start_status\":$st,\"start_headroom\":$hr,\"start_battery_c\":$bt,\"unix\":${t0:-$(date +%s)}}" > "$out/r$r.start.json"
    [ $mode != cold ] || adb shell "$S/evict $files" > "$out/r$r.evict.txt"
    rc=0
    adb shell "cd $MD && export $pre RM10_T0=\$(date +%s%N); exec $S/$proc $tool $args" > "$out/r$r.jsonl" 2> "$out/r$r.err" || rc=$?
    t1=$(adb shell 'echo ${EPOCHREALTIME%????}' 2>/dev/null | tr -d '\r') || t1=$(date +%s)
    echo "{\"exit_code\":$rc,\"unix\":${t1:-$(date +%s)}}" > "$out/r$r.end.json"
    [ $rc -eq 0 ] || [ -f "$out/ABORTED" ] || echo "  stopped early (exit $rc, no error text usually means the USB link dropped), see $out/r$r.err"
    [ ! -f "$out/ABORTED" ] || { echo "  battery watchdog: $(head -1 "$out/ABORTED")"; break; }
  done
  kill $WD $TM 2>/dev/null || true
  adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" || true
  python3 "$ROOT/tools/bench/summarize_session.py" "$out"
done
