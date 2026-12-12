#!/usr/bin/env bash
# llama.cpp baseline on the phone with llama-bench, cooldown-gated.
#
#   tools/bench/llamacpp.sh <variant> <model.gguf> [label]
#     variant: a build in build/llamacpp-<variant> (cpu, cpu-kleidi, ...), or an installed
#              shared-library package in build/llamacpp-<variant>-pkg (hexagon)
#   Env: THREADS="2:c0 4:f0 6:fc 8:ff"  thread-count:cpu-mask pairs to sweep
#          (cpu6-7 = prime, cpu0-5 = performance; masks are hex)
#        TESTS="pp512 pp2048 tg128 tg512"  REPS=5
#        BENCH_EXTRA="--device HTP0 -ngl 99 -fa on -ub 1024"  extra llama-bench flags
#        BENCH_ENV="GGML_HEXAGON_MM_SELECT=2"                 extra environment on the phone
#        Thermal limits: see tools/adb/thermal.sh (BATT_ABORT_C, BATT_RESUME_C, COOL_HEADROOM)
#
# Each repetition is its own llama-bench call (-r 1). Before every call the
# runner waits for thermal status 0, low headroom and a cool battery, so each
# rep starts from the same state (plan section 5). A watchdog kills the run if
# the battery reaches BATT_ABORT_C.
#
# Output: results/llamacpp/<variant>-<model>-<label>-<ts>/ with one JSON per rep,
# the bench-host thermal log, RedMagic mode/fan state, and summary.json.
set -euo pipefail
source "$(dirname "$0")/../adb/common.sh"
source "$(dirname "$0")/../adb/thermal.sh"
variant=${1:?variant}; model=${2:?model.gguf}; label=${3:-run}
THREADS=${THREADS:-"2:c0 4:f0 6:fc 8:ff"}; TESTS=${TESTS:-"pp512 pp2048 tg128 tg512"}; REPS=${REPS:-5}
BIN=$ROOT/build/llamacpp-$variant/bin
STRIP=${ANDROID_NDK_HOME:-$HOME/Android/Sdk/ndk/28.2.13676358}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip
D=$DEV_DIR/llamacpp-$variant; M=$DEV_DIR/models
mname=$(basename "$model" .gguf)
out="$ROOT/results/llamacpp/$variant-$mname-$label-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"

# Binaries (stripped copy) and model, pushed only when missing or changed.
adb shell mkdir -p $D $M
mkdir -p "$ROOT/build/stripped/$variant"
PKG=$ROOT/build/llamacpp-$variant-pkg
if [ -d "$PKG" ]; then
  adb push "$PKG"/bin/llama-{bench,completion,perplexity} "$PKG"/lib/*.so $D/ >/dev/null
else
  for b in llama-bench llama-completion llama-perplexity llama-tokenize; do
    "$STRIP" -o "$ROOT/build/stripped/$variant/$b" "$BIN/$b"
    adb push "$ROOT/build/stripped/$variant/$b" $D/ >/dev/null
  done
fi
adb shell chmod 755 "$D/*"
local_size=$(stat -c%s "$model")
remote_size=$(adb shell "stat -c%s $M/$(basename "$model") 2>/dev/null" || true)
[ "$remote_size" = "$local_size" ] || { echo "pushing model ($((local_size>>20)) MB)"; adb push "$model" $M/ >/dev/null; }

rm10_ensure_benchhost
adb shell "dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo" > "$out/device_state_start.txt"
rm10_mode_json > "$out/mode_start.json"
cat "$out/mode_start.json"
(cd "$ROOT/native/engines/llamacpp/llama.cpp" && git rev-parse HEAD) > "$out/llamacpp_commit.txt"
echo "BENCH_EXTRA=${BENCH_EXTRA:-} BENCH_ENV=${BENCH_ENV:-}" > "$out/flags.txt"
adb logcat -c; sleep 2

rm10_watchdog llama-bench "$out/ABORTED" & WD=$!
trap 'kill $WD 2>/dev/null; adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" 2>/dev/null || true' EXIT

for tm in $THREADS; do
  t=${tm%%:*}; mask=${tm##*:}
  for test in $TESTS; do
    n=${test#??}
    case $test in pp*) args="-p $n -n 0" ;; tg*) args="-p 0 -n $n" ;; *) echo "bad test $test" >&2; exit 1 ;; esac
    for r in $(seq 1 "$REPS"); do
      rm10_wait_cool || { echo "aborting: could not cool down" >&2; exit 1; }
      read -r st hr bt age _pct < <(rm10_state)
      printf '%-7s t=%s mask=0x%s rep %s/%s  (start: status=%s headroom=%s battery=%sC)\n' \
        "$test" "$t" "$mask" "$r" "$REPS" "$st" "$hr" "$bt"
      f="$out/t$t-$mask-$test-r$r"
      echo "{\"start_status\":$st,\"start_headroom\":$hr,\"start_battery_c\":$bt}" > "$f.start.json"
      adb shell "cd $D && LD_LIBRARY_PATH=$D ADSP_LIBRARY_PATH=$D ${BENCH_ENV:-} ./llama-bench -m $M/$(basename "$model") $args -r 1 \
          -t $t -C 0x$mask --cpu-strict 1 --poll 50 ${BENCH_EXTRA:-} -o json" > "$f.json" 2> "$f.err" \
        || echo "  failed, see $(basename "$f").err"
      if [ -f "$out/ABORTED" ]; then echo "aborted by battery watchdog" >&2; exit 2; fi
    done
  done
done

rm10_mode_json > "$out/mode_end.json"
adb shell "dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo" > "$out/device_state_end.txt"
adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" || true
python3 "$ROOT/tools/bench/summarize_llamacpp.py" "$out"
