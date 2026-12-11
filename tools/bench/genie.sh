#!/usr/bin/env bash
# Qualcomm Genie (QAIRT) baseline on the phone with genie-t2t-run, cooldown-gated.
#
#   tools/bench/genie.sh <bundle_dir> <base_config.json> [label]
#     bundle_dir: an AI Hub Genie bundle (part*_of_*.bin, tokenizer.json, htp_backend_ext_config.json)
#     base_config: greedy dialog config, e.g. native/engines/genie/qwen3-4b-greedy.json
#   Env: TESTS="pp512 pp2048 tg128 tg512"  REPS=5  QAIRT=~/qairt/qairt/2.51.0.260929
#        Thermal limits: see tools/adb/thermal.sh
#
# pp<N>: N real-text tokens from native/engines/genie/tokens/pp<N>.txt, max-num-tokens 1
#        (generation stops right after prefill); rate = Genie's prompt-processing-rate.
# tg<N>: 1-token prompt, max-num-tokens N, eos-token set to an unused id so exactly N
#        tokens are generated; rate = Genie's token-generation-rate.
# Each rep is a fresh genie-t2t-run process (model load included, reported separately
# as init_time). Output: results/genie/<bundle>-<label>-<ts>/ with Genie's profile JSON
# per rep, thermal log, mode state and summary.json.
set -euo pipefail
source "$(dirname "$0")/../adb/common.sh"
source "$(dirname "$0")/../adb/thermal.sh"
bundle=${1:?bundle_dir}; base=${2:?base_config.json}; label=${3:-run}
TESTS=${TESTS:-"pp512 pp2048 tg128 tg512"}; REPS=${REPS:-5}
QAIRT=${QAIRT:-$HOME/qairt/qairt/2.51.0.260929}
TOK=$ROOT/native/engines/genie/tokens
G=$DEV_DIR/genie; bname=$(basename "$bundle"); MD=$G/$bname
out="$ROOT/results/genie/$bname-$label-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"

# Runtime (bin + libs + v79 skel) and bundle, pushed only when missing or changed.
push_if_changed() {  # local remote_dir
  local rs; rs=$(adb shell "stat -c%s $2/$(basename "$1") 2>/dev/null" || true)
  [ "$rs" = "$(stat -c%s "$1")" ] || adb push "$1" "$2/" >/dev/null
}
adb shell mkdir -p $G/bin $G/lib $MD
push_if_changed "$QAIRT/bin/aarch64-android/genie-t2t-run" $G/bin
for l in libGenie.so libQnnHtp.so libQnnHtpV79Stub.so libQnnSystem.so libQnnHtpPrepare.so libQnnHtpNetRunExtensions.so; do
  push_if_changed "$QAIRT/lib/aarch64-android/$l" $G/lib
done
push_if_changed "$QAIRT/lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so" $G/lib
adb shell chmod 755 $G/bin/genie-t2t-run
for f in "$bundle"/*; do push_if_changed "$f" $MD; done
for f in "$TOK"/*.txt; do push_if_changed "$f" $MD; done

# One config per test, derived from the greedy base config.
for test in $TESTS; do
  n=${test#??}
  python3 - "$base" "$out/config-$test.json" "$test" "$n" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); test, n = sys.argv[3], int(sys.argv[4])
if test.startswith("pp"):
    c["dialog"]["max-num-tokens"] = 1
else:
    c["dialog"]["max-num-tokens"] = n
    c["dialog"]["context"]["eos-token"] = 151935  # unused padding id: never stop early
json.dump(c, open(sys.argv[2], "w"), indent=2)
PY
  adb push "$out/config-$test.json" $MD/ >/dev/null
done

rm10_ensure_benchhost
adb shell "dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo" > "$out/device_state_start.txt"
rm10_mode_json > "$out/mode_start.json"
cat "$out/mode_start.json"
echo "$QAIRT" > "$out/qairt.txt"
cp "$bundle/metadata.json" "$out/bundle_metadata.json" 2>/dev/null || true
adb logcat -c; sleep 2

rm10_watchdog genie-t2t-run "$out/ABORTED" & WD=$!
trap 'kill $WD 2>/dev/null; adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" 2>/dev/null || true' EXIT

for test in $TESTS; do
  case $test in pp*) tok=$test.txt ;; tg*) tok=tg.txt ;; *) echo "bad test $test" >&2; exit 1 ;; esac
  for r in $(seq 1 "$REPS"); do
    rm10_wait_cool || { echo "aborting: could not cool down" >&2; exit 1; }
    read -r st hr bt age _pct < <(rm10_state)
    printf '%-7s rep %s/%s  (start: status=%s headroom=%s battery=%sC)\n' "$test" "$r" "$REPS" "$st" "$hr" "$bt"
    f="$out/$test-r$r"
    echo "{\"start_status\":$st,\"start_headroom\":$hr,\"start_battery_c\":$bt}" > "$f.start.json"
    adb shell "cd $MD && rm -f profile.json && LD_LIBRARY_PATH=$G/lib ADSP_LIBRARY_PATH=$G/lib \
        $G/bin/genie-t2t-run -c config-$test.json -tok $tok --profile profile.json" > "$f.out" 2> "$f.err" \
      && adb shell cat $MD/profile.json > "$f.json" \
      || echo "  failed, see $(basename "$f").err"
    if [ -f "$out/ABORTED" ]; then echo "aborted by battery watchdog" >&2; exit 2; fi
  done
done

rm10_mode_json > "$out/mode_end.json"
adb shell "dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo" > "$out/device_state_end.txt"
adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" || true
python3 "$ROOT/tools/bench/summarize_genie.py" "$out"
