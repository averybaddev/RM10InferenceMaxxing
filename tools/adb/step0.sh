#!/usr/bin/env bash
# Step 0 on the phone: device facts, bandwidth (CPU + GPU), memory ceiling.
# Before running: fan at max, game/performance mode, background apps closed.
#   tools/adb/step0.sh [label]     label e.g. "cleared" or "pocketpal_open"
set -euo pipefail; source "$(dirname "$0")/common.sh"
label=${1:-cleared}
out="$ROOT/results/raw/step0-$label-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"
"$(dirname "$0")/push.sh"
# Bench host must be in front (marked as a game, so performance mode applies).
if ! adb shell dumpsys activity activities | grep -q 'topResumedActivity=.*dev.rm10.benchhost'; then
  adb shell am start -n dev.rm10.benchhost/android.app.NativeActivity >/dev/null
  sleep 3
fi
adb shell dumpsys activity activities | grep -q 'topResumedActivity=.*dev.rm10.benchhost' \
  || { echo "Bench host is not in front: open RM10 Bench Host on the phone and retry." >&2; exit 1; }
adb logcat -c
echo "[1/4] device info";  adb shell "sh $DEV_DIR/devinfo.sh" > "$out/devinfo.txt"
echo "[2/4] CPU bandwidth (takes a few minutes)"
adb shell "cd $DEV_DIR && ./membw --mb 1024 --reps 7" > "$out/membw.json"
echo "[3/4] GPU bandwidth"
adb shell "cd $DEV_DIR && ./clbw --mb 512 --reps 9" > "$out/clbw.json" 2> "$out/clbw.err" || echo "  clbw failed, see clbw.err"
echo "[4/4] memory ceiling"
adb shell "cd $DEV_DIR && ./memprobe --step-mb 128 --max-mb 10240 --floor-mb 250 --hold-s 15 --log results/memprobe.jsonl" > "$out/memprobe.jsonl" || true
adb pull $DEV_DIR/results/memprobe.jsonl "$out/memprobe_device.jsonl" || true
adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" || true
python3 "$ROOT/tools/collect_facts.py" "$out" --label "$label"
