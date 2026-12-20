#!/usr/bin/env bash
# Cooldown-gated pp/tg benchmark for our custom RM10 engine (matches llamacpp.sh rules).
#
#   tools/bench/ours.sh [label]
#   Env: TESTS="tg128 tg512 pp512 pp2048"  REPS=5  OURS_TD=6  OURS_TP=8  RM10_CPUS=
#        MODEL=Qwen3-4B-Instruct-2507-Q4_0.rm10
set -euo pipefail
source "$(dirname "$0")/../adb/common.sh"
source "$(dirname "$0")/../adb/thermal.sh"

label=${1:-v1}
TESTS=${TESTS:-"tg128 tg512 pp512 pp2048"}
REPS=${REPS:-5}
OURS_TD=${OURS_TD:-6}
OURS_TP=${OURS_TP:-8}
MODEL=${MODEL:-Qwen3-4B-Instruct-2507-Q4_0.rm10}

S=$DEV_DIR/session
M=$DEV_DIR/models/$MODEL
mname=$(basename "$MODEL" .rm10)
out="$ROOT/results/ours/ours-$mname-$label-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"

adb shell mkdir -p "$S"
adb push "$ROOT/build/android/ours_bench" "$ROOT/native/engines/genie/tokens/pp2048.txt" "$S/" >/dev/null
for so in libggml.so libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v79.so; do
  [ ! -f "$ROOT/build/llamacpp-hexagon-pkg/lib/$so" ] || adb push "$ROOT/build/llamacpp-hexagon-pkg/lib/$so" "$S/" >/dev/null
done
adb shell "chmod 755 $S/ours_bench $S/*.so 2>/dev/null || chmod 755 $S/ours_bench"

rm10_ensure_benchhost
adb shell "dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo" > "$out/device_state_start.txt"
rm10_mode_json > "$out/mode_start.json"
echo "OURS_TD=$OURS_TD OURS_TP=$OURS_TP RM10_CPUS=${RM10_CPUS:-default} OURS_ENV=${OURS_ENV:-default}" > "$out/flags.txt"
adb logcat -c; sleep 2

rm10_watchdog ours_bench "$out/ABORTED" & WD=$!
trap 'kill $WD 2>/dev/null; adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" 2>/dev/null || true' EXIT

env_prefix="LD_LIBRARY_PATH=$S ADSP_LIBRARY_PATH=$S"
[ -z "${RM10_CPUS:-}" ] || env_prefix="$env_prefix RM10_CPUS=$RM10_CPUS"
[ -z "${OURS_ENV:-}" ] || env_prefix="$env_prefix $OURS_ENV"

for test in $TESTS; do
  n=${test#??}
  case $test in
    pp*) args="-pp $n -tg 0" ;;
    tg*) args="-pp 0 -tg $n" ;;
    *) echo "bad test $test" >&2; exit 1 ;;
  esac
  for r in $(seq 1 "$REPS"); do
    rm10_wait_cool || { echo "aborting: could not cool down" >&2; exit 1; }
    read -r st hr bt age _pct < <(rm10_state)
    printf '%-7s td=%s tp=%s rep %s/%s  (start: status=%s headroom=%s battery=%sC)\n' \
      "$test" "$OURS_TD" "$OURS_TP" "$r" "$REPS" "$st" "$hr" "$bt"
    f="$out/$test-r$r"
    echo "{\"start_status\":$st,\"start_headroom\":$hr,\"start_battery_c\":$bt}" > "$f.start.json"
    adb shell "$env_prefix $S/ours_bench $M $S/pp2048.txt $args -td $OURS_TD -tp $OURS_TP -reps 1" > "$f.txt" 2> "$f.err" \
      || echo "  failed, see $(basename "$f").err"
    cat "$f.txt"
    if [ -f "$out/ABORTED" ]; then echo "aborted by battery watchdog" >&2; exit 2; fi
  done
done

rm10_mode_json > "$out/mode_end.json"
adb shell "dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo" > "$out/device_state_end.txt"
adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" || true

python3 - "$out" <<'PY'
import glob, json, os, re, statistics, sys
out = sys.argv[1]
tests = {}
for p in sorted(glob.glob(os.path.join(out, "*-r*.txt"))):
    base = os.path.basename(p)
    m = re.match(r"((?:pp|tg)\d+)-r(\d+)\.txt$", base)
    if not m: continue
    tname = m.group(1)
    txt = open(p).read()
    m_tps = re.search(rf"{tname}:\s*median=([\d.]+)", txt)
    m_pss = re.search(r"pss=(\d+)MB", txt)
    m_load = re.search(r"load=([\d.]+)s", txt)
    if m_tps:
        tests.setdefault(tname, []).append({
            "rep": int(m.group(2)),
            "tok_s": float(m_tps.group(1)),
            "pss_mb": int(m_pss.group(1)) if m_pss else None,
            "load_s": float(m_load.group(1)) if m_load else None,
        })
summary = {}
for tname, rows in tests.items():
    vals = [r["tok_s"] for r in rows]
    summary[tname] = {
        "reps": len(vals),
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
        "pss_mb_median": statistics.median([r["pss_mb"] for r in rows if r["pss_mb"] is not None]),
        "load_s_median": round(statistics.median([r["load_s"] for r in rows if r["load_s"] is not None]), 4),
        "values": vals,
    }
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
print("=== SUMMARY ===")
print(json.dumps(summary, indent=2))
PY
