#!/usr/bin/env bash
# Cooldown-gated 5-rep speculative decoding benchmark across realistic non-repetitive
# chat prompts (coding, math reasoning, technical prose) + token parity verification.
#
#   tools/bench/spec.sh [label]
#   Env: REPS=5  TG=256  PROMPTS="p_code p_math p_prose"
#        EAGLE3=qwen3-4b-eagle3-mnn-q4_0.rm10e3
set -euo pipefail
source "$(dirname "$0")/../adb/common.sh"
source "$(dirname "$0")/../adb/thermal.sh"

label=${1:-v4}
REPS=${REPS:-5}
TG=${TG:-256}
PROMPTS=${PROMPTS:-"p_code p_math p_prose"}
MODEL=${MODEL:-Qwen3-4B-Instruct-2507-Q4_0.rm10}
EAGLE3=${EAGLE3:-qwen3-4b-eagle3-mnn-q4_0.rm10e3}

S=$DEV_DIR/session
M=$DEV_DIR/models/$MODEL
E3=$DEV_DIR/models/$EAGLE3
out="$ROOT/results/spec/spec-$label-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"

adb shell mkdir -p "$S"
adb push "$ROOT/build/android/ours_bench" "$ROOT"/native/bench/prompts/p_*.txt "$S/" >/dev/null
for so in libggml.so libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v79.so; do
  [ ! -f "$ROOT/build/llamacpp-hexagon-pkg/lib/$so" ] || adb push "$ROOT/build/llamacpp-hexagon-pkg/lib/$so" "$S/" >/dev/null
done
adb shell "chmod 755 $S/ours_bench $S/*.so 2>/dev/null || chmod 755 $S/ours_bench"

rm10_ensure_benchhost
adb shell "dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo" > "$out/device_state_start.txt"
rm10_mode_json > "$out/mode_start.json"
adb logcat -c; sleep 2

rm10_watchdog ours_bench "$out/ABORTED" & WD=$!
trap 'kill $WD 2>/dev/null; adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" 2>/dev/null || true' EXIT

MODES="baseline eagle3 eagle3_ngram"
for p in $PROMPTS; do
  np=$(wc -l < "$ROOT/native/bench/prompts/$p.txt" | tr -d ' ')
  for mode in $MODES; do
    case $mode in
      baseline)     env_m="" ;;
      eagle3)       env_m="RM10_EAGLE3=$E3 RM10_SPEC_MODE=adaptive RM10_SPEC_K=5 RM10_SPEC_STATS=1" ;;
      eagle3_ngram) env_m="RM10_EAGLE3=$E3 RM10_SPEC=ngram RM10_SPEC_MODE=adaptive RM10_SPEC_K=5 RM10_SPEC_STATS=1" ;;
    esac
    for r in $(seq 1 "$REPS"); do
      rm10_wait_cool || { echo "aborting: could not cool down" >&2; exit 1; }
      read -r st hr bt _age _pct < <(rm10_state)
      printf '%-8s %-13s rep %s/%s  (start: status=%s headroom=%s battery=%sC)\n' \
        "$p" "$mode" "$r" "$REPS" "$st" "$hr" "$bt"
      f="$out/${p}-${mode}-r${r}"
      echo "{\"start_status\":$st,\"start_headroom\":$hr,\"start_battery_c\":$bt}" > "$f.start.json"
      adb shell "LD_LIBRARY_PATH=$S ADSP_LIBRARY_PATH=$S $env_m $S/ours_bench $M $S/$p.txt -pp $np -tg $TG -td 6 -tp 8 -reps 1 -dump" \
        > "$f.txt" 2> "$f.err" || echo "  failed, see $(basename "$f").err"
      grep -E "tg${TG}:|RM10_SPEC_STATS|load=" "$f.txt" || true
      if [ -f "$out/ABORTED" ]; then echo "aborted by battery watchdog" >&2; exit 2; fi
    done
  done
done

rm10_mode_json > "$out/mode_end.json"
adb shell "dumpsys battery; grep -E 'MemAvailable|SwapFree' /proc/meminfo" > "$out/device_state_end.txt"
adb logcat -d -s RM10:I -v epoch > "$out/benchhost_log.txt" || true

python3 - "$out" "$TG" <<'PY'
import glob, json, os, re, statistics, sys
out, tg = sys.argv[1], sys.argv[2]
data = {}
for path in sorted(glob.glob(os.path.join(out, "*-*-r*.txt"))):
    m = re.match(r"(.+)-(baseline|eagle3|eagle3_ngram)-r(\d+)\.txt$", os.path.basename(path))
    if not m: continue
    p, mode, rep = m.group(1), m.group(2), int(m.group(3))
    txt = open(path).read()
    mt = re.search(rf"tg{tg}:\s*median=([\d.]+)", txt)
    mp = re.search(r"pss=(\d+)MB", txt)
    ms = re.search(r"([\d.]+)\s+tok/cycle,\s*acc=([\d.]+)%", txt)
    mk = re.search(r"tokens:\s*(.+)", txt)
    if mt:
        data.setdefault(p, {}).setdefault(mode, []).append({
            "rep": rep,
            "tok_s": float(mt.group(1)),
            "pss_mb": int(mp.group(1)) if mp else None,
            "tok_per_cycle": float(ms.group(1)) if ms else None,
            "acc_pct": float(ms.group(2)) if ms else None,
            "tokens": mk.group(1).strip() if mk else None,
        })

summary = {}
for p, modes in data.items():
    summary[p] = {}
    base_med = None
    base_toks = None
    if "baseline" in modes:
        base_med = statistics.median([r["tok_s"] for r in modes["baseline"]])
        base_toks = modes["baseline"][0]["tokens"]
    for mode, rows in modes.items():
        vals = [r["tok_s"] for r in rows]
        med = statistics.median(vals)
        rec = {
            "reps": len(vals),
            "median": round(med, 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
            "speedup": round(med / base_med, 3) if base_med else None,
            "eff_gb_s": round(med * 2.37, 1),
            "pss_mb_median": statistics.median([r["pss_mb"] for r in rows if r["pss_mb"] is not None]),
            "values": vals,
        }
        if rows[0]["tok_per_cycle"] is not None:
            rec["tok_per_cycle"] = round(statistics.median([r["tok_per_cycle"] for r in rows]), 2)
            rec["acc_pct"] = round(statistics.median([r["acc_pct"] for r in rows]), 1)
        if base_toks and rows[0]["tokens"]:
            bt = base_toks.split()
            rt = rows[0]["tokens"].split()
            n = min(len(bt), len(rt))
            rec["exact_match_32"] = f"{sum(a == b for a, b in zip(bt[:n], rt[:n]))}/{n}"
        summary[p][mode] = rec

json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
print("=== SPEC SUMMARY ===")
print(json.dumps(summary, indent=2))
PY
