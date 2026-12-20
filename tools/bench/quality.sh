#!/usr/bin/env bash
# Quality gate on the phone: perplexity + KL-divergence against a full-precision
# reference, same tokens and scored positions for every engine.
#
#   tools/bench/quality.sh make-base               (PC) F16 reference log-probs
#   tools/bench/quality.sh llamacpp <variant> <model.gguf>
#   tools/bench/quality.sh genie <bundle_dir> <base_config.json>
#
# Reference: wikitext-2 test, n_ctx 512, first $CHUNKS chunks, scored positions
# 256..510 of each chunk (llama.cpp's convention), computed on the PC from the F16 GGUF
# with llama-perplexity --kl-divergence-base. Engines are then scored on the phone:
# llama.cpp with llama-perplexity --kl-divergence, Genie with genie_kld (teacher-forced
# custom sampler, see native/engines/genie/genie_kld.cpp).
# Env: CHUNKS=40  REF_GGUF=~/models/.../Qwen3-4B-Instruct-2507-F16.gguf
#      WIKI=~/models/data/wt2/wikitext-2-raw/wiki.test.raw  THREADS=8 MASK=ff LLAMA_EXTRA="-ngl 99"
#      LLAMA_ENV="GGML_HEXAGON_MM_SELECT=2" (llama.cpp)
set -euo pipefail
ROOTQ=$(cd "$(dirname "$0")/../.." && pwd)
CHUNKS=${CHUNKS:-40}
REF_GGUF=${REF_GGUF:-$HOME/models/qwen3-4b-instruct-2507/gguf/Qwen3-4B-Instruct-2507-F16.gguf}
WIKI=${WIKI:-$HOME/models/data/wt2/wikitext-2-raw/wiki.test.raw}
BASE=${BASE:-$HOME/models/kld/qwen3-4b-f16-wt2-c512-$CHUNKS.bin}
cmd=${1:?make-base|llamacpp|genie}; shift

if [ "$cmd" = make-base ]; then
  # Heavy on a 14 GB PC: capped so it can't OOM the desktop session.
  mkdir -p "$(dirname "$BASE")"
  systemd-run --user --scope -p MemoryMax=8G -q "$ROOTQ/build/llamacpp-host/bin/llama-perplexity" \
    -m "$REF_GGUF" -f "$WIKI" -c 512 -b 512 --chunks "$CHUNKS" -t 12 --kl-divergence-base "$BASE"
  exit 0
fi

source "$ROOTQ/tools/adb/common.sh"
source "$ROOTQ/tools/adb/thermal.sh"
DB=$DEV_DIR/kld/$(basename "$BASE")
adb shell mkdir -p $DEV_DIR/kld
rs=$(adb shell "stat -c%s $DB 2>/dev/null" || true)
[ "$rs" = "$(stat -c%s "$BASE")" ] || { echo "pushing reference ($(( $(stat -c%s "$BASE") >> 20 )) MB)"; adb push "$BASE" $DEV_DIR/kld/ >/dev/null; }
rm10_ensure_benchhost
rm10_wait_cool || { echo "could not cool down" >&2; exit 1; }

case $cmd in
  llamacpp)
    variant=${1:?variant}; model=${2:?model.gguf}
    tag=llamacpp-$variant-$(basename "$model" .gguf)
    out="$ROOT/results/quality/$tag-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"
    rm10_watchdog llama-perplexi "$out/ABORTED" & WD=$!   # comm is truncated to 15 chars
    trap 'kill $WD 2>/dev/null || true' EXIT
    adb shell "cd $DEV_DIR/llamacpp-$variant && LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=$DEV_DIR/llamacpp-$variant ${LLAMA_ENV:-} ./llama-perplexity -m $DEV_DIR/models/$(basename "$model") \
      --kl-divergence-base $DB --kl-divergence -c 512 -b 512 --chunks $CHUNKS \
      -t ${THREADS:-8} -C 0x${MASK:-ff} --cpu-strict 1 ${LLAMA_EXTRA:-}" > "$out/log.txt" 2>&1
    python3 - "$out" <<'PY'
import json, re, sys
t = open(sys.argv[1] + "/log.txt").read()
g = lambda p: (lambda m: float(m.group(1)) if m else None)(re.search(p, t))
r = {"ppl": g(r"Mean PPL\(Q\)\s*:\s*([\d.]+)"), "ppl_base": g(r"Mean PPL\(base\)\s*:\s*([\d.]+)"),
     "ln_ppl_ratio": g(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*([-\d.]+)"),
     "kld_mean": g(r"Mean\s+KLD:\s*([\d.]+)"), "same_top_pct": g(r"Same top p:\s*([\d.]+)"),
     "rms_p_diff_pct": g(r"RMS Δp\s*:\s*([\d.]+)"), "max_p_diff_pct": g(r"Maximum Δp:\s*([\d.]+)")}
json.dump(r, open(sys.argv[1] + "/quality.json", "w"), indent=2); print(r)
PY
    ;;
  genie)
    bundle=${1:?bundle_dir}; basecfg=${2:?base_config.json}
    G=$DEV_DIR/genie; MD=$G/$(basename "$bundle")
    out="$ROOT/results/quality/genie-$(basename "$bundle")-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"
    adb shell "ls $MD/part1_of_4.bin $G/lib/libGenie.so" >/dev/null || { echo "run tools/bench/genie.sh once first (pushes runtime + bundle)" >&2; exit 1; }
    adb push "$ROOTQ/build/genie/genie_kld" $G/bin/ >/dev/null; adb shell chmod 755 $G/bin/genie_kld
    python3 - "$basecfg" "$out/config-kld.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); d = c["dialog"]
d["sampler"] = {"version": 1, "type": "custom", "callback-name": "rm10_kld"}
d["max-num-tokens"] = 512 - 1 - 512 // 2       # scored positions per chunk
d["context"]["eos-token"] = 151935              # unused id: forced tokens never stop the dialog
json.dump(c, open(sys.argv[2], "w"), indent=2)
PY
    adb push "$out/config-kld.json" $MD/ >/dev/null
    # Segments of SEG chunks with a cooldown before each: one long teacher-forced run
    # heated the battery to the 42 C watchdog limit (charging + NPU + CPU sampling).
    SEG=${SEG:-8}
    rm10_watchdog genie_kld "$out/ABORTED" & WD=$!
    trap 'kill $WD 2>/dev/null || true' EXIT
    : > "$out/segments.jsonl"
    for ((c0 = 0; c0 < CHUNKS; c0 += SEG)); do
      rm10_wait_cool || { echo "could not cool down" >&2; exit 1; }
      echo "chunks $c0..$((c0 + SEG - 1))"
      adb shell "cd $MD && LD_LIBRARY_PATH=$G/lib ADSP_LIBRARY_PATH=$G/lib $G/bin/genie_kld config-kld.json $DB $c0 $SEG" \
        >> "$out/segments.jsonl" 2>> "$out/log.txt"
      if [ -f "$out/ABORTED" ]; then echo "aborted by battery watchdog" >&2; exit 2; fi
    done
    python3 - "$out" <<'PY'
import json, math, sys
segs = [json.loads(l) for l in open(sys.argv[1] + "/segments.jsonl") if l.strip()]
t = {k: sum(s["sums"][k] for s in segs) for k in segs[0]["sums"] if k != "max_p_diff"}
n = t["count"]; mn, mb = t["nll"] / n, t["nll_base"] / n
kl = t["kld"] / n
r = {"chunks": sum(s["chunks"] for s in segs), "count": n, "ppl": math.exp(mn),
     "ppl_err": math.exp(mn) * math.sqrt(max(0, t["nll2"] / n - mn * mn) / (n - 1)),
     "ppl_base": math.exp(mb), "ln_ppl_ratio": mn - mb, "kld_mean": kl,
     "kld_err": math.sqrt(max(0, t["kld2"] / n - kl * kl) / (n - 1)),
     "same_top_pct": 100 * t["n_same_top"] / n, "rms_p_diff_pct": 100 * math.sqrt(t["p_diff2"] / n),
     "max_p_diff_pct": 100 * max(s["sums"]["max_p_diff"] for s in segs)}
json.dump(r, open(sys.argv[1] + "/quality.json", "w"), indent=2); print(r)
PY
    ;;
  ours)
    model=${1:-Qwen3-4B-Instruct-2507-Q4_0.rm10}
    tag=ours-$(basename "$model" .rm10)
    out="$ROOT/results/quality/$tag-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"
    S=$DEV_DIR/session
    adb shell mkdir -p "$S"
    adb push "$ROOTQ/build/android/ours_kld" "$S/" >/dev/null
    for so in libggml.so libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v79.so; do
      [ ! -f "$ROOTQ/build/llamacpp-hexagon-pkg/lib/$so" ] || adb push "$ROOTQ/build/llamacpp-hexagon-pkg/lib/$so" "$S/" >/dev/null
    done
    adb shell "chmod 755 $S/ours_kld $S/*.so 2>/dev/null || chmod 755 $S/ours_kld"
    SEG=${SEG:-10}
    rm10_watchdog ours_kld "$out/ABORTED" & WD=$!
    trap 'kill $WD 2>/dev/null || true' EXIT
    : > "$out/segments.jsonl"
    for ((c0 = 0; c0 < CHUNKS; c0 += SEG)); do
      rm10_wait_cool || { echo "could not cool down" >&2; exit 1; }
      nseg=$(( CHUNKS - c0 < SEG ? CHUNKS - c0 : SEG ))
      echo "chunks $c0..$((c0 + nseg - 1))"
      adb shell "LD_LIBRARY_PATH=$S ADSP_LIBRARY_PATH=$S ${OURS_ENV:-} $S/ours_kld $DEV_DIR/models/$(basename "$model") $DB $c0 $nseg -tp ${THREADS:-8}" \
        >> "$out/segments.jsonl" 2>> "$out/log.txt"
      if [ -f "$out/ABORTED" ]; then echo "aborted by battery watchdog" >&2; exit 2; fi
    done
    python3 - "$out" <<'PY'
import json, math, sys
segs = [json.loads(l) for l in open(sys.argv[1] + "/segments.jsonl") if l.strip().startswith("{")]
t = {k: sum(s["sums"][k] for s in segs) for k in segs[0]["sums"] if k != "max_p_diff"}
n = t["count"]; mn, mb = t["nll"] / n, t["nll_base"] / n
kl = t["kld"] / n
r = {"chunks": sum(s["chunks"] for s in segs), "count": n, "ppl": math.exp(mn),
     "ppl_err": math.exp(mn) * math.sqrt(max(0, t["nll2"] / n - mn * mn) / (n - 1)),
     "ppl_base": math.exp(mb), "ln_ppl_ratio": mn - mb, "kld_mean": kl,
     "kld_err": math.sqrt(max(0, t["kld2"] / n - kl * kl) / (n - 1)),
     "same_top_pct": 100 * t["n_same_top"] / n, "rms_p_diff_pct": 100 * math.sqrt(t["p_diff2"] / n),
     "max_p_diff_pct": 100 * max(s["sums"]["max_p_diff"] for s in segs)}
json.dump(r, open(sys.argv[1] + "/quality.json", "w"), indent=2); print(r)
PY
    ;;
  *) echo "unknown command $cmd" >&2; exit 1 ;;
esac
