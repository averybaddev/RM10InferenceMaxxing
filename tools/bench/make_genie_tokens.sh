#!/usr/bin/env bash
# Rebuild native/engines/genie/tokens/{pp512,pp2048,tg}.txt: Qwen3 token ids of a
# fixed text corpus (llama.cpp README + docs/build.md + docs/android.md at the
# pinned commit), tokenized on the phone with llama-tokenize. tg.txt is a
# 1-token prompt, so decode starts from an (almost) empty context like llama-bench tg.
set -euo pipefail
source "$(dirname "$0")/../adb/common.sh"
L=$ROOT/native/engines/llamacpp/llama.cpp; T=$ROOT/native/engines/genie/tokens; mkdir -p "$T"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cat "$L/README.md" "$L/docs/build.md" "$L/docs/android.md" > "$tmp/corpus.txt"
adb push "$tmp/corpus.txt" $DEV_DIR/corpus.txt >/dev/null
adb shell "$DEV_DIR/llamacpp-cpu/llama-tokenize -m $DEV_DIR/models/Qwen3-4B-Instruct-2507-Q4_0.gguf \
  -f $DEV_DIR/corpus.txt --ids --log-disable 2>/dev/null" > "$tmp/ids.txt"
python3 - "$tmp/ids.txt" "$T" <<'PY'
import ast, sys
ids = ast.literal_eval(open(sys.argv[1]).read().strip())
for n in (512, 2048):
    open(f"{sys.argv[2]}/pp{n}.txt", "w").write(" ".join(map(str, ids[:n])))
open(f"{sys.argv[2]}/tg.txt", "w").write(str(ids[1]))
print(len(ids), "tokens in corpus")
PY
