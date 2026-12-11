#!/usr/bin/env python3
"""Summarize a tools/bench/genie.sh run folder into summary.json and a table.

Reads Genie's profile JSON per rep (<test>-r<k>.json). pp tests use
prompt-processing-rate, tg tests token-generation-rate; TTFT and model init
time are reported alongside.
"""
import json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from summarize_llamacpp import thermal, load  # noqa: E402


def stats(xs, nd=2):
    return {"median": round(statistics.median(xs), nd), "min": round(min(xs), nd),
            "max": round(max(xs), nd)} if xs else None


def main(d):
    d = Path(d)
    per = {}
    for f in sorted(d.glob("*-r*.json")):
        if f.name.endswith(".start.json"):
            continue
        p = load(f)
        if not p:
            continue
        test = f.name.rsplit("-r", 1)[0]
        ev = {e["type"]: e for c in p["components"] for e in c["events"]}
        q, cr = ev.get("GenieDialog_query", {}), ev.get("GenieDialog_create", {})
        v = lambda e, k: e.get(k, {}).get("value")
        rate = v(q, "prompt-processing-rate") if test.startswith("pp") else v(q, "token-generation-rate")
        g = per.setdefault(test, {"tok_s": [], "ttft_ms": [], "init_s": [], "n_prompt": set(), "n_gen": set()})
        g["tok_s"].append(rate)
        g["ttft_ms"].append(v(q, "time-to-first-token") / 1e3)
        g["init_s"].append(v(cr, "init-time") / 1e6)
        g["n_prompt"].add(v(q, "num-prompt-tokens")); g["n_gen"].add(v(q, "num-generated-tokens"))
    tests = {t: {"tok_s": stats(g["tok_s"]), "ttft_ms": stats(g["ttft_ms"], 1),
                 "init_s": stats(g["init_s"]), "reps": len(g["tok_s"]),
                 "n_prompt": sorted(g["n_prompt"]), "n_gen": sorted(g["n_gen"])}
             for t, g in per.items()}
    summary = {"dir": d.name, "engine": "genie", "tests": tests,
               "conditions": thermal(d / "benchhost_log.txt"),
               "mode_start": load(d / "mode_start.json"), "mode_end": load(d / "mode_end.json"),
               "aborted": (d / "ABORTED").read_text() if (d / "ABORTED").exists() else None,
               "qairt": (d / "qairt.txt").read_text().strip() if (d / "qairt.txt").exists() else None}
    (d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{'test':8} {'median':>8} {'min':>8} {'max':>8} {'ttft_ms':>9} {'init_s':>7} {'reps':>5}")
    for t, s in sorted(tests.items()):
        print(f"{t:8} {s['tok_s']['median']:>8} {s['tok_s']['min']:>8} {s['tok_s']['max']:>8} "
              f"{s['ttft_ms']['median']:>9} {s['init_s']['median']:>7} {s['reps']:>5}")
    print("conditions:", summary["conditions"])
    if summary["aborted"]:
        print("ABORTED:", summary["aborted"].strip())


if __name__ == "__main__":
    main(sys.argv[1])
