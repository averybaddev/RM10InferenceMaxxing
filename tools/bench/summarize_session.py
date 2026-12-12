#!/usr/bin/env python3
"""Summarize a tools/bench/session.sh run folder into summary.json and a few lines of text."""
import json, statistics as st, sys
from pathlib import Path


def rows(p):
    out = []
    for l in p.read_text().splitlines():
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out


def mmm(v, nd=2):
    return {"median": round(st.median(v), nd), "min": round(min(v), nd), "max": round(max(v), nd), "reps": len(v)} if v else None


d = Path(sys.argv[1])
reps = [rows(f) for f in sorted(d.glob("r*.jsonl"))]
allr = [r for rep in reps for r in rep]
s = {"dir": d.name}
first = [r for r in allr if "launch_to_first_token_s" in r]
if first:
    for k in ("launch_to_first_token_s", "load_s", "ttft_s"):
        s[k] = mmm([r[k] for r in first], 3)
turns = sorted({r["turn"] for r in allr if "turn" in r})
if turns:
    s["turns"] = [{"turn": t, "ctx_before": next(r["ctx_before"] for r in allr if r.get("turn") == t),
                   "ttft_ms": mmm([r["ttft_ms"] for r in allr if r.get("turn") == t], 1),
                   "decode_tps": mmm([r["decode_tps"] for r in allr if r.get("turn") == t])} for t in turns]
win = [r for r in allr if "tps" in r]
if win:
    end = win[-1]["t_s"]
    mins = []
    for m in range(int(end // 60) + 1):
        v = [r["tps"] for r in win if m * 60 <= r["t_s"] < (m + 1) * 60]
        if v:
            mins.append({"minute": m + 1, "tps_mean": round(st.harmonic_mean(v), 2)})
    s["sustained"] = {"seconds": end, "tps_mean": round(st.harmonic_mean([r["tps"] for r in win]), 2),
                      "tps_min_window": min(r["tps"] for r in win), "per_minute": mins}
mem = [r for r in allr if "pss_kb" in r]
if mem:
    s["pss_mb"] = mmm([r["pss_kb"] / 1024 for r in mem], 0)
    s["mem_available_mb_at_end"] = mmm([r["mem_available_kb"] / 1024 for r in mem], 0)
T = []
for l in (d / "benchhost_log.txt").read_text(errors="ignore").splitlines() if (d / "benchhost_log.txt").exists() else []:
    i = l.find("{")
    try:
        r = json.loads(l[i:])
        if "thermal_status" in r:
            T.append(r)
    except ValueError:
        pass
if T:
    s["conditions"] = {"max_thermal_status": max(r["thermal_status"] for r in T),
                       "battery_temp_c_max": max(r["battery_temp_dc"] for r in T) / 10,
                       "battery_pct": [T[0]["battery_pct"], T[-1]["battery_pct"]]}
if (d / "ABORTED").exists():
    s["aborted"] = (d / "ABORTED").read_text().strip().splitlines()[0]
(d / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
print(json.dumps(s))
