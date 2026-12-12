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
tele = []
if (d / "telemetry.csv").exists():
    import csv
    for r in csv.DictReader((d / "telemetry.csv").open()):
        try:
            tele.append({k: float(v) for k, v in r.items()})
        except (TypeError, ValueError):
            pass  # last line cut off when the logger was stopped


def tele_stats(v):
    mean = lambda k: st.mean(r[k] for r in v)
    return {"mhz_cores0_5": round(st.mean(mean(f"cpu{i}_mhz") for i in range(6))),
            "mhz_cores6_7": round((mean("cpu6_mhz") + mean("cpu7_mhz")) / 2),
            "cap_cores0_5_min_mhz": min(min(r["cap0_mhz"], r["max0_mhz"]) for r in v),
            "cap_cores6_7_min_mhz": min(r["max6_mhz"] for r in v),
            **{f"{k}_max": max(r[k] for r in v) for k in ("cpu_c", "gpu_c", "npu_c", "ddr_c", "skin_c")}}


# Clocks and throttling while each rep ran (idle cooldown time is left out), per minute when sustained.
for f in sorted(d.glob("r*.jsonl")):
    sf = d / f"{f.stem}.start.json"
    if not tele or not sf.exists():
        continue
    t0, t1 = json.loads(sf.read_text())["unix"], f.stat().st_mtime
    v = [r for r in tele if t0 <= r["unix"] <= t1]
    if v:
        e = {"rep": f.stem, **tele_stats(v)}
        if win:
            e["per_minute"] = [{"minute": m + 1, **tele_stats(w)} for m in range(int((t1 - t0) // 60) + 1)
                               if (w := [r for r in v if m * 60 <= r["unix"] - t0 < (m + 1) * 60])]
        s.setdefault("telemetry", []).append(e)
if (d / "ABORTED").exists():
    s["aborted"] = (d / "ABORTED").read_text().strip().splitlines()[0]
(d / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
print(json.dumps(s))
