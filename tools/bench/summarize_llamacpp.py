#!/usr/bin/env python3
"""Summarize a tools/bench/llamacpp.sh run folder into summary.json and a table.

Handles both layouts: one llama-bench JSON per thread setting (old runs, several
reps inside) and one JSON per repetition (cooldown-gated runs).
"""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path


def thermal(p):
    rows = []
    if p.exists():
        for line in p.read_text().splitlines():
            i = line.find("{")
            if i >= 0:
                try:
                    r = json.loads(line[i:])
                    if "thermal_status" in r:
                        rows.append(r)
                except ValueError:
                    pass
    if not rows:
        return None
    return {"samples": len(rows),
            "max_thermal_status": max(r["thermal_status"] for r in rows),
            "headroom10s_max": max(r["headroom10s"] for r in rows),
            "battery_pct": [rows[0]["battery_pct"], rows[-1]["battery_pct"]],
            "battery_temp_c_max": max(r["battery_temp_dc"] for r in rows) / 10,
            # ~0 means bypass charging (USB powers the phone directly): no
            # battery-based energy measurement possible for this run.
            "battery_current_ua_mean": round(statistics.mean(r["current_ua"] for r in rows)),
            "bypass_charging_likely": all(abs(r["current_ua"]) < 20000 for r in rows)}


def load(p):
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except ValueError:
        return None


def main(d):
    d = Path(d)
    groups = defaultdict(lambda: {"ts": [], "meta": None})
    for f in sorted(d.glob("t*.json")):
        if f.name.endswith(".start.json"):
            continue
        data = load(f)
        if not data:
            continue
        for r in data:
            kind = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
            g = groups[(kind, r["n_threads"], r.get("cpu_mask"))]
            g["ts"].extend(r.get("samples_ts") or [r["avg_ts"]])
            g["meta"] = r
    tests = []
    for (kind, threads, mask), g in groups.items():
        ts, r = g["ts"], g["meta"]
        tests.append({"test": kind, "threads": threads, "cpu_mask": mask,
                      "tok_s_median": round(statistics.median(ts), 2),
                      "tok_s_min": round(min(ts), 2), "tok_s_max": round(max(ts), 2),
                      "reps": len(ts), "model_type": r.get("model_type"),
                      "model_size_bytes": r.get("model_size"), "backend": r.get("backends")})
    best = {}
    for t in tests:
        if t["test"] not in best or t["tok_s_median"] > best[t["test"]]["tok_s_median"]:
            best[t["test"]] = t
    summary = {"dir": d.name, "tests": tests, "best": best,
               "conditions": thermal(d / "benchhost_log.txt"),
               "mode_start": load(d / "mode_start.json"), "mode_end": load(d / "mode_end.json"),
               "aborted": (d / "ABORTED").read_text() if (d / "ABORTED").exists() else None,
               "llamacpp_commit": (d / "llamacpp_commit.txt").read_text().strip()
               if (d / "llamacpp_commit.txt").exists() else None}
    (d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{'test':8} {'thr':>4} {'mask':>6} {'median':>8} {'min':>8} {'max':>8} {'reps':>5}")
    for t in sorted(tests, key=lambda t: (t["test"], t["threads"])):
        print(f"{t['test']:8} {t['threads']:>4} {str(t['cpu_mask']):>6} {t['tok_s_median']:>8} "
              f"{t['tok_s_min']:>8} {t['tok_s_max']:>8} {t['reps']:>5}")
    print("conditions:", summary["conditions"])
    if summary["aborted"]:
        print("ABORTED:", summary["aborted"].strip())


if __name__ == "__main__":
    main(sys.argv[1])
