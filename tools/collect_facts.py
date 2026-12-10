#!/usr/bin/env python3
"""Turn a step0 raw folder into results/device_facts.json (one entry per label)."""
import argparse, json, re, sys
from pathlib import Path

def sections(text):
    out, cur = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip(); out[cur] = []
        elif cur:
            out[cur].append(line.rstrip())
    return out

def kv(lines):
    return dict(l.split("=", 1) for l in lines if "=" in l)

def load_json(p):
    try: return json.loads(p.read_text())
    except Exception: return None

def memprobe(p):
    rows = []
    for l in p.read_text().splitlines() if p.exists() else []:
        try: rows.append(json.loads(l))
        except Exception: pass
    if not rows: return None
    peak = max(rows, key=lambda r: r.get("held_mb", 0))
    survived = any(r.get("phase") == "done" for r in rows)
    start = rows[0]
    return {"start_mem_available_mb": start.get("mem_available_mb"),
            "peak_held_mb": peak.get("held_mb"), "peak_swap_mb": max(r.get("swap_mb", 0) for r in rows),
            "survived_hold": survived, "killed": not survived,
            "mem_available_at_peak_mb": peak.get("mem_available_mb"), "steps": len(rows)}

def benchhost(p):
    rows = []
    for l in p.read_text().splitlines() if p.exists() else []:
        i = l.find("{")
        if i >= 0:
            try:
                r = json.loads(l[i:])
                if "thermal_status" in r: rows.append(r)
            except Exception: pass
    if not rows: return None
    hr = [r["headroom10s"] for r in rows if r["headroom10s"] >= 0]
    return {"samples": len(rows), "max_thermal_status": max(r["thermal_status"] for r in rows),
            "headroom10s_min": min(hr) if hr else None, "headroom10s_max": max(hr) if hr else None,
            "battery_pct_start": rows[0]["battery_pct"], "battery_pct_end": rows[-1]["battery_pct"],
            "battery_temp_c_max": max(r["battery_temp_dc"] for r in rows) / 10}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("--label", default="cleared")
    a = ap.parse_args(); raw = Path(a.raw)
    s = sections((raw / "devinfo.txt").read_text())
    cpus = []
    for l in s.get("cpus", []):
        m = re.match(r"cpu(\d+) max_khz=(\d*) min_khz=(\d*) related=(\S*)", l)
        if m: cpus.append({"cpu": int(m[1]), "max_mhz": int(m[2] or 0) // 1000, "cluster": m[4]})
    membw = load_json(raw / "membw.json")
    clbw = load_json(raw / "clbw.json")
    best_read = max((r["gbps_best"] for r in (membw or {}).get("dram", []) if r["mode"] == "read"), default=None)
    facts = {
        "raw_dir": str(raw.name),
        "props": kv(s.get("props", [])),
        "kernel": " ".join(s.get("kernel", [])),
        "cpus": cpus,
        "caches": s.get("caches", []),
        "cpu_features": s.get("cpuinfo_features", []),
        "meminfo": s.get("meminfo", []),
        "zram": s.get("zram", []), "thp": s.get("thp", []),
        "gpu": kv(s.get("gpu", [])),
        "thermal": s.get("thermal", []), "battery": s.get("battery", []),
        "npu": {"nodes": s.get("npu_nodes", []), "libs": s.get("npu_libs", []),
                "unsigned_pd_adb_shell": "works (see results/npu_access.json)"},
        "opencl": s.get("opencl_libs", []),
        "selinux": s.get("selinux", []),
        "cpu_bandwidth": membw, "gpu_bandwidth": clbw,
        "cpu_read_gbps_best": best_read,
        "memory_ceiling": memprobe(raw / "memprobe.jsonl"),
        "run_conditions": benchhost(raw / "benchhost_log.txt"),
    }
    dst = Path(__file__).resolve().parent.parent / "results" / "device_facts.json"
    allf = load_json(dst) or {} if dst.exists() else {}
    allf[a.label] = facts
    dst.write_text(json.dumps(allf, indent=2) + "\n")
    print(f"wrote {dst} [{a.label}]  cpu read best={best_read} GB/s  mem={facts['memory_ceiling']}")

if __name__ == "__main__":
    sys.exit(main())
