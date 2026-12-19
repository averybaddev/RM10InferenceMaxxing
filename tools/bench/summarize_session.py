#!/usr/bin/env python3
"""Summarize a tools/bench/session.sh or session_unplugged.sh run folder into summary.json."""
import csv, json, statistics as st, sys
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


def batt_power_w(r):
    # Positive W = battery discharging (whole phone draw when unplugged).
    return (r["batt_mv"] / 1000.0) * (-r["batt_ma"] / 1000.0)


def integrate_power(samples, t0, t1):
    """Trapezoidal integration of battery discharge power (W) over [t0, t1] -> (energy_j, mean_w, max_w, n_pts)."""
    if not samples or t1 <= t0:
        return None
    pts = [(r["unix"], batt_power_w(r)) for r in samples]
    pts.sort(key=lambda x: x[0])

    def interp(t):
        if t <= pts[0][0]:
            return pts[0][1]
        if t >= pts[-1][0]:
            return pts[-1][1]
        for i in range(len(pts) - 1):
            ta, pa = pts[i]
            tb, pb = pts[i + 1]
            if ta <= t <= tb:
                if tb == ta:
                    return pa
                return pa + (pb - pa) * ((t - ta) / (tb - ta))
        return pts[-1][1]

    inside = [(t, p) for t, p in pts if t0 < t < t1]
    if not inside and (pts[-1][0] < t0 or pts[0][0] > t1):
        return None
    seg = [(t0, interp(t0))] + inside + [(t1, interp(t1))]
    ej = 0.0
    for i in range(len(seg) - 1):
        dt = seg[i + 1][0] - seg[i][0]
        if dt > 0:
            ej += 0.5 * (seg[i][1] + seg[i + 1][1]) * dt
    dur = t1 - t0
    return (ej, ej / dur, max(p for _, p in seg), len(inside))


d = Path(sys.argv[1])
rep_files = sorted(d.glob("r*.jsonl"))
reps = [rows(f) for f in rep_files]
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
    if (d / "ABORTED").exists():
        s["sustained"]["time_to_limit_s"] = end

mem = [r for r in allr if "pss_kb" in r]
if mem:
    s["pss_mb"] = mmm([r["pss_kb"] / 1024 for r in mem], 0)
    s["mem_available_mb_at_end"] = mmm([r["mem_available_kb"] / 1024 for r in mem], 0)

tele = []
if (d / "telemetry.csv").exists():
    for r in csv.DictReader((d / "telemetry.csv").open()):
        try:
            tele.append({k: float(v) for k, v in r.items() if k is not None and v is not None})
        except (TypeError, ValueError):
            pass  # last line cut off when the logger was stopped

T = []
for l in (d / "benchhost_log.txt").read_text(errors="ignore").splitlines() if (d / "benchhost_log.txt").exists() else []:
    i = l.find("{")
    if i < 0:
        continue
    try:
        r = json.loads(l[i:])
        if "thermal_status" in r:
            T.append(r)
    except ValueError:
        pass

cond = {}
if T:
    cond["max_thermal_status"] = max(r["thermal_status"] for r in T)
    cond["battery_temp_c_max"] = max(r["battery_temp_dc"] for r in T) / 10
    cond["battery_pct"] = [T[0]["battery_pct"], T[-1]["battery_pct"]]
if tele and "batt_c" in tele[0]:
    bt_max = max(r["batt_c"] for r in tele)
    cond["battery_temp_c_max"] = max(cond.get("battery_temp_c_max", bt_max), bt_max)
    if "battery_pct" not in cond and "batt_pct" in tele[0]:
        cond["battery_pct"] = [int(tele[0]["batt_pct"]), int(tele[-1]["batt_pct"])]
if (d / "mode_start.json").exists():
    try:
        ms = json.loads((d / "mode_start.json").read_text())
        if "usb_powered" in ms:
            cond["unplugged"] = (str(ms["usb_powered"]).lower() == "false")
    except ValueError:
        pass
if cond:
    s["conditions"] = cond


def tele_stats(v):
    mean = lambda k: st.mean(r[k] for r in v)
    out = {"mhz_cores0_5": round(st.mean(mean(f"cpu{i}_mhz") for i in range(6))),
           "mhz_cores6_7": round((mean("cpu6_mhz") + mean("cpu7_mhz")) / 2),
           "cap_cores0_5_min_mhz": min(min(r["cap0_mhz"], r["max0_mhz"]) for r in v),
           "cap_cores6_7_min_mhz": min(r["max6_mhz"] for r in v),
           **{f"{k}_max": max(r[k] for r in v) for k in ("cpu_c", "gpu_c", "npu_c", "ddr_c", "skin_c")}}
    if "batt_c" in v[0]:
        out["batt_c_max"] = max(r["batt_c"] for r in v)
    out["batt_power_w_mean"] = round(st.mean(batt_power_w(r) for r in v), 2)
    return out


idle_power_w = None
if (d / "idle.json").exists() and tele:
    try:
        idl = json.loads((d / "idle.json").read_text())
        if not idl.get("usb_powered", True):
            res = integrate_power(tele, float(idl["t0"]), float(idl["t1"]))
            if res and res[3] >= 1:
                idle_power_w = round(res[1], 2)
    except (ValueError, KeyError):
        pass

energy_reps = []
# Clocks, throttling and energy while each rep ran (idle cooldown time is left out), per minute when sustained.
for f, rep_rows in zip(rep_files, reps):
    sf = d / f"{f.stem}.start.json"
    ef = d / f"{f.stem}.end.json"
    if not tele or not sf.exists():
        continue
    sdata = json.loads(sf.read_text())
    edata = json.loads(ef.read_text()) if ef.exists() else {}
    t0 = float(sdata["unix"])
    t1 = float(edata["unix"]) if "unix" in edata else f.stat().st_mtime
    v = [r for r in tele if t0 <= r["unix"] <= t1]
    if v:
        e = {"rep": f.stem, **tele_stats(v)}
        if win:
            e["per_minute"] = [{"minute": m + 1, **tele_stats(w)} for m in range(int((t1 - t0) // 60) + 1)
                               if (w := [r for r in v if m * 60 <= r["unix"] - t0 < (m + 1) * 60])]
        s.setdefault("telemetry", []).append(e)

    # Energy per token (only when genuinely unplugged throughout the rep)
    unplugged_rep = (sdata.get("usb_powered") is False and edata.get("usb_powered") is False)
    if not unplugged_rep and v and "discharging" in v[0]:
        unplugged_rep = (all(r["discharging"] == 1.0 for r in v) and cond.get("unplugged") is True)
    if unplugged_rep:
        # Align integration window to active generation when event timestamp is present
        ev_sus = next((r for r in rep_rows if r.get("event") == "sustained_start"), None)
        ev_mt = next((r for r in rep_rows if r.get("event") == "multiturn_start"), None)
        rep_win = [r for r in rep_rows if "tps" in r]
        rep_tot = next((r for r in rep_rows if "total_generated" in r), None)
        rep_turns = [r for r in rep_rows if "turn" in r]
        tok_gen = 0
        tok_prefill = 0
        a, b = t0, t1
        if ev_sus and (rep_tot or rep_win):
            a = float(ev_sus["unix"])
            rounds = max((r.get("round", 0) for r in rep_rows), default=0)
            tok_prefill = rounds * 128
            if rep_tot:
                tok_gen = int(rep_tot["total_generated"])
                b = a + float(rep_tot["elapsed_s"])
            else:
                tok_gen = len(rep_win) * 64
                b = a + float(rep_win[-1]["t_s"])
        elif ev_mt and rep_turns:
            a = float(ev_mt["unix"])
            b = t1
            tok_gen = sum(int(r["n_gen"]) for r in rep_turns)
            tok_prefill = sum(int(r["n_new"]) for r in rep_turns)
        elif rep_win:
            tok_gen = int(rep_tot["total_generated"]) if rep_tot else len(rep_win) * 64
            tok_prefill = max((r.get("round", 0) for r in rep_rows), default=0) * 128
        elif rep_turns:
            tok_gen = sum(int(r["n_gen"]) for r in rep_turns)
            tok_prefill = sum(int(r["n_new"]) for r in rep_turns)

        ip = integrate_power(tele, a, b)
        if ip and tok_gen > 0:
            ej, mean_w, max_w, _ = ip
            er = {
                "rep": f.stem,
                "active_s": round(b - a, 2),
                "power_w_mean": round(mean_w, 2),
                "power_w_max": round(max_w, 2),
                "energy_j": round(ej, 1),
                "tokens_generated": tok_gen,
                "prefill_tokens": tok_prefill,
                "energy_j_per_token": round(ej / tok_gen, 4),
            }
            if idle_power_w is not None:
                net_j = max(0.0, ej - idle_power_w * (b - a))
                er["net_energy_j_per_token"] = round(net_j / tok_gen, 4)
            if "charge_counter_uah" in sdata and "charge_counter_uah" in edata:
                er["charge_delta_mah"] = round((sdata["charge_counter_uah"] - edata["charge_counter_uah"]) / 1000.0, 1)
            energy_reps.append(er)

if energy_reps:
    if len(energy_reps) == 1:
        en = {"unplugged": True, **{k: v for k, v in energy_reps[0].items() if k != "rep"}}
    else:
        en = {
            "unplugged": True,
            "power_w_mean": mmm([r["power_w_mean"] for r in energy_reps], 2),
            "energy_j_per_token": mmm([r["energy_j_per_token"] for r in energy_reps], 4),
            "reps": energy_reps,
        }
        if all("net_energy_j_per_token" in r for r in energy_reps):
            en["net_energy_j_per_token"] = mmm([r["net_energy_j_per_token"] for r in energy_reps], 4)
    if idle_power_w is not None:
        en["idle_power_w"] = idle_power_w
    s["energy"] = en

if (d / "ABORTED").exists():
    s["aborted"] = (d / "ABORTED").read_text().strip().splitlines()[0]
(d / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
print(json.dumps(s))
