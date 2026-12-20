# Step 1 baselines — Qwen3-4B-Instruct-2507, greedy, Rise mode, 5 cooldown-gated reps (median, min–max)

| test   | llama.cpp CPU Q4_0 (plain) | llama.cpp GPU OpenCL Q4_0 | Genie NPU w4a16 (QAIRT 2.51, AI Hub 0.68) | llama.cpp NPU Hexagon Q4_0, careful 8-bit | llama.cpp NPU Hexagon Q4_0, default 8-bit |
|--------|----------------------------|---------------------------|-------------------------------------------|---|---|
| pp512  | 130.94 (126.79–134.22)     | 269.98 (266.08–271.36)    | 2197.8 (2032.5–2247.2), TTFT 233 ms       | 2768.5 (2730.3–2774.8) | 3103.2 (3061.9–3133.8) |
| pp2048 | 98.23 (97.04–98.77)        | 199.67 (198.78–200.73)    | 1941.8 (1938.0–1953.1), TTFT 1055 ms      | 2532.8 (2482.6–2579.8) | 2789.0 (2729.0–2812.5) |
| pp8192 | 47.70 (46.09–48.38) †      | 104.83 (104.71–107.66)    | not possible (4096 context)               | 1086.4 (1083.2–1100.5) | 1106.9 (1089.4–1116.5), 10 reps |
| tg128  | 25.29 (24.70–25.35)        | 21.00 (20.94–21.02)       | 23.93 (23.85–24.31)                       | 22.35 (21.26–22.39) | 22.80 (22.62–22.90) |
| tg512  | 21.89 (20.02–22.23)        | 20.77 (20.75–20.80)       | 23.90 (23.48–24.19)                       | 21.12 (21.07–21.13) | 21.59 (21.44–21.66) |

† CPU pp8192 without llama-bench's warm-up pass (--no-warmup): with it, one rep hits the 42 C battery limit. Reps 1-3 started
at 37 C and touched 42 C at the end, reps 4-5 started at 35 C and peaked at 40 C; thermal status reached 3 in all of them.
GPU pp8192 without warm-up is 105.51 (105.43–105.52, 3 reps), 0.6% above the number in the table, so the flag barely matters.
OpenCL: Adreno 830, -ngl 99, 2 CPU threads (0xc0), pp8192 rep 5 started from a much colder phone
(18 C battery vs 32–37 C), hence the 107.66 max; its earlier reps reached thermal status 2.
The "Q4_0" GGUF keeps its embedding/output matrix in Q6_K.
All runs except pp8192 on CPU and GPU: thermal status 0 throughout, battery <= 39 C.
Hexagon: `--device HTP0 -ngl 99 -fa on -ub 2048`, 6 CPU threads (0xfc; thread count makes no difference). "Default 8-bit" is
GGML_HEXAGON_MM_SELECT=3; "careful" adds GGML_HEXAGON_MM_FWHT=2. Not faster with other -ub values beyond 1-rep noise (1024 vs 2048).
Default-mode pp8192 is the 10-rep repro run (0 failures). In the morning run 1 of 5 reps died without an error message
(NOTE.txt in that folder); it did not recur, cause unknown.
Genie model load (init) ~4.1 s per process; bundle context 4096, so no pp8192.
Genie uses the bundle's default engine settings (n-threads 3, cpu-mask 0xe0, poll, burst); the sweep below found nothing better.
Details: results/llamacpp/CPU_BASELINE.md, results/genie/*-baseline-*/summary.json.

## Quality gate — wikitext-2 test, n_ctx 512, 40 chunks (10,200 scored tokens), vs F16 reference

| engine                      | PPL (F16 9.2063)      | KLD             | same top-1 | RMS Δp  |
|-----------------------------|-----------------------|-----------------|------------|---------|
| llama.cpp CPU Q4_0          | 9.4499 (+2.6%)        | 0.0530 ± 0.0014 | 90.0%      | 7.3%    |
| llama.cpp GPU OpenCL Q4_0 * | 9.5966 (+4.2%)        | 0.0594 ± 0.0015 | 89.4%      | 7.8%    |
| llama.cpp NPU, careful 8-bit| 9.5157 (+3.4%)        | 0.0599 ± 0.0015 | 89.4%      | 7.8%    |
| llama.cpp NPU, default 8-bit| 9.5372 (+3.6%)        | 0.0709 ± 0.0018 | 88.3%      | 8.4%    |
| llama.cpp NPU, FP16 (MM_SELECT=2) | NaN from chunk 13 | NaN         | -          | -       |
| same + FP32 intermediates (OPLOWER=0) | 19.9055 (+116%) | 0.7956 ± 0.0607 | 88.2%  | 10.3%   |
| Genie NPU w4a16 (AI Hub)    | 9.8888 (+7.4%)        | 0.1135 ± 0.0029 | 86.0%      | 10.5%   |

\* Needs our work-group patch; stock llama.cpp aborts here (results/quality/OPENCL_KLD_CRASH.md). Speeds are from the stock build.

Both FP16 modes break on the same chunk (13 of 40): KLD is 0.047 over chunks 1-12, then that one chunk scores ~30 (OPLOWER=0)
or NaN. Not usable for this model, so not benchmarked.

Reference: llama-perplexity --kl-divergence-base on the PC from the F16 GGUF (tools/bench/quality.sh make-base).
llama.cpp: llama-perplexity --kl-divergence on the phone. Genie: native/engines/genie/genie_kld (same tokens and
scored positions; teacher-forced custom sampler, so scored logits come from Genie's decode graph).
Genie's genie-t2t-run accuracy path only reports PPL, hence the custom tool.
Genie tuning sweep (n-threads/cpu-mask/poll, results/genie/*sweep*): defaults are best; poll=false costs ~15%.

## Cold start — process launch to first token, 20-token prompt, model files evicted from the page cache (5 reps)

| engine             | launch to first token, s | of which load, s | first token after load, s |
|--------------------|--------------------------|------------------|---------------------------|
| llama.cpp CPU      | 2.52 (2.36–4.46)         | 2.31             | 0.22                      |
| llama.cpp NPU      | 3.85 (3.59–3.88)         | 3.72             | 0.10                      |
| Genie NPU          | 4.16 (4.04–4.72) ‡       | 4.07             | 0.06                      |
| llama.cpp GPU      | 10.58 (10.36–10.60)      | 8.59             | 1.95                      |

‡ One of the 5 reps took 83.9 s because the phone ran out of memory (NOTE.txt in that folder); it counts in the median, not the range.

## Multi-turn chat — one 4096-token context, 512 new tokens then 4 x 128, 128 generated per turn (median of 5 reps)

| engine                        | time to first token per turn, ms  | generation per turn, tok/s          |
|-------------------------------|-----------------------------------|-------------------------------------|
| llama.cpp NPU, default 8-bit  | 166 / 88 / 94 / 99 / 103          | 19.1 / 18.4 / 17.8 / 17.3 / 16.8    |
| llama.cpp NPU, careful 8-bit  | 187 / 107 / 115 / 123 / 129 §     | 19.1 / 18.4 / 17.8 / 17.3 / 16.8 §  |
| Genie NPU                     | 245 / 126 / 146 / 147 / 148       | 24.7 / 24.5 / 23.3 / 23.2 / 23.2    |
| llama.cpp GPU                 | 1894 / 706 / 770 / 843 / 910      | 20.5 / 20.0 / 19.8 / 19.5 / 18.9    |
| llama.cpp CPU                 | 3632 / 1381 / 1557 / 1710 / 1901  | 19.1 / 17.5 / 15.4 / 13.6 / 12.0    |

§ Turns 4-5 have 4 reps: a USB reconnect ended one run (NOTE.txt).

With the model files still in the page cache (second launch, 5 reps): llama.cpp CPU 1.58 s (1.53–3.28; rep 1 was likely not fully
cached), llama.cpp NPU 3.77 s (3.59–6.21; load 3.61 s, TTFT 0.15 s), Genie NPU 4.29 s (4.16–5.67; load 4.20 s, TTFT 0.07 s),
llama.cpp GPU 10.44 s (10.03–11.91; load 8.45 s, TTFT 1.97 s). Only CPU benefits from page-cache warming (direct mmap); NPU and GPU
engines spend most of load time repacking/uploading weights or deserializing QNN contexts.

Genie uses almost all free memory while loading: from 6.3–7.1 GB available it fell to 454–870 MB, and once froze the phone for ~80 s.

## Sustained generation & energy per token — 10-minute target, rounds of 1024 tokens

### Unplugged (on battery, 44 C watchdog limit, 10 s idle baseline before start)

| engine | time to 44 C limit | tok/s (mean, min 1 → last) | mean / peak power (idle) | energy / token (net above ~1.05 W cool idle) | max skin / hotspots (CPU / GPU / NPU / DDR) |
|---|---|---|---|---|---|
| llama.cpp GPU (OpenCL) | 234 s (3m 54s, 33 → 44 C, 33 → 28%) | **19.67** (19.97 → 19.09, min 18.52) | 13.42 / 14.42 W (1.46 W) | **0.733 J/tok** (0.653 net) | 55.2 °C / 98.1 / 109.3 / 83.4 / 93.4 °C |
| Genie NPU | 337 s (5m 37s, 30 → 44 C, 57 → 50%) | **19.29** (19.19 → 19.02, min 17.98) | 12.92 / 15.23 W (1.05 W) | **0.717 J/tok** (0.659 net) | 53.1 °C / 105.8 / 87.6 / 94.6 / 88.0 °C |
| llama.cpp NPU (Hexagon) | 260 s (4m 20s, 33 → 44 C, 50 → 44%) | **19.26** (19.66 → 18.52, min 17.77) | 13.35 / 14.30 W (1.01 W) | **0.734 J/tok** (0.679 net) | 54.1 °C / 104.6 / 83.8 / 105.3 / 88.0 °C |
| llama.cpp CPU | 240 s (4m 00s, 33 → 44 C, 26 → 21%) | **17.20** (18.60 → 14.49, min 11.11) | 13.26 / 15.35 W (*) | **0.830 J/tok** (~0.764 net) | 54.9 °C / 107.3 / 86.5 / 78.4 / 81.1 °C |

Unplugged notes (2026-12-19):
- **All four engines draw ~12.9–13.4 W** during sustained decode and hit the 44 °C battery limit in 4–5.5 minutes even unplugged with the built-in fan at 100%.
- **Genie** (`sustained-genie-unplugged-20261219-200848`): stopped by the 44 C battery watchdog (`rc=143`) after 337.4 s (6080 gen + 896 prefill tokens, 4359.9 J; fuel-gauge delta 336 mAh 1S-equiv ≈ 4620 J across load+active). Like llama.cpp NPU, Genie burned ~3 W of wasted CPU spin-wait heat (`poll: true` keeping prime cores at 4.1–4.3 GHz) in minutes 1–4; once skin hit 52.1 °C and clocks dropped to 2400/2841 MHz, power fell 14.3 → 11.0 W while decode speed barely moved (19.34 → 18.98 tok/s). Decode speed on battery was ~19.3 tok/s from minute 1 (vs ~23.9 plugged in on `tg512`/`multiturn`).
- **llama.cpp NPU** (`sustained-hexagon-unplugged-20261219-201826`): stopped at 44 C after 260.5 s (4736 gen + 640 prefill tokens, 3476.5 J; fuel-gauge delta 272 mAh 1S-equiv ≈ 3720 J). Unlike Genie, speed did not drop on battery vs plugged (~19.3 tok/s both ways), so on battery Hexagon and Genie practically tie on both speed (19.26 vs 19.29 tok/s) and energy per token (0.734 vs 0.717 J/tok). Prime cores again sat at ~4.2 GHz for minutes 1–3 before throttling to 2.8 GHz in minute 4.
- **llama.cpp GPU** (`sustained-opencl-unplugged-20261219-211801`): stopped at 44 C after 234.1 s (4288 gen + 640 prefill tokens, 3142.4 J; fuel-gauge delta 254 mAh 1S-equiv). Fastest sustained unplugged decoder (**19.67 tok/s**) with CPU nearly idle (cores 0–5 734 MHz, 6–7 1088 MHz), matching NPU efficiency (**0.733 J/tok**), though it heated GPU/DDR/skin fastest (109.3 °C GPU, 93.4 °C DDR, 55.2 °C skin).
- **llama.cpp CPU** (`sustained-cpu-unplugged-20261219-211801`): stopped at 44 C after 240.3 s (3840 gen + 512 prefill tokens, 3186.4 J; fuel-gauge delta 260 mAh 1S-equiv). All 8 cores ran hard and throttled heavily (cores 0–5: 3459 → 2227 MHz, 6–7: 3664 → 2649 MHz), pulling 13.26 W for 17.20 tok/s (falling to 14.49 tok/s, slowest window 11.11) → **0.830 J/tok** (worst efficiency). (*) Its `idle.json` sampled at 4.03 W because the 10 s idle window ran immediately after OpenCL ended while the SoC was still hot (before cooldown); moved idle sampling after cooldown in `session_device.sh` for future runs. Whole-phone `0.830 J/tok` is unaffected; net above ~1.05 W cool idle is ~0.764 J/tok.

### Earlier plugged-in runs (42 C watchdog limit)

llama.cpp NPU, 2026-12-16 at room temperature (start: battery 29 C, status 0): stopped by the 42 C battery limit after 295 s.
Per minute 19.18 / 18.90 / 18.97 / 18.87 / 18.83 tok/s (mean 18.95, slowest 64-token window 17.15), thermal status reached 3,
skin up to 53.5 C. A 10-minute run does not fit under the 42 C battery limit while plugged in: the battery took ~5 min to go
from 29 to 42 C, and drew up to 1.5 A from the battery despite USB power.
Logged clocks and temperatures (telemetry.csv): the prime cores (6-7) ran at 4320 MHz for the first 3 minutes even though the
NPU does the matrix work; from minute 4 the phone capped them at 2841 MHz and the performance cluster at 2400 MHz, and decode
speed barely moved (18.87 -> 18.83). So the busy prime cores are mostly wasted heat; check in Step 2 what runs there (likely the
Q6_K output layer and the threads' busy-polling). Hotspot sensors: CPU 104.6 C, NPU 105.3 C, GPU 84.5 C, DDR 89.2 C (hotspots
up to ~108 C are normal for this phone). The logger costs 0.4 s of CPU per 30 s (~1.3% of one core).

llama.cpp GPU (OpenCL), same session, started at battery 35 C (just after the NPU run): stopped by the battery limit after
193 s. Per minute 19.49 / 19.39 / 18.75 / 18.41 tok/s (mean 19.14, slowest window 18.04). The CPU stays mostly idle (cores
0-5 ~650 MHz, 6-7 ~1150 MHz); GPU hotspot 109.3 C, DDR 94.6 C, skin 55.0 C; caps dropped to 2227/2649 MHz in minute 4.
Unlike the NPU run, speed falls as it heats (-5.5% by minute 4).

Earlier attempt (2026-12-12, hot train): stopped after 251 s, 19.8 -> 18.9 tok/s.

## Step 1 status (2026-12-20) — COMPLETE

All Step 1 baselines for Qwen3-4B-Instruct-2507 (Q4_0 / w4a16) are complete across all 4 engines (llama.cpp CPU, llama.cpp OpenCL GPU,
llama.cpp Hexagon NPU, Qualcomm Genie NPU; MLC skipped by user decision):
- Speed (`pp512`/`pp2048`/`pp8192`/`tg128`/`tg512`, 5 reps)
- Quality gate (wikitext-2 PPL + KLD vs F16 reference)
- Cold start (evicted & page-cache-warmed, 5 reps)
- Multi-turn chat (5 turns, 5 reps)
- Sustained generation + unplugged energy per token (44 C battery watchdog, full clock/thermal/power telemetry)

llama_session reads within ~3% of llama-bench at the same context depth. Ready for Step 2 (our custom engine v1).
