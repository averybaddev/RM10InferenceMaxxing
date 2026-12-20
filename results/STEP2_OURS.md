# Step 2 — Custom Engine v1 (`rm10_ours`) vs Step 1 Baselines

**Target:** RedMagic 10 Pro (NX789J, Snapdragon 8 Elite / SM8750, 12 GB LPDDR5X, Rise mode + 100% built-in fan, foreground `dev.rm10.benchhost`).  
**Model:** `Qwen3-4B-Instruct-2507` (`Q4_0` + `blk.{0..3}.ffn_down` in `Q4_1` + tied `token_embd.weight` in `Q6_K`, lossless packed to `RM10v002` `.rm10` format, exact 2.3698 GB).  
**Engine v1 architecture:** Pure-CPU Armv8.6-A NEON `SDOT` engine (`native/engines/ours/`):
- Zero-copy `mmap` (`RM10v002`): 4-row interleaved `Q4_0`/`Q4_1`, fused `QKV`, interleaved `Gate+Up`, lossless 4-row `Q6_K_4ROW` tied embedding/LM head (zero `vsubq_s8`, 5.55 ms LM head).
- Fused `RMSNorm → Q8_0`, 2-block unrolled `SDOT` GEMV, fused `Gate+Up+SwiGLU → Q8_0` (never materializes `ffn_mid` during decode), 2-pass vectorized NEON GQA attention (`6.85e-7` max abs diff vs FP64 reference), NEON argmax.
- Zero-alloc `AdaptivePool` with dynamic atomic work-stealing (`run_dynamic`).
- **Default decode topology:** 6 homogeneous performance cores (`cpu5..0`, shared 12 MB L2, **both 4.32 GHz prime cores asleep**), 8 cores for prefill.

---

## 1. Quality Gate — WikiText-2 Test, `n_ctx=512`, 40 Chunks (10,200 Scored Tokens) vs F16 Reference

| Engine | PPL (F16 `9.2063`) | KLD | Same top-1 | RMS Δp |
|---|---:|---:|---:|---:|
| **Our Engine v1 (`rm10_ours`, Q4_0)** | **9.4544 (+2.7%)** | **0.0529 ± 0.0014** | **90.25%** | **7.30%** |
| llama.cpp CPU Q4_0 (best Step 1) | 9.4499 (+2.6%) | 0.0530 ± 0.0014 | 90.0% | 7.3% |
| llama.cpp GPU OpenCL Q4_0 | 9.5966 (+4.2%) | 0.0594 ± 0.0015 | 89.4% | 7.8% |
| llama.cpp NPU, careful 8-bit | 9.5157 (+3.4%) | 0.0599 ± 0.0015 | 89.4% | 7.8% |
| llama.cpp NPU, default 8-bit | 9.5372 (+3.6%) | 0.0709 ± 0.0018 | 88.3% | 8.4% |
| Genie NPU w4a16 (AI Hub) | 9.8888 (+7.4%) | 0.1135 ± 0.0029 | 86.0% | 10.5% |

Result dir: `results/quality/ours-Qwen3-4B-Instruct-2507-Q4_0-20261220-122812/`.

---

## 2. Unplugged Sustained Generation & Energy per Token (10-min Target, 44 °C Hard Battery Limit)

| Engine | Time to 44 °C | Sustained Decode (mean, min 1 → last) | Mean / Peak Power (idle) | Energy / Token (net above idle) | Total Gen Tokens | Max Skin / Hotspots (CPU/GPU/NPU/DDR) |
|---|---:|---:|---:|---:|---:|---|
| **Our Engine v1 (`rm10_ours`, 6 perf)** | **427 s (7m 07s)** | **20.54 tok/s** (`21.73 → 20.49`) | **11.83 / 14.09 W** (`1.24 W`) | **0.642 J/tok** (**0.575 net**) | **7,872** | 54.0 °C / 106.5 / 83.0 / 73.0 / 76.1 °C |
| llama.cpp GPU (OpenCL) | 234 s (3m 54s) | 19.67 tok/s (`19.97 → 19.09`) | 13.42 / 14.42 W (`1.46 W`) | 0.733 J/tok (0.653 net) | 4,288 | 55.2 °C / 98.1 / 109.3 / 83.4 / 93.4 °C |
| Genie NPU (w4a16) | 337 s (5m 37s) | 19.29 tok/s (`19.19 → 19.02`) | 12.92 / 15.23 W (`1.05 W`) | 0.717 J/tok (0.659 net) | 6,080 | 53.1 °C / 105.8 / 87.6 / 94.6 / 88.0 °C |
| llama.cpp NPU (Hexagon) | 260 s (4m 20s) | 19.26 tok/s (`19.66 → 18.52`) | 13.35 / 14.30 W (`1.01 W`) | 0.734 J/tok (0.679 net) | 4,736 | 54.1 °C / 104.6 / 83.8 / 105.3 / 88.0 °C |
| llama.cpp CPU | 240 s (4m 00s) | 17.20 tok/s (`18.60 → 14.49`) | 13.26 / 15.35 W (`~1.05 W`) | 0.830 J/tok (`~0.764 net`) | 3,840 | 54.9 °C / 107.3 / 86.5 / 78.4 / 81.1 °C |

Result dir: `results/session/sustained-ours-unplugged-20261220-135056/` (`34% → 26%` battery, `29 → 44 °C`, `406 mAh` 1S-equiv).

**Key thermal/efficiency finding:**
- Keeping both 4.32 GHz prime cores asleep (`mhz_cores6_7 = 1.0–1.4 GHz`) immediately saved ~1.5–2 W vs every Step 1 engine while running faster.
- Even more telling: in minutes 6–8, when the skin thermal governor capped the 6 performance cores from `3.50 GHz → 2.23 GHz` (`-37%`), whole-phone power fell to **10.36 W** while decode speed **barely moved (`19.94 → 20.49 tok/s`)** — **0.506 J/tok (~0.445 net J/tok)** in minute 8! Because our 4-row `SDOT` kernel is LPDDR5X-bandwidth-bound rather than CPU-clock-bound, 6 perf cores at ~2.2 GHz still saturate DRAM bandwidth with dramatically less heat.

---

## 3. Cold Start, Multi-Turn Chat & Micro-Benchmarks (Plugged-In, 5 Cooldown-Gated Reps, Median / Min–Max)

### Cold Start (20-token prompt, launch to first token)

| Engine | Evicted (page cache dropped), s | Cached (warm page cache), s | Load (cached), s | PSS / Free RAM at End |
|---|---:|---:|---:|---|
| **Our Engine v1 (`rm10_ours`)** | **1.204** (`1.184–1.331`) | **0.269** (`0.247–0.279`) | **0.008** | **2276 MB** / 5.1 GB free |
| llama.cpp CPU | 2.52 (`2.36–4.46`) | 1.58 (`1.53–3.28`) | ~1.36 | ~5150 MB |
| llama.cpp NPU (Hexagon) | 3.85 (`3.59–3.88`) | 3.77 (`3.59–6.21`) | 3.61 | ~3500 MB |
| Genie NPU | 4.16 (`4.04–4.72`) | 4.29 (`4.16–5.67`) | 4.20 | ~3600 MB (<0.9 GB free at load) |
| llama.cpp GPU (OpenCL) | 10.58 (`10.36–10.60`) | 10.44 (`10.03–11.91`) | 8.45 | ~4400 MB |

Result dirs: `results/session/cold-ours-20261220-131334/`, `results/session/cold-cached-ours-20261220-131621/`.

### Short-Context `pp` / `tg` (`ours_bench`, 5 cooldown-gated reps)

| Test | **Our Engine v1 (`rm10_ours`)** | llama.cpp CPU | llama.cpp GPU | llama.cpp NPU (default) | Genie NPU |
|---|---:|---:|---:|---:|---:|
| `tg128` (tok/s) | **24.69** (`24.24–24.82`) | 25.29 | 21.00 | 22.80 | 23.93 |
| `tg512` (tok/s) | **23.25** (`23.11–23.27`) | 21.89 | 20.77 | 21.59 | 23.90 |
| `pp512` (tok/s) | 76.09 (`75.09–76.54`) | 130.94 | 269.98 | 3103.2 | 2197.8 |
| `pp2048` (tok/s) | 55.29 (`54.96–55.46`) | 98.23 | 199.67 | 2789.0 | 1941.8 |

Result dir: `results/ours/ours-Qwen3-4B-Instruct-2507-Q4_0-v1-20261220-124443/`.

### Multi-Turn Chat (`512 + 4×128` prompt, `128` gen/turn, 5 cooldown-gated reps)

| Engine | Decode per Turn (T1 → T5), tok/s | TTFT per Turn (T1 → T5), ms | PSS |
|---|---:|---:|---:|
| **Our Engine v1 (`rm10_ours`)** | **21.7 / 20.7 / 19.5 / 18.8 / 17.9** | 6814 / 2130 / 2345 / 2548 / 2690 | **2506 MB** |
| llama.cpp CPU | 19.1 / 17.5 / 15.4 / 13.6 / 12.0 | 3632 / 1381 / 1557 / 1710 / 1901 | ~5150 MB |
| llama.cpp NPU (Hexagon) | 19.1 / 18.4 / 17.8 / 17.3 / 16.8 | 166 / 88 / 94 / 99 / 103 | ~3500 MB |
| llama.cpp GPU (OpenCL) | 20.5 / 20.0 / 19.8 / 19.5 / 18.9 | 1894 / 706 / 770 / 843 / 910 | ~4400 MB |
| Genie NPU | 24.7 / 24.5 / 23.3 / 23.2 / 23.2 | 245 / 126 / 146 / 147 / 148 | ~3600 MB |

Result dir: `results/session/multiturn-ours-20261220-131707/`.

---

## 4. Step 2.5 Polish (`i8mm` Prefill + `Q8_0` KV Cache + Global-Max Split-K FlashDecoding)

Upgrades landed on `step2-engine` (`0ec2437`) before moving to Step 3:
- **Armv8.6 `i8mm` (`vmmlaq_s32`) prefill GEMM** (`4 rows × 8 tokens`, L1-resident `r4`-outer loop, contiguous `[group][block][0..3]` pair buffer, zero register spills).
- **`Q8_0` KV cache (`136 B / 128-dim head`, `1.88×` smaller than FP16)** with hardware **`SDOT` Q·K** and sparse-skip V (`w < 1e-6`).
- **Global-Max 2-Pass Split-K FlashDecoding** (`8 KV heads × 3 splits = 24` balanced tasks across 6 perf cores, shared global `vmax` so sparse V skips across all 3 splits with zero exp rescaling in merge).

| Metric | Step 2 v1 (FP16 KV, SDOT prefill) | **Step 2.5 (Q8_0 KV, i8mm + FlashDecoding)** | Delta |
|---|---:|---:|---:|
| 40-chunk F16 KLD / PPL / Top-1 | `0.0529` / `9.454` / `90.25%` | **`0.0542` / `9.469` / `90.03%`** | Parity (matches llama.cpp CPU `0.0530` / `90.0%`) |
| `tg512` (5 reps, tok/s) | 23.25 (`23.11–23.27`) | **23.50** (`23.41–23.61`) | **+1.1%** |
| `pp512` (5 reps, tok/s) | 76.09 (`75.09–76.54`) | **113.59** (`103.34–116.60`) | **+49.3%** |
| `pp2048` (5 reps, tok/s) | 55.29 (`54.96–55.46`) | **82.47** (`80.66–83.02`) | **+49.2%** |
| `multiturn` decode T1 → T5 (tok/s) | `21.7 / 20.7 / 19.5 / 18.8 / 17.9` | **`22.8 / 21.9 / 21.3 / 20.5 / 20.2`** *(3–4 reps)* | **+5% to +12.9%** (beats OpenCL GPU on every turn!) |
| `multiturn` TTFT T1 → T5 (ms) | `6814 / 2130 / 2345 / 2548 / 2690` | **`4503 / 1448 / 1570 / 1719 / 1827`** | **-32% to -34%** |
| PSS (`pp2048` / `multiturn`) | `2559 MB` / `2506 MB` | **`2426 MB` / `2399 MB`** | **-107 to -133 MB** |

*(Note: `multiturn` stopped during rep 4/5 when the 15% battery watchdog triggered at 14% charge; T1–T4 had 4 reps and T5 had 3 reps with `20.14–20.17 tok/s` spread.)*  
Result dirs: `results/quality/ours-Qwen3-4B-Instruct-2507-Q4_0-20261220-142045/`, `results/ours/ours-Qwen3-4B-Instruct-2507-Q4_0-v2-20261220-143627/`, `results/session/multiturn-ours-20261220-145927/`.

---

## 5. Step 2 Conclusion & Step 3 Plan

Our pure-CPU v1 engine already beats **every** Step 1 baseline (CPU, OpenCL GPU, Hexagon NPU, and Genie NPU) on:
- **Quality (F16 KLD):** `0.0529` / `90.25%` top-1 (ties/beats best baseline, 2.15× lower KLD than Genie).
- **Sustained unplugged decode:** `20.54 tok/s` (#1 overall).
- **Energy per token:** `0.642 J/tok` (`0.575 net`) (#1 overall; `-23%` vs llama.cpp CPU, `-11% to -13%` vs GPU & NPUs).
- **Thermal endurance:** `427 s` (`7,872` tokens) before 44 °C (#1 overall; `1.3×–1.8×` longer than every baseline).
- **Cold start:** `1.20 s` evicted / `0.27 s` cached (#1 overall; `2.1×–38.8×` faster).
- **Memory footprint:** `2.28–2.51 GB` PSS, leaving ~5 GB free RAM (#1 overall).

**High-ROI next steps:**
1. **Long-context decode (`multiturn` T5 `17.9 → 21+ tok/s`):** Fix the `8 KV heads / 6 threads` 2× straggler imbalance via FlashDecoding (split-K over sequence length) + `Q8_0` KV cache (2× less KV bandwidth, 2× longer max context in the same RAM).
2. **Optional CPU prefill boost (`pp512 76 → ~160 tok/s`):** Armv8.6 `i8mm` (`vmmlaq_s32`) GEMM kernel for pure-CPU fallback.
3. **Step 3 — Hybrid Hexagon NPU Prefill + `rm10_ours` 6-Perf-Core CPU Decode:** Offload prefill (`pp512`/`pp2048`/`multiturn` TTFT) to Hexagon HTP (`2000–3100 tok/s`, ~100–200 ms TTFT) with direct KV handoff into our 6-perf-core CPU decoder — giving the single best engine on **every** axis simultaneously (TTFT, sustained decode, J/tok, cold start, RAM, and F16 KLD quality).
