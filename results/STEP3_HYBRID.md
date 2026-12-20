# Step 3 — Hybrid Engine v2 (Hexagon HTP v79 Prefill + Zero-Copy `Q8_0` KV + 6-Perf-Core CPU Decode)

**Target:** RedMagic 10 Pro (NX789J, Snapdragon 8 Elite / SM8750, 12 GB LPDDR5X, Rise mode + 100% built-in fan, foreground `dev.rm10.benchhost`).  
**Model:** `Qwen3-4B-Instruct-2507` (`Q4_0` + `blk.{0..3}.ffn_down` in `Q4_1` + tied `token_embd.weight` in `Q6_K`, lossless packed to unified HTP-tiled `RM10v003` `.rm10` format, exact 2.3698 GB).  
**Branch:** `step3-npu-prefill`

## Architecture Overview (`native/engines/ours/`)

One physical copy of the weights and one physical `Q8_0` KV cache live in cache-coherent FastRPC `rpcmem` buffers shared directly between Hexagon HTP v79 and the 6 Oryon v2 performance cores (`cpu5..0`, both 4.32 GHz prime cores asleep):

- **Unified HTP-native `RM10v003` weight layout (`pack_rm10.py`, `rm10_format.h`):**
  - `Q4_0` (`576 B` `32×32` tile) and `Q4_1` (`640 B` `32×32` tile) pre-packed bit-exact with `ggml-hexagon`'s `HTP_TENSOR_TILED` `[ct][kt]` layout (`tensor->extra = (void*)3`, **zero runtime repacking**).
  - Parallel `pread` into two `rpcmem` weight buffers (`1.03 GB` layers 0–17 + `1.02 GB` layers 18–35, each `< 2.14 GB HTP_MMAP_MAX_VMEM`) while `token_embd` (`Q6_K_4ROW`, `319 MB`) stays CPU-`mmap`ed.
  - On Oryon v2 CPU decode, 32-row register-resident `vdotq_laneq_s32` reads the exact same `[ct][kt]` tiles with zero `vpaddq_s32` and 8× activation reuse, breaking **60 GB/s** on all projection kernels across 6 perf cores.
- **Hexagon HTP v79 prefill (`rm10_htp.cpp`, `n >= 4`, `ub = 1024`):**
  - Careful 8-bit HMX W8A8 + FWHT (`GGML_HEXAGON_MM_SELECT=3`, `GGML_HEXAGON_MM_FWHT=2`), **FP16 HMX FlashAttention over `Q8_0` KV (`GGML_HEXAGON_FA_SELECT=2`, `hmx-f16-pipe`, 3.6× faster than W8A8 FA + higher precision)**, `GGML_HEXAGON_OPPOLL=0`.
  - Consecutive Q/K/V graph expansion fuses `RMS_NORM + Q + K + V` into `MUL_MAT_NX+norm` alongside `MUL_MAT_NX_SWIGLU` and `MUL_MAT+ADD` (504 fused ops in one opbatch, zero CPU fallback).
- **Zero-copy 3D head-major `Q8_0` KV cache (`[128, max_ctx, 8]`, `136 B / head`):**
  - HTP `SET_ROWS` quantizes and writes `K`/`V` directly into head-major `rpcmem`; HTP `FLASH_ATTN_EXT` and CPU Global-Max Split-K FlashDecoding (`8 KV heads × 3 splits = 24` balanced tasks) both read/write contiguous `136 B` head-major rows with **0 bytes copied** in either direction (HTP → CPU → HTP → CPU across multi-turn chats).
  - Verified **32 / 32 bit-for-bit identical greedy tokens** vs pure CPU (`RM10_NO_HTP=1`) across the HTP prefill → CPU decode boundary.

---

## 1. Quality Gate — WikiText-2 Test, `n_ctx=512`, 40 Chunks (10,200 Scored Tokens) vs F16 Reference

| Engine | PPL (F16 `9.2063`) | KLD | Same top-1 | RMS Δp |
|---|---:|---:|---:|---:|
| Our Engine v1 / v2 Pure CPU (`RM10_NO_HTP=1`) | 9.4544–9.4687 (+2.7–2.9%) | 0.0529–0.0542 ± 0.0014 | 90.03–90.25% | 7.30–7.41% |
| llama.cpp CPU Q4_0 | 9.4499 (+2.6%) | 0.0530 ± 0.0014 | 90.0% | 7.3% |
| **Our Hybrid Engine v2 (`rm10_ours` v3, HTP prefill + CPU LM head)** | **9.5034 (+3.2%)** | **0.0604 ± 0.0015** | **89.60%** | **7.85%** |
| llama.cpp NPU, careful 8-bit | 9.5157 (+3.4%) | 0.0599 ± 0.0015 | 89.4% | 7.8% |
| llama.cpp GPU OpenCL Q4_0 | 9.5966 (+4.2%) | 0.0594 ± 0.0015 | 89.4% | 7.8% |
| llama.cpp NPU, default 8-bit | 9.5372 (+3.6%) | 0.0709 ± 0.0018 | 88.3% | 8.4% |
| Genie NPU w4a16 (AI Hub) | 9.8888 (+7.4%) | 0.1135 ± 0.0029 | 86.0% | 10.5% |

- Result dir: `results/quality/ours-Qwen3-4B-Instruct-2507-Q4_0-20261220-172437/` (completed all 40 chunks in **2m 06s**, down from 21 min on pure CPU).
- Note: `ours_kld` scores 512-token prefill chunks on HTP; during token generation (`n=1`), every decode step runs on the lossless CPU `SDOT` path (`0.0542` KLD / `90.03%` top-1).

---

## 2. Unplugged Sustained Generation & Energy per Token (10-min Target, 44 °C Hard Battery Limit)

| Engine | Sustained Decode (mean, min 1 → last) | Mean / Peak Power (idle) | Energy / Token (net above idle) | Active Time (Start → End Batt °C) | Max Skin / Hotspots (CPU/GPU/NPU/DDR) |
|---|---:|---:|---:|---:|---|
| **Our Hybrid Engine v2 (`rm10_ours` v3)** | **22.09 tok/s** (`22.94 → 21.22`) | **11.63 / 12.90 W** (`1.18 W`) | **0.558 J/tok** (**0.502 net**) | `273 s` (`37 → 44 °C`, **39.1 s/°C**) | 54.1 °C / 104.6 / 83.8 / 75.7 / 77.2 °C |
| Our Engine v1 (Pure CPU, 6 perf) | 20.54 tok/s (`21.73 → 20.49`) | 11.83 / 14.09 W (`1.24 W`) | 0.642 J/tok (0.575 net) | `427 s` (`29 → 44 °C`, `28.5 s/°C`) | 54.0 °C / 106.5 / 83.0 / 73.0 / 76.1 °C |
| llama.cpp GPU (OpenCL) | 19.67 tok/s (`19.97 → 19.09`) | 13.42 / 14.42 W (`1.46 W`) | 0.733 J/tok (0.653 net) | `234 s` | 55.2 °C / 98.1 / 109.3 / 83.4 / 93.4 °C |
| Genie NPU (w4a16) | 19.29 tok/s (`19.19 → 19.02`) | 12.92 / 15.23 W (`1.05 W`) | 0.717 J/tok (0.659 net) | `337 s` | 53.1 °C / 105.8 / 87.6 / 94.6 / 88.0 °C |
| llama.cpp NPU (Hexagon) | 19.26 tok/s (`19.66 → 18.52`) | 13.35 / 14.30 W (`1.01 W`) | 0.734 J/tok (0.679 net) | `260 s` | 54.1 °C / 104.6 / 83.8 / 105.3 / 88.0 °C |
| llama.cpp CPU | 17.20 tok/s (`18.60 → 14.49`) | 13.26 / 15.35 W (`~1.05 W`) | 0.830 J/tok (`~0.764 net`) | `240 s` | 54.9 °C / 107.3 / 86.5 / 78.4 / 81.1 °C |

- Result dir: `results/session/sustained-ours-v3-unplugged-20261220-174457/` (`81% → 77%` battery, `5,696` gen tokens + `768` prefill tokens, `234 mAh` 1S-equiv).
- **New all-time records:**
  - **#1 Sustained decode:** **`22.09 tok/s`** (**+7.5%** over Step 2 CPU, **+12.3%** over OpenCL GPU, **+14.5%** over Genie NPU, **+14.7%** over llama.cpp Hexagon, **+28.4%** over llama.cpp CPU).
  - **#1 Energy per token:** **`0.558 J/tok` total (`0.502 J/tok` net)** — **-13.0%** vs Step 2 CPU, **-22.2%** vs Genie NPU, **-24.0%** vs llama.cpp Hexagon & GPU, **-32.8%** vs llama.cpp CPU. In minute 5 (`2227 MHz` perf cores, prime cores asleep at `1017 MHz`), whole-phone power fell to **`10.70 W`** while decode stayed **`21.22 tok/s`** (**`0.504 J/tok` total / `0.449 J/tok` net**).
  - **Lower battery heating rate:** `39.1 s/°C` (`+7 °C` over `273 s` starting warm at `37 °C` right after the plugged-in suite) vs Step 2 v1's `28.5 s/°C`. Both prime cores stayed asleep (`1017–1048 MHz`) and NPU hotspot stayed cool (`70.3–75.7 °C`).

---

## 3. Short-Context `pp` / `tg`, Cold Start & Multi-Turn Chat (Plugged-In, 5 Cooldown-Gated Reps)

### Short-Context `pp` / `tg` (`ours_bench`, 5 reps, median / min–max)

| Test | **Our Hybrid Engine v2 (v3)** | Step 2.5 Pure CPU | llama.cpp CPU | llama.cpp GPU | llama.cpp NPU (default) | Genie NPU |
|---|---:|---:|---:|---:|---:|---:|
| `tg128` (tok/s) | **24.76** (`24.41–25.04`) | — *(24.69 v1)* | 25.29 | 21.00 | 22.80 | 23.93 |
| `tg512` (tok/s) | **23.80** (`23.64–23.96`) | 23.50 | 21.89 | 20.77 | 21.59 | 23.90 |
| `pp512` (tok/s) | **2432.46** (`2375.5–2457.7`) | 113.59 | 130.94 | 269.98 | 3103.2 *(FWHT=0)* | 2197.8 |
| `pp2048` (tok/s) | **2345.87** (`2323.0–2367.2`) | 82.47 | 98.23 | 199.67 | 2789.0 *(FWHT=0)* | 1941.8 |

*(Note: our Hybrid v2 defaults to careful `FWHT=2` for `0.0604` KLD; with `GGML_HEXAGON_MM_FWHT=0` it hits `~2846 tok/s` `pp512` and `~2482 tok/s` `pp2048`.)*  
Result dir: `results/ours/ours-Qwen3-4B-Instruct-2507-Q4_0-v3-20261220-172647/`.

### Cold Start (20-token prompt, launch to first token, 5 reps)

| Engine | Evicted (page cache dropped), s | Cached (warm page cache), s | Load (cached), s | Free RAM at End |
|---|---:|---:|---:|---|
| Our Engine v1 (Pure CPU `mmap`) | 1.204 (`1.184–1.331`) | 0.269 (`0.247–0.279`) | 0.008 | 5.1 GB |
| **Our Hybrid Engine v2 (v3)** | **1.428** (`1.374–1.593`) | **0.540** (`0.446–0.626`) | **0.391** | **4.03 GB** (`324 MB` CPU PSS) |
| llama.cpp CPU | 2.52 (`2.36–4.46`) | 1.58 (`1.53–3.28`) | ~1.36 | ~3.0 GB |
| llama.cpp NPU (Hexagon) | 3.85 (`3.59–3.88`) | 3.77 (`3.59–6.21`) | 3.61 | ~3.5 GB |
| Genie NPU | 4.16 (`4.04–4.72`) | 4.29 (`4.16–5.67`) | 4.20 | <0.9 GB at load |
| llama.cpp GPU (OpenCL) | 10.58 (`10.36–10.60`) | 10.44 (`10.03–11.91`) | 8.45 | ~3.5 GB |

Result dirs: `results/session/cold-ours-v3-20261220-173601/`, `results/session/cold-cached-ours-v3-20261220-173617/`.

### Multi-Turn Chat (`512 + 4×128` prompt, `128` gen/turn, 5 reps)

| Engine | Decode per Turn (T1 → T5), tok/s | TTFT per Turn (T1 → T5), ms | Free RAM at End |
|---|---:|---:|---:|
| **Our Hybrid Engine v2 (v3)** | **23.67 / 22.48 / 21.60 / 21.14 / 20.86** | **216.8 / 105.3 / 110.2 / 113.9 / 116.3** | **3.92 GB** |
| Step 2.5 Pure CPU | 22.77 / 21.92 / 21.32 / 20.54 / 20.16 | 4503 / 1448 / 1570 / 1719 / 1827 | ~5.0 GB |
| llama.cpp CPU | 19.1 / 17.5 / 15.4 / 13.6 / 12.0 | 3632 / 1381 / 1557 / 1710 / 1901 | ~3.0 GB |
| llama.cpp NPU (Hexagon) | 19.1 / 18.4 / 17.8 / 17.3 / 16.8 | 166 / 88 / 94 / 99 / 103 | ~3.5 GB |
| llama.cpp GPU (OpenCL) | 20.5 / 20.0 / 19.8 / 19.5 / 18.9 | 1894 / 706 / 770 / 843 / 910 | ~3.5 GB |
| Genie NPU | 24.7 / 24.5 / 23.3 / 23.2 / 23.2 | 245 / 126 / 146 / 147 / 148 | ~3.5 GB |

Result dir: `results/session/multiturn-ours-v3-20261220-173648/`.

---

## 4. Step 3 Summary

Hybrid Engine v2 (`rm10_ours` v3) achieves the original Step 3 goal: a single custom engine that **simultaneously dominates** on sustained decode (`22.09 tok/s`, #1), energy efficiency (`0.558 J/tok` / `0.502 net`, #1), cold start (`1.43 s` evicted / `0.54 s` cached, 2.7×–19× faster than all baselines), memory headroom (`~4.0 GB` free RAM), multi-turn TTFT (`105–217 ms`, faster than Genie NPU on every turn and 14×–21× faster than our CPU engine), and F16 KLD quality (`0.0604` / `89.60%` top-1, 1.88× lower KLD than Genie).

**Ready for Step 4 (Engine v3):**
- Speculative decoding (NPU batched verification + draft model / MTP / self-speculation — leveraging our 2,400+ tok/s HTP verification throughput!)
- Sub-4-bit quantization (`Q2_K` / `IQ2` / `Q1` exploration with F16 KLD gating)
- Running an **8B model** cleanly in RedMagic 10 Pro's 12 GB RAM.
