# On-Device LLM Benchmark & Custom Engine — RedMagic 10 Pro

## 0. Goal

Build an Android app (PocketPal-style) whose real purpose is to:

1. **Chat** with local LLMs on my phone.
2. **Benchmark** standard inference engines at their best settings.
3. Run **our own heavily optimized engine** and prove, fairly, how much faster it is.

**Only one target device: the RedMagic 10 Pro.** The app does not need to work on any other phone. Hard-coding for this exact chip is encouraged: no runtime feature detection, no fallbacks for other phones.

---

## 1. Device constraints

| Item | Value | Consequence |
|---|---|---|
| Phone | RedMagic 10 Pro, **12 GB RAM** | Small memory budget (see below). |
| Free RAM | **About 5 GB** with PocketPal open, after closing background apps by hand | Plan for about 4–4.5 GB in total (weights + KV cache + runtime). Measure the real ceiling in step 0. |
| Chip | Snapdragon 8 Elite | Single target; tune for it. |
| CPU | Oryon: 2 prime + 6 performance cores, no small cores | Pin threads; tune tiles to its cache sizes; use dotprod and i8mm instructions. |
| GPU | Adreno 830 | OpenCL (and Vulkan). |
| NPU | Hexagon: HVX vector unit + HMX matrix unit | HMX is only reachable through QNN/QAIRT. HVX can be programmed directly with the Hexagon SDK, **if unsigned PD is allowed** (check in step 0). |
| Memory | LPDDR5X, about 85 GB/s theoretical | This caps generation speed. Measure the real figure. |
| Cooling | Built-in fan | Sustained speed stays close to peak. Fix the fan at maximum for every benchmark. |
| Root | **Unrooted and cannot be rooted** | No clock locking and few hardware counters. Command-line binaries in `/data/local/tmp` through `adb shell` still work. |

### Rough generation-speed ceilings (from memory bandwidth)
- 4B model at 4-bit, about 2.3–2.5 GB of weights: about **35 tok/s**.
- 8B model at 3-bit, about 3.3 GB: about **25 tok/s**.
- Only **speculative decoding** or **fewer bits per weight** can go past these. Faster kernels cannot.

### Model targets
- **Anything that fits in memory.** Concretely:
  - 0.5–2B at 4/8-bit: comfortable; used as draft models and for quick checks.
  - **3–4B at 4-bit: the main target.** Leaves room for long contexts.
  - **7–8B at 3-bit (or about 3.5 bits): the stretch target.** It doesn't fit at 4-bit within the budget. Running a good 8B model at 3 bits is something no baseline does on this phone.
- Specialising for 1–2 chosen models is allowed and encouraged.

---

## 2. Development setup

- **Run the build session locally on my PC** in Claude Code, not as a cloud session. My PC does not currently offer any folders to cloud sessions, and adb has to be local anyway.
- The phone stays plugged in over USB with debugging on, and `adb devices` must list it.
- A new GitHub repo, created by me, cloned on the PC.
- Install on the PC: Android SDK and NDK, CMake, Ninja. Install the Hexagon SDK and QAIRT/QNN SDK too; they need a Qualcomm account, so I'll download them myself if asked.
- **Engine work happens as command-line binaries first:** `adb push` to `/data/local/tmp`, run with `adb shell`, and pull back the JSON results. The app wraps the same native libraries later.
- Python scripts on the PC handle model conversion, quality checks (perplexity and KL-divergence) and plotting results.

---

## 3. Repo layout (proposed)

```
/app                 Android app (Kotlin + Jetpack Compose)
/native
  /common            shared C ABI, tokenizer, timing, thermal/memory probes
  /engines
    /llamacpp        llama.cpp wrapper (CPU, OpenCL, Hexagon builds)
    /mlc             MLC LLM wrapper
    /genie           Qualcomm Genie / QNN wrapper
    /executorch      (optional) ExecuTorch with the Qualcomm backend
    /ours            OUR ENGINE
  /bench             command-line benchmark runner (same harness for every engine)
  /micro             microbenchmarks (bandwidth, kernels)
/tools               Python: model conversion, quality evaluation, plots, adb scripts
/models              manifests only (no weights in git)
/results             benchmark JSON (committed) + generated charts
PLAN.md
```

### Common engine interface (C ABI)
```
engine_create(config) -> handle
engine_load(handle, model_path)
engine_prefill(handle, tokens[], n) -> stats
engine_decode_step(handle) -> token, stats
engine_reset(handle)              // clear KV cache
engine_get_stats(handle)          // memory peak, timings, backend info
engine_destroy(handle)
```
Every engine, ours and the baselines, sits behind this interface, so the harness and UI treat them all the same way.

---

## 4. Baseline engines (configure each at its best)

1. **llama.cpp**, in three setups: CPU (tuned thread count and pinning), OpenCL on Adreno, and the Hexagon NPU backend (if mature).
2. **Qualcomm Genie (QAIRT)**, running on the NPU. **The strongest baseline, and it must be included.** Beating only llama.cpp on CPU would prove nothing.
3. **MLC LLM**, running on the GPU via OpenCL.
4. Optional: ExecuTorch with the Qualcomm backend, MNN, LiteRT-LM.

Each engine needs its own model format (GGUF, MLC compiled weights, QNN context binaries, `.pte`). Conversion scripts live in `/tools` and run on the PC. For each model, use the closest matching quantization in every format, and record the exact quantization per engine.

---

## 5. Benchmark rules

**Workloads**
- `pp512`, `pp2048`, `pp8192`: prompt processing (prefill) speed.
- `tg128`, `tg512`: token generation (decode) speed.
- Multi-turn chat: 5 turns that reuse the existing context.
- Sustained run: 10 minutes of continuous generation, recording tok/s over time.
- Cold start: time from app launch to first token, including model load.

**Metrics:** time to first token, prompt tok/s, generation tok/s, sustained tok/s, peak memory (PSS), energy per token (from `BatteryManager` current × voltage, running on battery), and thermal status throughout.

**Quality gate:** perplexity on a fixed text, plus KL-divergence against a full-precision reference, for **every** engine and model. Speed results are always shown next to quality. An engine can't win just by cutting precision.

**Fairness**
- One shared tokenizer for counting tokens.
- Same prompts, same context length, greedy sampling, and the same thread count where it applies.

**Repeatable conditions without root**
- Fan at maximum, the same performance/game mode, screen at fixed brightness, unplugged, battery above 50%.
- Cool down until the thermal status is back at its starting value before each run.
- At least 5 runs per test; report the median and spread.
- Log the thermal status (`PowerManager` thermal API and thermal headroom).
- Close background apps before each session, and log free memory at the start.

**Output:** one JSON file per run (device state, engine, model, quantization, workload, metrics). The app shows its history and comparison charts, and exports CSV/JSON.

---

## 6. Our engine: where the gains come from (priority order)

1. **Specialise for one model and one device.** Fixed shapes, fully fused kernels (for example RMSNorm, matmul and rotary embedding fused together), kernels compiled ahead of time for the exact matrix sizes, no runtime dispatch, tile sizes chosen for Oryon's caches, threads pinned to the 2 prime and 6 performance cores.
2. **Generation close to the memory-bandwidth ceiling.** Weight layouts designed so they stream through memory in one pass; aim for at least 85% of the measured bandwidth.
3. **Prompt processing on the NPU, generation on CPU or GPU.**
   - Prompt processing runs on the NPU's matrix unit as a QNN graph.
   - The KV cache is handed over through shared `rpcmem`/dmabuf buffers with no copy.
   - Aim: by far the best time to first token of all engines.
4. **Speculative decoding** (gets past the bandwidth ceiling):
   - prompt lookup / n-gram drafting (free);
   - a small draft model (0.5–1B);
   - EAGLE-style draft heads, if the time is worth it.
5. **Below 4 bits plus a compressed KV cache.**
   - Methods: 3-bit or about 3.5-bit vector/trellis quantization (QTIP-style), with custom unpacking kernels.
   - KV cache at 8-bit or 4-bit.
   - **This is what makes 8B models fit in 12 GB.** Checked by the quality gate.
6. **Memory hygiene for a 12 GB phone.**
   - Detect when Android drops memory-mapped weights from memory (page faults during generation).
   - Prefer an anonymous memory copy, or `madvise` hints, if that's measurably faster.
   - Keep the total memory footprint small.

---

## 7. Phases

### Step 0: Groundwork and device facts (do first)
- Repo skeleton, CMake/NDK toolchain, and adb helper scripts (`push`, `run`, `pull results`).
- **Memory-ceiling probe:** allocate and touch memory until close to being killed. Find a safe budget with PocketPal-level free memory, and with background apps cleared.
- **Bandwidth microbenchmark** on the CPU (1, 2 and 8 threads), the GPU (OpenCL) and, if possible, the NPU.
- **NPU access checks:**
  - Does QNN on the NPU run from `adb shell` and from inside the app?
  - **Is unsigned PD allowed for our own HVX code?**
- Check the current state (as of the build date) of llama.cpp's Hexagon/OpenCL backends, Genie model support, and MLC Android support.
- Output: `results/device_facts.json` and a short report.

### Step 1: Baselines and harness
- Benchmark runner on the command line for llama.cpp (CPU, then OpenCL, then Hexagon).
- Then Genie, then MLC.
- Model conversion scripts.
- Quality gate scripts.
- First comparison table for the main 3–4B model.

### Step 2: Our engine v1 (CPU and GPU generation)
- Hand-tuned generation for the main model, close to the bandwidth ceiling.
- Must match the baselines' quality.

### Step 3: Our engine v2 (NPU prompt processing + CPU/GPU generation)
- Prompt processing on the NPU, with the KV cache handed over without copying.

### Step 4: Our engine v3 (speculative decoding and below 4 bits)
- Speculative decoding.
- 3-bit weights and a compressed KV cache.
- An 8B model running within the memory budget.

### Step 5: App
- **Chat screen:** model picker, engine picker, live tok/s, time to first token, memory use and thermal status.
- **Benchmark screen:** one-tap suites.
- **Results screen:** history, charts, export.
- **Model manager:** downloads from Hugging Face, with formats per engine.

### Step 6: Polish and report
- Final benchmark report: our engine against every baseline, with quality next to speed and the share of the bandwidth ceiling each engine reaches.

---

## 8. Definition of "better"
Our engine counts as better only if, **at equal or better quality**, it beats the best baseline (usually Genie or llama.cpp's best setup) on:
- time to first token or prompt tok/s, **and/or**
- generation tok/s (with speculative decoding counted), **and/or**
- the largest model that runs within the memory budget,

with results that repeat across at least 5 runs.

---

## 9. Open items to verify at build start
- [ ] Is unsigned PD on Hexagon available to a normal app or an adb process on this phone?
- [ ] Current maturity of llama.cpp's Hexagon backend.
- [ ] Which models Genie and QAIRT support, and whether ready-made AI Hub bundles fit our main model.
- [ ] Real memory ceiling and bandwidth figures (step 0).
- [ ] RedMagic performance-mode and fan-control settings to standardise for benchmarks.
