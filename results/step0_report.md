# Step 0: device facts (RedMagic 10 Pro)

Run: 2026-12-10, `results/raw/step0-cleared-20261210-202223` (raw output is gitignored; the summary is in `device_facts.json` → `cleared`).

**Conditions:** bench host app in front (marked as a game, performance mode, fan at max), background apps cleared, battery 64% and USB-connected, battery 36 °C. Thermal status stayed at 0 for the whole run; 10-second headroom was 0.65–0.68.

## Device
- NX789J, SM8750 (Snapdragon 8 Elite), RedMagicOS 11.0.6 EU, Android 16 (SDK 36), kernel 6.6, SELinux enforcing, unrooted.
- CPU: cpu0–5 run at up to 3.53 GHz and cpu6–7 (prime) at up to 4.32 GHz. Governor `walt`. Features include asimddp (dotprod), i8mm, bf16 and fphp. No SVE.
- GPU: Adreno 830v2, OpenCL 3.0 (driver 0800.72). Largest single buffer 1024 MB; 5580 MB of device memory reported.
- NPU: Hexagon v79, reachable through `/dev/fastrpc-cdsp`. **Unsigned PD works from adb shell** (see `npu_access.json`).
- Memory: 11.4 GB total. zram is 12 GB, with **writeback to flash** enabled (ZTE "mindsync").

## Memory bandwidth (CPU, 1 GB buffers, median of 7 runs)
| Threads (pinned) | Read GB/s | Write GB/s | Copy GB/s |
|---|---|---|---|
| 1 (cpu7) | 58.7 | 29.0 | 41.0 |
| **2 (cpu7, cpu6)** | **67.3** (best 68.1) | 30.8 | 39.5 |
| 6 | 62.4 | 28.4 | 40.4 |
| 8 | 64.2 | 29.0 | 40.0 |

- **Measured read ceiling: about 67 GB/s**, or about 79% of the 85 GB/s theoretical figure. The two prime cores alone reach it; adding the performance cores makes it slightly slower.
- Writes are about half the speed of reads. Our engine has to avoid write traffic during generation: keep the KV cache small and write each value once.

Cache sweep on one prime core: about 145 GB/s up to 64 KiB (L1D), then about 67 GB/s from 128 KiB to 4 MiB (L2, 12 MB per cluster), and about 62 GB/s beyond 16 MiB (DRAM). A single core's loads, not DRAM, limit the speed from L2. So tiles should fit in the 64 KiB L1. L2 blocking helps prompt processing, but it does not help generation.

## GPU (OpenCL, 512 MB, first naive kernel)
Read 38.9 (best 44.8), write 48.0, copy 22.9 GB/s. **This figure is provisional:** the read kernel is untuned (uint4 loads, fixed work size) and is very likely below the GPU's real ceiling. Tune it before comparing it with the CPU.

## Memory ceiling (background apps cleared)
- MemAvailable at the start: 4636 MB.
- **Up to 5.1 GB stays resident with no swap.** Swapping starts at about 5.3 GB. By 6.4 GB almost everything had been swapped out, and the probe was killed at 6.5 GB.
- **Safe budget: about 4.5 GB** for weights + KV cache + runtime, which matches the plan.
- Swap here can mean zram compression *or writeback to flash*. Weights must never be anonymous memory under pressure. Prefer file-backed mmap (which is dropped and re-read, not swapped), or keep the anonymous footprint well under 5 GB.
- Still to do: the same probe with PocketPal open (`tools/adb/step0.sh pocketpal_open`).

## Updated generation ceilings (at 67 GB/s, weights read once per token)
| Model | Weights | Ceiling |
|---|---|---|
| 4B at 4-bit | about 2.4 GB | **about 28 tok/s** (the plan estimated 35) |
| 8B at 3-bit | about 3.3 GB | **about 20 tok/s** (the plan estimated 25) |
| 8B at about 3.5 bits | about 3.7 GB | about 18 tok/s |

Speculative decoding and fewer bits remain the only ways past these limits.

## Open items
- [x] Unsigned PD from adb shell: **yes**.
- [ ] Unsigned PD from inside an app.
- [ ] A tuned GPU bandwidth kernel.
- [ ] NPU (HVX) bandwidth, once the Hexagon SDK is installed.
- [ ] Memory ceiling with PocketPal open.
- [ ] Current state of llama.cpp's Hexagon/OpenCL backends, Genie model support, and MLC.
