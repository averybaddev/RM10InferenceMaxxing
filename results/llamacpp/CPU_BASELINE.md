# llama.cpp CPU baseline — Qwen3-4B-Instruct-2507 Q4_0 (2.37 GB)

Commit 03ab4fa02, Rise mode, plugged in, 5 cooldown-gated reps per test, thermal status 0 throughout, battery <= 39 C.
Prefill at 8 threads (0xff), decode at 6 threads (0xfc) — best settings from the thread sweep.

| test   | plain (median, min–max) | KleidiAI (median, min–max) | Kleidi vs plain |
|--------|-------------------------|----------------------------|-----------------|
| pp512  | 130.94 (126.79–134.22)  | 114.02 (111.74–116.18)     | -12.9%          |
| pp2048 | 98.23 (97.04–98.77)     | 87.10 (86.06–88.20)        | -11.3%          |
| tg128  | 25.29 (24.70–25.35)     | 24.51 (24.47–24.53)        | -3.1%           |
| tg512  | 21.89 (20.02–22.23)     | 21.72 (21.28–21.86)        | -0.8%           |

Baseline to beat = plain build (its repacked i8mm Q4_0 kernels beat KleidiAI here).

Decode tg128 25.29 tok/s x 2.37 GB of weights ~= 60 GB/s effective, ~89% of the measured 67 GB/s read ceiling.

Caveat: plain ran at 19–23% battery, KleidiAI at 77–81%. Both stayed at thermal status 0; the gap is far larger than the spread, so the ordering is not in doubt.
