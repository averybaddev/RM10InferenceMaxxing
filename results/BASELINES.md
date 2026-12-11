# Step 1 baselines — Qwen3-4B-Instruct-2507, greedy, Rise mode, 5 cooldown-gated reps (median, min–max)

| test   | llama.cpp CPU Q4_0 (plain) | Genie NPU w4a16 (QAIRT 2.51, AI Hub 0.68) |
|--------|----------------------------|-------------------------------------------|
| pp512  | 130.94 (126.79–134.22)     | 2197.8 (2032.5–2247.2), TTFT 233 ms       |
| pp2048 | 98.23 (97.04–98.77)        | 1941.8 (1938.0–1953.1), TTFT 1055 ms      |
| tg128  | 25.29 (24.70–25.35)        | 23.93 (23.85–24.31)                       |
| tg512  | 21.89 (20.02–22.23)        | 23.90 (23.48–24.19)                       |

All runs: thermal status 0 throughout, battery <= 39 C.
Genie model load (init) ~4.1 s per process; bundle context 4096, so no pp8192.
Genie uses the bundle's default engine settings (n-threads 3, cpu-mask 0xe0, burst) — not yet tuned.
Details: results/llamacpp/CPU_BASELINE.md, results/genie/*-baseline-*/summary.json.
Quality gate (perplexity / KL) not yet run for either engine.
