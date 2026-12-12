# Step 1 baselines — Qwen3-4B-Instruct-2507, greedy, Rise mode, 5 cooldown-gated reps (median, min–max)

| test   | llama.cpp CPU Q4_0 (plain) | llama.cpp GPU OpenCL Q4_0 | Genie NPU w4a16 (QAIRT 2.51, AI Hub 0.68) |
|--------|----------------------------|---------------------------|-------------------------------------------|
| pp512  | 130.94 (126.79–134.22)     | 269.98 (266.08–271.36)    | 2197.8 (2032.5–2247.2), TTFT 233 ms       |
| pp2048 | 98.23 (97.04–98.77)        | 199.67 (198.78–200.73)    | 1941.8 (1938.0–1953.1), TTFT 1055 ms      |
| pp8192 | pending                    | 104.83 (104.71–107.66)    | not possible (4096 context)               |
| tg128  | 25.29 (24.70–25.35)        | 21.00 (20.94–21.02)       | 23.93 (23.85–24.31)                       |
| tg512  | 21.89 (20.02–22.23)        | 20.77 (20.75–20.80)       | 23.90 (23.48–24.19)                       |

OpenCL: Adreno 830, -ngl 99, 2 CPU threads (0xc0), pp8192 rep 5 started from a much colder phone
(18 C battery vs 32–37 C), hence the 107.66 max; its earlier reps reached thermal status 2.
The "Q4_0" GGUF keeps its embedding/output matrix in Q6_K.
All other runs: thermal status 0 throughout, battery <= 39 C.
Genie model load (init) ~4.1 s per process; bundle context 4096, so no pp8192.
Genie uses the bundle's default engine settings (n-threads 3, cpu-mask 0xe0, poll, burst); the sweep below found nothing better.
Details: results/llamacpp/CPU_BASELINE.md, results/genie/*-baseline-*/summary.json.

## Quality gate — wikitext-2 test, n_ctx 512, 40 chunks (10,200 scored tokens), vs F16 reference

| engine                      | PPL (F16 9.2063)      | KLD             | same top-1 | RMS Δp  |
|-----------------------------|-----------------------|-----------------|------------|---------|
| llama.cpp CPU Q4_0          | 9.4499 (+2.6%)        | 0.0530 ± 0.0014 | 90.0%      | 7.3%    |
| llama.cpp GPU OpenCL Q4_0 * | 9.5966 (+4.2%)        | 0.0594 ± 0.0015 | 89.4%      | 7.8%    |
| Genie NPU w4a16 (AI Hub)    | 9.8888 (+7.4%)        | 0.1135 ± 0.0029 | 86.0%      | 10.5%   |

\* Needs our work-group patch; stock llama.cpp aborts here (results/quality/OPENCL_KLD_CRASH.md). Speeds are from the stock build.

Reference: llama-perplexity --kl-divergence-base on the PC from the F16 GGUF (tools/bench/quality.sh make-base).
llama.cpp: llama-perplexity --kl-divergence on the phone. Genie: native/engines/genie/genie_kld (same tokens and
scored positions; teacher-forced custom sampler, so scored logits come from Genie's decode graph).
Genie's genie-t2t-run accuracy path only reports PPL, hence the custom tool.
Genie tuning sweep (n-threads/cpu-mask/poll, results/genie/*sweep*): defaults are best; poll=false costs ~15%.
