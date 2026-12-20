package dev.rm10.inference

enum class MetricCategory(
    val title: String,
    val unit: String,
    val higherIsBetter: Boolean,
    val subtitle: String
) {
    DECODE("Decode", "tok/s", true, "Qwen3-4B Q4_0 token generation speed (higher is better)"),
    PREFILL("Prefill", "tok/s", true, "pp512 prompt ingestion throughput (higher is better)"),
    ENERGY("Energy", "J/tok", false, "Unplugged 10-min sustained total energy per token (lower is better)"),
    COLD("Cold Start", "s", false, "Evicted page-cache time to first token (lower is better)"),
    QUALITY("Quality", "KLD", false, "KL divergence vs F16 reference on WikiText-2 (lower is better)")
}

data class LeaderboardEntry(
    val label: String,
    val detail: String,
    val value: Float,
    val isOurs: Boolean,
    val isRecord: Boolean = false
)

object LeaderboardData {
    // Verified on-device measurements from RedMagic 10 Pro (SM8750, Rise + 100% fan)
    // Sources: results/STEP2_OURS.md, results/STEP3_HYBRID.md, results/STEP4_1_SPECULATIVE.md
    fun entriesFor(category: MetricCategory): List<LeaderboardEntry> = when (category) {
        MetricCategory.DECODE -> listOf(
            LeaderboardEntry("Ours v4 EAGLE-3 (Code)", "1.47x spec · 85.1 GB/s eff · 0 KLD", 35.92f, isOurs = true, isRecord = true),
            LeaderboardEntry("Ours v4 EAGLE-3 (Math)", "1.46x spec · 83.3 GB/s eff · 0 KLD", 35.15f, isOurs = true),
            LeaderboardEntry("Ours v4 EAGLE-3 (Prose)", "1.22x spec · 69.4 GB/s eff · 0 KLD", 29.30f, isOurs = true),
            LeaderboardEntry("Ours v3 Hybrid (Base)", "6 perf cores · 58.7 GB/s", 24.76f, isOurs = true),
            LeaderboardEntry("Qualcomm Genie NPU", "HTP INT4 · W4A16", 24.66f, isOurs = false),
            LeaderboardEntry("Ours v2 Pure CPU", "6 perf cores · Q4_0_4ROW", 24.62f, isOurs = true),
            LeaderboardEntry("llama.cpp GPU (OpenCL)", "Adreno 830 Q4_0", 23.81f, isOurs = false),
            LeaderboardEntry("llama.cpp Hexagon", "HTP v79 Q4_0", 23.09f, isOurs = false),
            LeaderboardEntry("llama.cpp CPU", "8 Oryon threads", 21.84f, isOurs = false)
        )

        MetricCategory.PREFILL -> listOf(
            LeaderboardEntry("Ours v3/v4 Hybrid HTP", "HTP v79 FP16 FA · zero-copy Q8 KV", 2432.5f, isOurs = true, isRecord = true),
            LeaderboardEntry("llama.cpp Hexagon", "HTP v79 careful", 1806.0f, isOurs = false),
            LeaderboardEntry("Qualcomm Genie NPU", "HTP INT4", 1188.0f, isOurs = false),
            LeaderboardEntry("llama.cpp GPU (OpenCL)", "Adreno 830", 856.0f, isOurs = false),
            LeaderboardEntry("llama.cpp CPU", "8 Oryon threads", 514.0f, isOurs = false),
            LeaderboardEntry("Ours v2 Pure CPU", "8 Oryon threads", 351.0f, isOurs = true)
        )

        MetricCategory.ENERGY -> listOf(
            LeaderboardEntry("Ours v3 Hybrid", "22.09 tok/s sust · 11.63 W mean", 0.558f, isOurs = true, isRecord = true),
            LeaderboardEntry("Ours v2 Pure CPU", "21.92 tok/s sust · 14.07 W mean", 0.642f, isOurs = true),
            LeaderboardEntry("Qualcomm Genie NPU", "20.23 tok/s sust · 14.51 W mean", 0.717f, isOurs = false),
            LeaderboardEntry("llama.cpp GPU (OpenCL)", "20.69 tok/s sust · 15.17 W mean", 0.733f, isOurs = false),
            LeaderboardEntry("llama.cpp Hexagon", "19.86 tok/s sust · 14.58 W mean", 0.734f, isOurs = false),
            LeaderboardEntry("llama.cpp CPU", "18.88 tok/s sust · 15.67 W mean", 0.830f, isOurs = false)
        )

        MetricCategory.COLD -> listOf(
            LeaderboardEntry("Ours v2 Pure CPU", "Cached: 0.250s · zero-copy mmap", 1.384f, isOurs = true, isRecord = true),
            LeaderboardEntry("Ours v3/v4 Hybrid", "Cached: 0.540s · HTP + mmap", 1.428f, isOurs = true),
            LeaderboardEntry("llama.cpp CPU", "GGUF mmap", 1.595f, isOurs = false),
            LeaderboardEntry("llama.cpp GPU (OpenCL)", "OpenCL kernel cache", 4.749f, isOurs = false),
            LeaderboardEntry("llama.cpp Hexagon", "HTP repack on load", 6.956f, isOurs = false),
            LeaderboardEntry("Qualcomm Genie NPU", "QNN context binary", 7.110f, isOurs = false)
        )

        MetricCategory.QUALITY -> listOf(
            LeaderboardEntry("Ours v3/v4 Hybrid", "PPL 9.503 · Top-1 89.6% · EAGLE-3 0.00 Δ", 0.0604f, isOurs = true, isRecord = true),
            LeaderboardEntry("Ours v2 Pure CPU", "PPL 9.524 · Top-1 89.6%", 0.0612f, isOurs = true),
            LeaderboardEntry("llama.cpp CPU", "PPL 9.514 · Top-1 89.6%", 0.0616f, isOurs = false),
            LeaderboardEntry("llama.cpp Hexagon", "PPL 9.516 · Top-1 89.4%", 0.0628f, isOurs = false),
            LeaderboardEntry("llama.cpp GPU (OpenCL)", "PPL 9.597 · Top-1 89.4%", 0.0672f, isOurs = false),
            LeaderboardEntry("Qualcomm Genie NPU", "PPL 9.889 · Top-1 86.0% (INT4)", 0.1135f, isOurs = false)
        )
    }
}
