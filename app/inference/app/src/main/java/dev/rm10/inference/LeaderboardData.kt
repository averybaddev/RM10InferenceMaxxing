package dev.rm10.inference

enum class MetricCategory(val title: String, val unit: String, val digits: Int, val higherIsBetter: Boolean, val summary: String, val method: String) {
    DECODE(
        "Writing", "tok/s", 1, true,
        "With drafting, our engine writes faster than anything else we tested. Without it, llama.cpp on the CPU is slightly ahead.",
        "Drafting rows write 256 tokens from real chat prompts. The others write 128 tokens (tg128)."
    ),
    PREFILL(
        "Reading", "tok/s", 0, true,
        "llama.cpp on the NPU still reads prompts faster than our engine, by 14% at similar accuracy and 28% at its quickest setting.",
        "Reading a 512-token prompt (pp512)."
    ),
    ENERGY(
        "Energy", "J/token", 3, false,
        "Our engine uses the least energy per token, 22% less than the best other engine.",
        "Whole phone, unplugged, writing without a break until the battery reached 44 °C. Shorter is better. Drafting not measured yet."
    ),
    COLD(
        "Cold start", "s", 2, false,
        "Our engine gives its first word about a second sooner than the best other engine.",
        "From launch to the first token, with the model files not in memory. Shorter is better."
    ),
    QUALITY(
        "Accuracy", "KLD", 4, false,
        "On the CPU our engine is level with llama.cpp. Reading on the NPU costs a little accuracy.",
        "Distance from the full-precision model on WikiText-2. Shorter is better. Drafting does not change it."
    )
}

data class LeaderboardEntry(val label: String, val detail: String, val value: Float, val isOurs: Boolean = false)

/**
 * Medians measured on this phone. Every number is copied from results/BASELINES.md, STEP2_OURS.md,
 * STEP3_HYBRID.md or STEP4_1_SPECULATIVE.md: change those first, then this.
 */
object LeaderboardData {
    private fun ours(label: String, detail: String, value: Float) = LeaderboardEntry(label, detail, value, isOurs = true)

    private val rows = mapOf(
        MetricCategory.DECODE to listOf(
            ours("Ours, drafting: code", "1.47× its speed without drafting", 35.92f),
            ours("Ours, drafting: math", "1.46× its speed without drafting", 35.15f),
            ours("Ours, drafting: prose", "1.22× its speed without drafting", 29.30f),
            LeaderboardEntry("llama.cpp, CPU", "", 25.29f),
            ours("Ours, no drafting", "NPU and CPU", 24.76f),
            ours("Ours, CPU only", "First version", 24.69f),
            LeaderboardEntry("Qualcomm Genie, NPU", "", 23.93f),
            LeaderboardEntry("llama.cpp, NPU", "Default 8-bit", 22.80f),
            LeaderboardEntry("llama.cpp, GPU", "", 21.00f)
        ),
        MetricCategory.PREFILL to listOf(
            LeaderboardEntry("llama.cpp, NPU", "Default 8-bit, less accurate", 3103.2f),
            LeaderboardEntry("llama.cpp, NPU", "Careful 8-bit", 2768.5f),
            ours("Ours, NPU and CPU", "", 2432.46f),
            LeaderboardEntry("Qualcomm Genie, NPU", "", 2197.8f),
            LeaderboardEntry("llama.cpp, GPU", "", 269.98f),
            LeaderboardEntry("llama.cpp, CPU", "", 130.94f),
            ours("Ours, CPU only", "", 113.59f)
        ),
        MetricCategory.ENERGY to listOf(
            ours("Ours, NPU and CPU", "22.1 tok/s at 11.6 W", 0.558f),
            ours("Ours, CPU only", "20.5 tok/s at 11.8 W", 0.642f),
            LeaderboardEntry("Qualcomm Genie, NPU", "19.3 tok/s at 12.9 W", 0.717f),
            LeaderboardEntry("llama.cpp, GPU", "19.7 tok/s at 13.4 W", 0.733f),
            LeaderboardEntry("llama.cpp, NPU", "19.3 tok/s at 13.4 W", 0.734f),
            LeaderboardEntry("llama.cpp, CPU", "17.2 tok/s at 13.3 W", 0.830f)
        ),
        MetricCategory.COLD to listOf(
            ours("Ours, CPU only", "0.27 s when already in memory", 1.204f),
            ours("Ours, NPU and CPU", "0.54 s when already in memory", 1.428f),
            LeaderboardEntry("llama.cpp, CPU", "1.58 s when already in memory", 2.52f),
            LeaderboardEntry("llama.cpp, NPU", "3.77 s when already in memory", 3.85f),
            LeaderboardEntry("Qualcomm Genie, NPU", "4.29 s when already in memory", 4.16f),
            LeaderboardEntry("llama.cpp, GPU", "10.44 s when already in memory", 10.58f)
        ),
        MetricCategory.QUALITY to listOf(
            LeaderboardEntry("llama.cpp, CPU", "Same top word 90.0% of the time", 0.0530f),
            ours("Ours, CPU only", "Same top word 90.0% of the time", 0.0542f),
            LeaderboardEntry("llama.cpp, GPU", "Same top word 89.4% of the time", 0.0594f),
            LeaderboardEntry("llama.cpp, NPU, careful", "Same top word 89.4% of the time", 0.0599f),
            ours("Ours, NPU and CPU", "Same top word 89.6% of the time", 0.0604f),
            LeaderboardEntry("llama.cpp, NPU, default", "Same top word 88.3% of the time", 0.0709f),
            LeaderboardEntry("Qualcomm Genie, NPU", "Same top word 86.0% of the time", 0.1135f)
        )
    )

    fun entriesFor(category: MetricCategory): List<LeaderboardEntry> = rows.getValue(category)
}
