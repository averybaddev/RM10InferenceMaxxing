package dev.rm10.inference

import org.json.JSONObject

interface TokenCallback {
    fun onToken(
        utf8Bytes: ByteArray,
        genCount: Int,
        tokPerSec: Double,
        ttftMs: Double,
        effGbs: Double,
        ctxUsed: Int,
        tokPerCycle: Double,
        accPct: Double
    )
}

interface BenchProgressCallback {
    fun onProgress(stage: String, pct: Int, detail: String)
}

data class EngineStatus(
    val loaded: Boolean = false,
    val tokLoaded: Boolean = false,
    val backend: String = "unloaded",
    val htpActive: Boolean = false,
    val pssMb: Long = 0,
    val rssMb: Long = 0,
    val freeRamMb: Long = 0,
    val ctxUsed: Int = 0,
    val maxCtx: Int = 4096,
    val eagle3Loaded: Boolean = false,
    val eagle3Enabled: Boolean = false,
    val ngramEnabled: Boolean = false,
    val specMode: Int = 1,
    val specK: Int = 5
)

data class LoadResult(
    val ok: Boolean,
    val loadSeconds: Double = 0.0,
    val backend: String = "",
    val pssMb: Long = 0,
    val freeRamMb: Long = 0,
    val eagle3Loaded: Boolean = false,
    val htpActive: Boolean = false,
    val error: String = ""
)

data class ChatTurnSummary(
    val ok: Boolean,
    val promptTokens: Int = 0,
    val genTokens: Int = 0,
    val ttftMs: Double = 0.0,
    val ppTps: Double = 0.0,
    val tgTps: Double = 0.0,
    val effGbs: Double = 0.0,
    val ctxUsed: Int = 0,
    val maxCtx: Int = 4096,
    val tokPerCycle: Double = 1.0,
    val accPct: Double = 0.0,
    val specCycles: Int = 0,
    val stopped: Boolean = false,
    val hitEos: Boolean = true,
    val backend: String = "",
    val error: String = ""
)

data class BenchItem(
    val name: String,
    val ppTps: Double = 0.0,
    val tgTps: Double = 0.0,
    val baseTps: Double = 0.0,
    val speedup: Double = 1.0,
    val effGbs: Double = 0.0,
    val ttftMs: Double = 0.0,
    val tokPerCycle: Double = 1.0,
    val accPct: Double = 0.0
)

data class BenchReport(
    val ok: Boolean,
    val suite: String,
    val backend: String,
    val timestamp: String,
    val items: List<BenchItem>,
    val pssMb: Long,
    val freeRamMb: Long,
    val stopped: Boolean,
    val rawJson: String,
    val error: String = ""
)

object NativeEngine {
    init {
        System.loadLibrary("rm10_jni")
    }

    external fun nativeInit(nativeLibDir: String, tokenizerPath: String): String
    external fun nativeLoadModel(
        modelPath: String,
        eagle3Path: String?,
        useHtp: Boolean,
        useEagle3: Boolean,
        useNgram: Boolean,
        maxCtx: Int
    ): String

    external fun nativeUnload()
    external fun nativeReset()
    external fun nativeStop()
    external fun nativeSetSpec(
        enableEagle3: Boolean,
        enableNgram: Boolean,
        specMode: Int,
        specK: Int
    ): Boolean

    external fun nativeGetStatus(): String

    external fun nativeChatTurn(
        userPrompt: String,
        systemPrompt: String,
        maxNewTokens: Int,
        isFirstTurn: Boolean,
        callback: TokenCallback
    ): String

    external fun nativeRunBench(
        suiteName: String,
        callback: BenchProgressCallback
    ): String

    fun parseStatus(jsonStr: String): EngineStatus {
        val j = JSONObject(jsonStr)
        return EngineStatus(
            loaded = j.optBoolean("loaded", false),
            tokLoaded = j.optBoolean("tok_loaded", false),
            backend = j.optString("backend", "unloaded"),
            htpActive = j.optBoolean("htp_active", false),
            pssMb = j.optLong("pss_mb", 0),
            rssMb = j.optLong("rss_mb", 0),
            freeRamMb = j.optLong("free_ram_mb", 0),
            ctxUsed = j.optInt("ctx_used", 0),
            maxCtx = j.optInt("max_ctx", 4096),
            eagle3Loaded = j.optBoolean("eagle3_loaded", false),
            eagle3Enabled = j.optBoolean("eagle3_enabled", false),
            ngramEnabled = j.optBoolean("ngram_enabled", false),
            specMode = j.optInt("spec_mode", 1),
            specK = j.optInt("spec_k", 5)
        )
    }

    fun parseLoadResult(jsonStr: String): LoadResult {
        val j = JSONObject(jsonStr)
        return LoadResult(
            ok = j.optBoolean("ok", false),
            loadSeconds = j.optDouble("load_s", 0.0),
            backend = j.optString("backend", ""),
            pssMb = j.optLong("pss_mb", 0),
            freeRamMb = j.optLong("free_ram_mb", 0),
            eagle3Loaded = j.optBoolean("eagle3_loaded", false),
            htpActive = j.optBoolean("htp_active", false),
            error = j.optString("error", "")
        )
    }

    fun parseChatSummary(jsonStr: String): ChatTurnSummary {
        val j = JSONObject(jsonStr)
        return ChatTurnSummary(
            ok = j.optBoolean("ok", false),
            promptTokens = j.optInt("prompt_tokens", 0),
            genTokens = j.optInt("gen_tokens", 0),
            ttftMs = j.optDouble("ttft_ms", 0.0),
            ppTps = j.optDouble("pp_tps", 0.0),
            tgTps = j.optDouble("tg_tps", 0.0),
            effGbs = j.optDouble("eff_gbs", 0.0),
            ctxUsed = j.optInt("ctx_used", 0),
            maxCtx = j.optInt("max_ctx", 4096),
            tokPerCycle = j.optDouble("tok_per_cycle", 1.0),
            accPct = j.optDouble("acc_pct", 0.0),
            specCycles = j.optInt("spec_cycles", 0),
            stopped = j.optBoolean("stopped", false),
            hitEos = j.optBoolean("hit_eos", true),
            backend = j.optString("backend", ""),
            error = j.optString("error", "")
        )
    }

    fun parseBenchReport(jsonStr: String, timestamp: String): BenchReport {
        val j = JSONObject(jsonStr)
        val arr = j.optJSONArray("results")
        val items = mutableListOf<BenchItem>()
        if (arr != null) {
            for (i in 0 until arr.length()) {
                val it = arr.getJSONObject(i)
                items.add(
                    BenchItem(
                        name = it.optString("name", "Item $i"),
                        ppTps = it.optDouble("pp_tps", 0.0),
                        tgTps = it.optDouble("tg_tps", 0.0),
                        baseTps = it.optDouble("base_tps", 0.0),
                        speedup = it.optDouble("speedup", 1.0),
                        effGbs = it.optDouble("eff_gbs", 0.0),
                        ttftMs = it.optDouble("ttft_ms", 0.0),
                        tokPerCycle = it.optDouble("tok_per_cycle", 1.0),
                        accPct = it.optDouble("acc_pct", 0.0)
                    )
                )
            }
        }
        return BenchReport(
            ok = j.optBoolean("ok", false),
            suite = j.optString("suite", ""),
            backend = j.optString("backend", ""),
            timestamp = timestamp,
            items = items,
            pssMb = j.optLong("pss_mb", 0),
            freeRamMb = j.optLong("free_ram_mb", 0),
            stopped = j.optBoolean("stopped", false),
            rawJson = jsonStr,
            error = j.optString("error", "")
        )
    }
}
