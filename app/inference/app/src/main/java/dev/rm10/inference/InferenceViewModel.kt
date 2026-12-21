package dev.rm10.inference

import android.app.Application
import android.content.Intent
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

data class ChatMessage(
    val id: Long,
    val isUser: Boolean,
    val text: String,
    val isStreaming: Boolean = false,
    val tokPerSec: Double = 0.0,
    val ttftMs: Double = 0.0,
    val effGbs: Double = 0.0,
    val genTokens: Int = 0,
    val tokPerCycle: Double = 1.0,
    val accPct: Double = 0.0,
    val backend: String = "",
    val error: String? = null,
    val chatFull: Boolean = false,
    val note: String? = null
)

/** One line about the engine for the person using the app. */
data class Notice(val text: String, val isError: Boolean = false)

/** The three setups worth choosing between. Speeds: results/STEP3_HYBRID.md and STEP4_1_SPECULATIVE.md. */
enum class EngineMode(val title: String, val sub: String, val useHtp: Boolean, val useEagle3: Boolean) {
    FASTEST("Fastest", "NPU reads, CPU writes, a small model drafts ahead. 29–36 tok/s", true, true),
    NO_DRAFT("No drafting", "NPU reads, CPU writes. About 25 tok/s", true, false),
    CPU_ONLY("CPU only", "Same writing speed, but reads prompts about 20 times slower", false, false);

    companion object {
        fun of(c: EngineConfigUi) = entries.firstOrNull { it.useHtp == c.useHtp && it.useEagle3 == c.useEagle3 && !c.useNgram && c.specMode == 1 }
    }
}

data class ModelFilesState(
    val modelsDirPath: String = "",
    val modelFile: File? = null,
    val eagle3File: File? = null,
    val tokenizerFile: File? = null
)

data class EngineConfigUi(
    val useHtp: Boolean = true,
    val useEagle3: Boolean = true,
    val useNgram: Boolean = false,
    val specMode: Int = 1, // 0=chain, 1=adaptive, 2=tree
    val specK: Int = 5,
    val maxCtx: Int = 4096,
    val maxNewTokens: Int = 1024,
    val systemPrompt: String = "You are a concise, technically accurate assistant running locally on a RedMagic 10 Pro (Snapdragon 8 Elite)."
)

data class LiveGenMetrics(
    val isGenerating: Boolean = false,
    val liveTokPerSec: Double = 0.0,
    val liveTtftMs: Double = 0.0,
    val liveEffGbs: Double = 0.0,
    val liveTokPerCycle: Double = 1.0,
    val liveAccPct: Double = 0.0,
    val liveGenTokens: Int = 0
)

data class BenchUiState(
    val isRunning: Boolean = false,
    val stage: String = "",
    val progressPct: Int = 0,
    val detail: String = "",
    val latestReport: BenchReport? = null,
    val history: List<BenchReport> = emptyList()
)

/** Redrawing the reply takes CPU time from the engine: 12 times a second still reads as continuous. */
private const val UI_PUSH_MS = 80L

class InferenceViewModel(application: Application) : AndroidViewModel(application) {
    private val appCtx = application.applicationContext
    private val engineDispatcher = Executors.newSingleThreadExecutor { r ->
        Thread(r, "RM10-Engine").apply { priority = Thread.MAX_PRIORITY }
    }.asCoroutineDispatcher()

    val telemetryMonitor = TelemetryMonitor(appCtx)
    val telemetry: StateFlow<DeviceTelemetry> = telemetryMonitor.state

    private val _files = MutableStateFlow(ModelFilesState())
    val files: StateFlow<ModelFilesState> = _files.asStateFlow()

    private val _status = MutableStateFlow(EngineStatus())
    val status: StateFlow<EngineStatus> = _status.asStateFlow()

    private val _config = MutableStateFlow(EngineConfigUi())
    val config: StateFlow<EngineConfigUi> = _config.asStateFlow()

    private val _isLoading = MutableStateFlow(false)
    val isLoading: StateFlow<Boolean> = _isLoading.asStateFlow()

    private val _notice = MutableStateFlow<Notice?>(null)
    val notice: StateFlow<Notice?> = _notice.asStateFlow()

    private val prefs = application.getSharedPreferences("ui", Application.MODE_PRIVATE)
    private val _theme = MutableStateFlow(prefs.getString("theme", null))
    val theme: StateFlow<String?> = _theme.asStateFlow()

    fun setTheme(id: String) {
        _theme.value = id
        prefs.edit().putString("theme", id).apply()
    }

    private val _messages = MutableStateFlow<List<ChatMessage>>(emptyList())
    val messages: StateFlow<List<ChatMessage>> = _messages.asStateFlow()

    private val _liveGen = MutableStateFlow(LiveGenMetrics())
    val liveGen: StateFlow<LiveGenMetrics> = _liveGen.asStateFlow()

    private val _bench = MutableStateFlow(BenchUiState())
    val bench: StateFlow<BenchUiState> = _bench.asStateFlow()

    private var nextMsgId = 1L
    private var hasCompletedFirstTurn = false

    init {
        telemetryMonitor.start(viewModelScope)
        loadSavedBenchHistory()
        scanModelsAndAutoLoad()
    }

    fun scanModelsAndAutoLoad(autoLoad: Boolean = true) {
        val dir = appCtx.getExternalFilesDir("models") ?: File(appCtx.filesDir, "models")
        if (!dir.exists()) dir.mkdirs()

        val all = dir.listFiles()?.toList().orEmpty()
        val model = all.firstOrNull { it.name.endsWith(".rm10") }
        val eagle3 = all.firstOrNull { it.name.endsWith(".rm10e3") }
        val tok = all.firstOrNull { it.name.endsWith(".rm10tok") }

        _files.value = ModelFilesState(
            modelsDirPath = dir.absolutePath,
            modelFile = model,
            eagle3File = eagle3,
            tokenizerFile = tok
        )

        if (autoLoad && model != null && tok != null) {
            loadEngine()
        } else if (model == null || tok == null) {
            _notice.value = Notice("The model files are not on this phone yet.", isError = true)
        }
    }

    fun loadEngine() {
        val f = _files.value
        val model = f.modelFile
        val tok = f.tokenizerFile
        if (model == null || tok == null) {
            _notice.value = Notice("The model files are not on this phone yet.", isError = true)
            return
        }
        val cfg = _config.value
        viewModelScope.launch(engineDispatcher) {
            _isLoading.value = true
            _notice.value = null
            try {
                val initJson = NativeEngine.nativeInit(
                    appCtx.applicationInfo.nativeLibraryDir,
                    tok.absolutePath
                )
                val loadJson = NativeEngine.nativeLoadModel(
                    modelPath = model.absolutePath,
                    eagle3Path = f.eagle3File?.absolutePath,
                    useHtp = cfg.useHtp,
                    useEagle3 = cfg.useEagle3 && (f.eagle3File != null),
                    useNgram = cfg.useNgram,
                    maxCtx = cfg.maxCtx
                )
                val res = NativeEngine.parseLoadResult(loadJson)
                val st = NativeEngine.parseStatus(NativeEngine.nativeGetStatus())
                _status.value = st
                hasCompletedFirstTurn = false
                _messages.value = emptyList()      // loading empties the engine's memory of the chat
                if (res.ok) {
                    _notice.value = Notice("Loaded in ${"%.1f".format(Locale.US, res.loadSeconds)} s")
                } else {
                    _notice.value = Notice("The model could not be loaded: ${res.error.ifEmpty { initJson }}", isError = true)
                }
            } catch (t: Throwable) {
                _notice.value = Notice("The engine failed: ${t.message}", isError = true)
            } finally {
                _isLoading.value = false
            }
        }
    }

    fun unloadEngine() {
        viewModelScope.launch(engineDispatcher) {
            NativeEngine.nativeUnload()
            _status.value = NativeEngine.parseStatus(NativeEngine.nativeGetStatus())
            _messages.value = emptyList()
            hasCompletedFirstTurn = false
            _notice.value = null
        }
    }

    fun applyMode(mode: EngineMode) {
        val prevHtp = _config.value.useHtp
        _config.update {
            it.copy(
                useHtp = mode.useHtp,
                useEagle3 = mode.useEagle3,
                useNgram = false,
                specMode = 1
            )
        }
        if (!_status.value.loaded || prevHtp != mode.useHtp) {
            loadEngine()
        } else {
            applySpecLive()
        }
    }

    fun updateConfig(transform: (EngineConfigUi) -> EngineConfigUi) {
        val old = _config.value
        val updated = transform(old)
        _config.value = updated
        if (!_status.value.loaded) return
        if (old.useHtp != updated.useHtp || old.maxCtx != updated.maxCtx) {
            loadEngine()
        } else if (old.useEagle3 != updated.useEagle3 ||
            old.useNgram != updated.useNgram ||
            old.specMode != updated.specMode ||
            old.specK != updated.specK
        ) {
            applySpecLive()
        }
    }

    private fun applySpecLive() {
        val cfg = _config.value
        viewModelScope.launch(engineDispatcher) {
            NativeEngine.nativeSetSpec(cfg.useEagle3, cfg.useNgram, cfg.specMode, cfg.specK)
            _status.value = NativeEngine.parseStatus(NativeEngine.nativeGetStatus())
            hasCompletedFirstTurn = false
            _messages.value = emptyList()
        }
    }

    fun newChat() {
        if (_liveGen.value.isGenerating) {
            NativeEngine.nativeStop()
        }
        viewModelScope.launch(engineDispatcher) {
            NativeEngine.nativeReset()
            _status.value = NativeEngine.parseStatus(NativeEngine.nativeGetStatus())
            _messages.value = emptyList()
            hasCompletedFirstTurn = false
        }
    }

    fun stopGeneration() {
        NativeEngine.nativeStop()
    }

    fun sendMessage(prompt: String) {
        val clean = prompt.trim()
        if (clean.isEmpty() || _liveGen.value.isGenerating || _isLoading.value || _bench.value.isRunning) return
        if (!_status.value.loaded) {
            return
        }

        val userId = nextMsgId++
        val asstId = nextMsgId++
        _messages.update {
            it + ChatMessage(id = userId, isUser = true, text = clean) +
                ChatMessage(id = asstId, isUser = false, text = "", isStreaming = true)
        }
        _liveGen.value = LiveGenMetrics(isGenerating = true)

        val cfg = _config.value
        val isFirst = !hasCompletedFirstTurn

        viewModelScope.launch(engineDispatcher) {
            val sb = StringBuilder()
            var lastUiPush = 0L

            val cb = object : TokenCallback {
                override fun onToken(
                    utf8Bytes: ByteArray,
                    genCount: Int,
                    tokPerSec: Double,
                    ttftMs: Double,
                    effGbs: Double,
                    ctxUsed: Int,
                    tokPerCycle: Double,
                    accPct: Double
                ) {
                    val piece = String(utf8Bytes, Charsets.UTF_8)
                    sb.append(piece)
                    val now = System.currentTimeMillis()
                    if (now - lastUiPush >= UI_PUSH_MS || genCount <= 3) {
                        lastUiPush = now
                        val snap = sb.toString()
                        _messages.update { list ->
                            list.map { m ->
                                if (m.id == asstId) m.copy(
                                    text = snap,
                                    tokPerSec = tokPerSec,
                                    ttftMs = ttftMs,
                                    effGbs = effGbs,
                                    genTokens = genCount,
                                    tokPerCycle = tokPerCycle,
                                    accPct = accPct
                                ) else m
                            }
                        }
                        _liveGen.value = LiveGenMetrics(
                            isGenerating = true,
                            liveTokPerSec = tokPerSec,
                            liveTtftMs = ttftMs,
                            liveEffGbs = effGbs,
                            liveTokPerCycle = tokPerCycle,
                            liveAccPct = accPct,
                            liveGenTokens = genCount
                        )
                        _status.update { it.copy(ctxUsed = ctxUsed) }
                    }
                }
            }

            try {
                val resJson = NativeEngine.nativeChatTurn(
                    userPrompt = clean,
                    systemPrompt = cfg.systemPrompt,
                    maxNewTokens = cfg.maxNewTokens,
                    isFirstTurn = isFirst,
                    callback = cb
                )
                val summary = NativeEngine.parseChatSummary(resJson)
                val finalText = if (summary.ok) {
                    hasCompletedFirstTurn = true
                    sb.toString()
                } else ""
                val full = !summary.ok && summary.error.startsWith("Context limit")
                _messages.update { list ->
                    list.map { m ->
                        if (m.id == asstId) m.copy(
                            text = finalText,
                            isStreaming = false,
                            tokPerSec = summary.tgTps,
                            ttftMs = summary.ttftMs,
                            effGbs = summary.effGbs,
                            genTokens = summary.genTokens,
                            tokPerCycle = summary.tokPerCycle,
                            accPct = summary.accPct,
                            backend = summary.backend,
                            error = when {
                                summary.ok -> null
                                full -> "This chat is full. Start a new one to continue."
                                else -> "The engine could not answer: ${summary.error}"
                            },
                            chatFull = full,
                            note = when {
                                !summary.ok || summary.hitEos -> null
                                summary.stopped -> "Stopped."
                                summary.ctxUsed + 4 >= summary.maxCtx -> "This chat is full. Start a new one to continue."
                                else -> "Cut off at ${summary.genTokens} tokens. You can raise the limit in Engine."
                            }
                        ) else m
                    }
                }
                _status.value = NativeEngine.parseStatus(NativeEngine.nativeGetStatus())
            } catch (t: Throwable) {
                _messages.update { list ->
                    list.map { m ->
                        if (m.id == asstId) m.copy(
                            error = "The engine failed: ${t.message}",
                            isStreaming = false
                        ) else m
                    }
                }
            } finally {
                _liveGen.update { it.copy(isGenerating = false) }
            }
        }
    }

    fun runBenchmark(suite: String) {
        if (_bench.value.isRunning || _liveGen.value.isGenerating || _isLoading.value) return
        if (!_status.value.loaded) {
            return
        }

        _bench.update {
            it.copy(
                isRunning = true,
                stage = "Starting $suite...",
                progressPct = 2,
                detail = "Resetting KV cache..."
            )
        }

        viewModelScope.launch(engineDispatcher) {
            val cb = object : BenchProgressCallback {
                override fun onProgress(stage: String, pct: Int, detail: String) {
                    _bench.update {
                        it.copy(stage = stage, progressPct = pct, detail = detail)
                    }
                }
            }
            try {
                val raw = NativeEngine.nativeRunBench(suite, cb)
                val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
                val report = NativeEngine.parseBenchReport(raw, ts)
                saveBenchReport(report)
                _status.value = NativeEngine.parseStatus(NativeEngine.nativeGetStatus())
                hasCompletedFirstTurn = false
                _messages.value = emptyList()
                _bench.update {
                    it.copy(
                        isRunning = false,
                        progressPct = 100,
                        latestReport = report,
                        history = listOf(report) + it.history.take(19)
                    )
                }
            } catch (t: Throwable) {
                _bench.update {
                    it.copy(isRunning = false, stage = "Error", detail = t.message ?: "Unknown")
                }
            }
        }
    }

    fun stopBenchmark() {
        NativeEngine.nativeStop()
    }

    private fun saveBenchReport(report: BenchReport) {
        if (!report.ok) return
        runCatching {
            val dir = appCtx.getExternalFilesDir("results") ?: File(appCtx.filesDir, "results")
            if (!dir.exists()) dir.mkdirs()
            val fname = "bench-${report.suite}-${SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())}.json"
            File(dir, fname).writeText(report.rawJson)
        }
    }

    private fun loadSavedBenchHistory() {
        viewModelScope.launch(engineDispatcher) {
            val dir = appCtx.getExternalFilesDir("results") ?: return@launch
            val files = dir.listFiles { f -> f.name.endsWith(".json") }
                ?.sortedByDescending { it.lastModified() }
                ?.take(15)
                .orEmpty()
            val parsed = files.mapNotNull { f ->
                runCatching {
                    val ts = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(Date(f.lastModified()))
                    NativeEngine.parseBenchReport(f.readText(), ts)
                }.getOrNull()
            }
            _bench.update { it.copy(history = parsed, latestReport = parsed.firstOrNull()) }
        }
    }

    fun buildShareIntent(report: BenchReport): Intent {
        return Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, "RM10 Inference Benchmark (${report.suite} · ${report.timestamp})")
            putExtra(Intent.EXTRA_TEXT, report.rawJson)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
    }

    override fun onCleared() {
        super.onCleared()
        NativeEngine.nativeStop()
        engineDispatcher.close()
    }
}
