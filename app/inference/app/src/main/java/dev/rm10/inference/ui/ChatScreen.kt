package dev.rm10.inference.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsDraggedAsState
import androidx.compose.foundation.interaction.collectIsFocusedAsState
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Popup
import androidx.compose.ui.window.PopupProperties
import dev.rm10.inference.*
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

private val Starters = listOf(
    "Write an LRU cache in Python" to "Write a clean Python implementation of an LRU cache using a doubly linked list and dictionary with O(1) get and put operations, including type hints.",
    "When do the two trains meet?" to "A train leaves Station A at 9:00 AM traveling at 80 km/h. Another train leaves Station B, 420 km away, at 9:30 AM traveling toward Station A at 100 km/h. At what exact time and how far from Station A do they meet? Show step-by-step calculations.",
    "Why does memory limit AI speed?" to "Explain in 4 concise bullets how memory bandwidth limits mobile LLM decode and how speculative decoding gets past it without losing quality."
)

@Composable
fun ChatScreen(vm: InferenceViewModel, onMenu: () -> Unit, onEngine: () -> Unit) {
    val c = Ui.c
    val messages by vm.messages.collectAsState()
    val ctx = LocalContext.current
    val copy = remember(ctx) {
        { s: String -> (ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager).setPrimaryClip(ClipData.newPlainText("Reply", s)) }
    }

    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 11.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            IconBtn(Icons.Menu, "Menu", onMenu, boxed = true)
            Spacer(Modifier.width(12.dp))
            Wordmark(17.dp)
            Spacer(Modifier.weight(1f))
            if (messages.isNotEmpty()) IconBtn(Icons.Plus, "New chat", vm::newChat, boxed = true)
        }
        Divider()
        if (messages.isEmpty()) EmptyChat(vm, onEngine, Modifier.weight(1f))
        else Transcript(messages, copy, vm::newChat, Modifier.weight(1f))
        Composer(vm, messages.isNotEmpty(), onEngine)
    }
}

@Composable
private fun EmptyChat(vm: InferenceViewModel, onEngine: () -> Unit, modifier: Modifier) {
    val c = Ui.c
    val status by vm.status.collectAsState()
    val loading by vm.isLoading.collectAsState()
    val notice by vm.notice.collectAsState()
    Column(
        modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal = 14.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Spacer(Modifier.fillMaxWidth().height(110.dp))
        Text("How can I help?", color = c.text, style = Ui.title.copy(fontSize = 25.sp, lineHeight = 32.sp))
        Spacer(Modifier.height(8.dp))
        when {
            notice?.isError == true -> {
                Text(notice!!.text, Modifier.widthIn(max = 320.dp), color = c.bad, style = Ui.small, textAlign = TextAlign.Center)
                Spacer(Modifier.height(14.dp))
                Btn("Open engine settings", onEngine)
            }
            loading -> Muted("Loading the model…")
            !status.loaded -> {
                Muted("The model is not loaded.")
                Spacer(Modifier.height(14.dp))
                Btn("Load the model", vm::loadEngine, tone = Tone.Primary)
            }
            else -> Muted("Qwen3 4B, running entirely on this phone.")
        }
        Spacer(Modifier.height(30.dp))
        Starters.forEach { (title, prompt) ->
            Text(
                title,
                Modifier.padding(vertical = 4.dp).alpha(if (status.loaded) 1f else 0.45f).clip(CircleShape).border(1.dp, c.line, CircleShape)
                    .clickable(enabled = status.loaded, role = Role.Button) { vm.sendMessage(prompt) }.padding(horizontal = 16.dp, vertical = 11.dp),
                color = c.text, style = Ui.small
            )
        }
        Spacer(Modifier.height(16.dp))
    }
}

@Composable
private fun Transcript(messages: List<ChatMessage>, copy: (String) -> Unit, onNewChat: () -> Unit, modifier: Modifier) {
    val list = rememberLazyListState(Int.MAX_VALUE / 2)
    val dragged by list.interactionSource.collectIsDraggedAsState()
    val scope = rememberCoroutineScope()
    var follow by remember { mutableStateOf(true) }      // stick to the end of the reply until the reader scrolls up
    LaunchedEffect(list) {
        snapshotFlow { dragged to list.canScrollForward }.collect { (drag, more) -> if (!more) follow = true else if (drag) follow = false }
    }
    LaunchedEffect(messages.size) { follow = true }
    val last = messages.last()
    val height by remember { derivedStateOf { list.layoutInfo.viewportSize.height } }      // the keyboard opening counts as growth too
    LaunchedEffect(messages.size, last.text.length, last.isStreaming, follow, height) { if (follow) list.scrollToItem(messages.lastIndex, 1_000_000) }

    Box(modifier.fillMaxWidth()) {
        LazyColumn(Modifier.fillMaxSize(), list, PaddingValues(start = 14.dp, end = 14.dp, top = 16.dp, bottom = 8.dp), verticalArrangement = Arrangement.spacedBy(18.dp)) {
            items(messages, key = { it.id }, contentType = { it.isUser }) { m -> if (m.isUser) UserMessage(m.text) else Reply(m, copy, onNewChat) }
        }
        if (!follow) Box(
            Modifier.align(Alignment.BottomCenter).padding(bottom = 10.dp).size(40.dp).clip(CircleShape).background(Ui.c.panel2).border(1.dp, Ui.c.line, CircleShape)
                .clickable(role = Role.Button) { follow = true; scope.launch { list.scrollToItem(messages.lastIndex, 1_000_000) } },
            Alignment.Center
        ) { Glyph(Icons.Down, Ui.c.text, 18.dp, "Go to the end") }
    }
}

@Composable
private fun UserMessage(text: String) {
    val c = Ui.c
    Box(Modifier.fillMaxWidth().padding(start = 44.dp), Alignment.CenterEnd) {
        SelectionContainer {
            Text(text, Modifier.clip(R14).background(c.panel2).border(1.dp, c.line, R14).padding(horizontal = 14.dp, vertical = 10.dp), color = c.text, style = Ui.body)
        }
    }
}

@Composable
private fun Reply(m: ChatMessage, copy: (String) -> Unit, onNewChat: () -> Unit) {
    val c = Ui.c
    var details by rememberSaveable(m.id) { mutableStateOf(false) }
    Column(Modifier.fillMaxWidth()) {
        when {
            m.error != null -> {
                Text(m.error, color = c.bad, style = Ui.body)
                if (m.chatFull) { Spacer(Modifier.height(10.dp)); Btn("New chat", onNewChat, icon = Icons.Plus) }
                return@Column
            }
            m.text.isEmpty() && m.isStreaming -> { Muted("Reading your message…"); return@Column }
            m.text.isEmpty() -> { Muted("Stopped before the first word."); return@Column }
        }
        SelectionContainer { Markdown(m.text, copy) }
        if (m.note != null) Muted(m.note, Modifier.padding(top = 8.dp), if (m.note == "Stopped.") c.muted else c.warn)
        Row(Modifier.fillMaxWidth().heightIn(min = 44.dp), verticalAlignment = Alignment.CenterVertically) {
            if (!m.isStreaming) CopyButton { copy(m.text) }
            if (m.genTokens > 1) Text(
                "${num(m.tokPerSec, 1)} tok/s · ${m.genTokens} tokens",
                Modifier.clip(R8).clickable(onClickLabel = "Show speed details") { details = !details }.padding(vertical = 8.dp, horizontal = if (m.isStreaming) 0.dp else 2.dp),
                color = c.muted, style = Ui.tiny.copy(fontFeatureSettings = "tnum")
            )
        }
        if (details) Column(Modifier.padding(bottom = 6.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Detail("First token after", "${num(m.ttftMs / 1000, 2)} s")
            Detail("Equivalent memory speed", "${num(m.effGbs)} GB/s")
            if (m.tokPerCycle > 1.05) {
                Detail("Tokens per pass", num(m.tokPerCycle, 2))
                Detail("Drafted tokens kept", "${num(m.accPct)}%")
            }
        }
    }
}

@Composable
private fun Detail(name: String, value: String) = Row(Modifier.widthIn(max = 290.dp).fillMaxWidth()) {
    Muted(name, Modifier.weight(1f)); Text(value, color = Ui.c.text, style = Ui.small.copy(fontFeatureSettings = "tnum"))
}

@Composable
private fun CopyButton(onClick: () -> Unit) {
    var done by remember { mutableStateOf(false) }
    LaunchedEffect(done) { if (done) { delay(1500); done = false } }
    IconBtn(if (done) Icons.Check else Icons.Copy, if (done) "Copied" else "Copy reply", { onClick(); done = true }, Modifier.offset(x = (-6).dp).width(30.dp), tint = if (done) Ui.c.accent else Ui.c.muted, glyph = 18)
}

@Composable
private fun Composer(vm: InferenceViewModel, hasChat: Boolean, onEngine: () -> Unit) {
    val c = Ui.c
    val status by vm.status.collectAsState()
    val gen by vm.liveGen.collectAsState()
    val loading by vm.isLoading.collectAsState()
    val bench by vm.bench.collectAsState()
    var input by rememberSaveable { mutableStateOf("") }
    val source = remember { MutableInteractionSource() }
    val focused by source.collectIsFocusedAsState()
    val ready = status.loaded && !loading && !bench.isRunning

    Column(Modifier.padding(start = 10.dp, end = 10.dp, top = 4.dp, bottom = 10.dp).fillMaxWidth().clip(R14).background(c.panel).border(1.dp, if (focused) c.accent else c.line, R14)) {
        BasicTextField(
            input, { input = it },
            Modifier.fillMaxWidth().heightIn(max = 168.dp).padding(start = 14.dp, end = 14.dp, top = 13.dp, bottom = 4.dp),
            textStyle = Ui.body.copy(color = c.text), cursorBrush = SolidColor(c.accent), interactionSource = source,
            keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Sentences),
            decorationBox = { field -> Box { if (input.isEmpty()) Text(if (bench.isRunning) "A benchmark is running…" else "Message…", color = c.muted, style = Ui.body); field() } }
        )
        Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = 6.dp, bottom = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            ModePicker(vm, hasChat, enabled = !gen.isGenerating && !loading && !bench.isRunning, loading, onEngine)
            Spacer(Modifier.weight(1f))
            if (hasChat && status.maxCtx > 0) {
                val used = status.ctxUsed.toFloat() / status.maxCtx
                Text("${num(used * 100)}% full", Modifier.padding(end = 10.dp), color = if (used > 0.85f) c.warn else c.muted, style = Ui.tiny.copy(fontFeatureSettings = "tnum"))
            }
            val canSend = ready && input.isNotBlank()
            Box(
                Modifier.size(40.dp).alpha(if (gen.isGenerating || canSend) 1f else 0.4f).clip(CircleShape).background(c.accent)
                    .clickable(enabled = gen.isGenerating || canSend, role = Role.Button) {
                        if (gen.isGenerating) vm.stopGeneration() else { vm.sendMessage(input); input = "" }
                    },
                Alignment.Center
            ) { Glyph(if (gen.isGenerating) Icons.Stop else Icons.Up, c.onAccent, 20.dp, if (gen.isGenerating) "Stop" else "Send") }
        }
    }
}

@Composable
private fun ModePicker(vm: InferenceViewModel, hasChat: Boolean, enabled: Boolean, loading: Boolean, onEngine: () -> Unit) {
    val c = Ui.c
    val config by vm.config.collectAsState()
    var open by remember { mutableStateOf(false) }
    val current = EngineMode.of(config)
    Box {
        Row(
            Modifier.heightIn(min = 40.dp).clip(R10).clickable(enabled = enabled, role = Role.DropdownList) { open = true }.padding(horizontal = 10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(if (loading) "Loading…" else current?.title ?: "Custom", color = if (loading) c.muted else c.text, style = Ui.small.copy(fontWeight = FontWeight.Medium))
            Spacer(Modifier.width(4.dp))
            Glyph(Icons.Chevron, c.muted, 16.dp)
        }
        if (open) Popup(Alignment.BottomStart, onDismissRequest = { open = false }, properties = PopupProperties(focusable = true)) {
            Column(Modifier.padding(bottom = 46.dp).width(320.dp).clip(R14).background(c.panel2).border(1.dp, c.line, R14).padding(vertical = 5.dp)) {
                EngineMode.entries.forEach { mode ->
                    ChoiceRow(mode.title, mode.sub, mode == current, { open = false; if (mode != current) vm.applyMode(mode) })
                }
                Box(Modifier.padding(vertical = 5.dp)) { Divider() }
                Text("Engine settings", Modifier.fillMaxWidth().clickable(role = Role.Button) { open = false; onEngine() }.padding(horizontal = 14.dp, vertical = 12.dp), color = c.text, style = Ui.item)
                if (hasChat) Muted("Changing the mode starts a new chat.", Modifier.padding(start = 14.dp, end = 14.dp, bottom = 9.dp))
            }
        }
    }
}
