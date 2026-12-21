package dev.rm10.inference.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.unit.dp
import dev.rm10.inference.EngineMode
import dev.rm10.inference.InferenceViewModel
import java.io.File
import kotlin.math.roundToInt

@Composable
fun EngineScreen(vm: InferenceViewModel, onMenu: () -> Unit) = Page("Engine", onMenu) {
    val c = Ui.c
    val status by vm.status.collectAsState()
    val config by vm.config.collectAsState()
    val files by vm.files.collectAsState()
    val loading by vm.isLoading.collectAsState()
    val notice by vm.notice.collectAsState()
    val gen by vm.liveGen.collectAsState()
    val bench by vm.bench.collectAsState()
    val free = !loading && !gen.isGenerating && !bench.isRunning
    val mode = EngineMode.of(config)

    Panel {
        Column(Modifier.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(9.dp).clip(CircleShape).background(if (loading) c.warn else if (status.loaded) c.good else c.muted))
                Spacer(Modifier.width(9.dp))
                Text(if (loading) "Loading Qwen3 4B…" else if (status.loaded) "Qwen3 4B is ready" else "No model loaded", color = c.text, style = Ui.item)
            }
            notice?.let { Text(it.text, Modifier.padding(top = 4.dp), color = if (it.isError) c.bad else c.muted, style = Ui.small) }
            Row(Modifier.padding(top = 13.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                val canLoad = free && files.modelFile != null && files.tokenizerFile != null
                if (status.loaded) {
                    Btn("Reload", vm::loadEngine, enabled = canLoad)
                    Btn("Unload", vm::unloadEngine, enabled = free)
                } else Btn("Load the model", vm::loadEngine, tone = Tone.Primary, enabled = canLoad)
            }
        }
    }
    Muted("Changes to the mode, fine-tuning or chat length start a new chat.", Modifier.padding(top = 10.dp))

    SectionLabel("Mode")
    Panel {
        EngineMode.entries.forEachIndexed { i, m ->
            if (i > 0) Divider()
            ChoiceRow(m.title, m.sub, m == mode, { if (m != mode) vm.applyMode(m) }, enabled = free)
        }
    }

    SectionLabel("Fine-tuning")
    Panel {
        SwitchRow("Read prompts on the NPU", "Much faster on long prompts", config.useHtp, free) { v -> vm.updateConfig { it.copy(useHtp = v) } }
        Divider()
        SwitchRow("EAGLE-3 drafting", "A 123 MB model guesses the next words, the main model checks them. Same answers, 1.2 to 1.5 times faster", config.useEagle3, free && files.eagle3File != null) { v -> vm.updateConfig { it.copy(useEagle3 = v) } }
        Divider()
        SwitchRow("Prompt lookup", "Drafts by copying from the chat. Helps when the reply repeats your text, such as edits", config.useNgram, free) { v -> vm.updateConfig { it.copy(useNgram = v) } }
        if (config.useEagle3) {
            Divider()
            Column(Modifier.padding(14.dp)) {
                Text("How far to draft", color = c.text, style = Ui.item)
                Muted("Adaptive drafts more when the next words are easy to guess", Modifier.padding(bottom = 10.dp))
                Seg(listOf(1 to "Adaptive", 0 to "Fixed", 2 to "Tree"), config.specMode, { m -> vm.updateConfig { it.copy(specMode = m) } }, enabled = free)
            }
        }
    }

    SectionLabel("Chat")
    Panel {
        Column(Modifier.padding(14.dp)) {
            Text("Chat length", color = c.text, style = Ui.item)
            Muted("How many tokens one chat can hold", Modifier.padding(bottom = 10.dp))
            Seg(listOf(2048, 4096, 8192).map { it to num(it) }, config.maxCtx, { n -> vm.updateConfig { it.copy(maxCtx = n) } }, enabled = free)
        }
        Divider()
        Column(Modifier.padding(start = 14.dp, end = 14.dp, top = 14.dp, bottom = 4.dp)) {
            Row { Text("Longest reply", Modifier.weight(1f), color = c.text, style = Ui.item); Text("${num(config.maxNewTokens)} tokens", color = c.muted, style = Ui.small) }
            Slider(
                config.maxNewTokens.toFloat(), { v -> vm.updateConfig { it.copy(maxNewTokens = (v / 128).roundToInt() * 128) } }, valueRange = 128f..2048f,
                colors = SliderDefaults.colors(thumbColor = c.accent, activeTrackColor = c.accent, inactiveTrackColor = c.line)
            )
        }
        Divider()
        Column(Modifier.padding(14.dp)) {
            Text("Instructions for the model", color = c.text, style = Ui.item)
            Muted("Used from the next new chat", Modifier.padding(bottom = 10.dp))
            BasicTextField(
                config.systemPrompt, { s -> vm.updateConfig { it.copy(systemPrompt = s) } },
                Modifier.fillMaxWidth().clip(R10).background(c.bg).border(1.dp, c.line, R10).padding(12.dp),
                textStyle = Ui.small.copy(color = c.text), cursorBrush = SolidColor(c.accent)
            )
        }
    }

    SectionLabel("Files")
    Panel {
        FileRow("Model", files.modelFile); Divider()
        FileRow("Drafting model", files.eagle3File); Divider()
        FileRow("Tokenizer", files.tokenizerFile); Divider()
        Column(Modifier.padding(14.dp)) {
            Muted("Folder on this phone")
            SelectionContainer { Text(files.modelsDirPath, Modifier.padding(bottom = 12.dp), color = c.text, style = Ui.code.copy(fontSize = Ui.tiny.fontSize)) }
            Btn("Check for files again", { vm.scanModelsAndAutoLoad(autoLoad = false) }, enabled = free)
        }
    }
}

@Composable
private fun FileRow(label: String, file: File?) {
    val c = Ui.c
    Row(Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 11.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(label, color = c.text, style = Ui.item)
            Muted(file?.name ?: "Not found", color = if (file == null) c.warn else c.muted)
        }
        if (file != null) {
            val mb = file.length() / 1e6
            Text(if (mb >= 1000) "${num(mb / 1000, 2)} GB" else "${num(mb)} MB", Modifier.padding(start = 12.dp), color = c.muted, style = Ui.small)
        }
    }
}
