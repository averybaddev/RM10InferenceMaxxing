package dev.rm10.inference.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import dev.rm10.inference.BenchItem
import dev.rm10.inference.BenchReport
import dev.rm10.inference.InferenceViewModel

private class Suite(val id: String, val title: String, val sub: String)

private val Suites = listOf(
    Suite("quick", "Quick check", "Reads 512 tokens, writes 128, with and without drafting. About 12 s"),
    Suite("spec", "Drafting", "Code, math and prose, with and without drafting. About 45 s"),
    Suite("multiturn", "Long chat", "Five turns in one growing chat. About 35 s")
)

private fun suiteTitle(id: String) = Suites.firstOrNull { it.id == id }?.title ?: id

private val turnRe = Regex("Turn (\\d+) \\(ctx (\\d+)\\)")
private fun itemTitle(name: String): String = when (name) {
    "pp512 + tg128 (Base)" -> "Without drafting"
    "Code tg128 (EAGLE-3)" -> "With drafting, code"
    "Python Code" -> "Code"
    "Math Reasoning" -> "Math"
    "Tech Prose" -> "Prose"
    else -> turnRe.find(name)?.let { "Turn ${it.groupValues[1]}, ${num(it.groupValues[2].toInt())} tokens in" } ?: name
}

@Composable
fun BenchmarkScreen(vm: InferenceViewModel, onShare: (BenchReport) -> Unit, onMenu: () -> Unit) = Page("Benchmarks", onMenu) {
    val c = Ui.c
    val status by vm.status.collectAsState()
    val bench by vm.bench.collectAsState()
    val gen by vm.liveGen.collectAsState()
    val loading by vm.isLoading.collectAsState()

    Muted(if (status.loaded) "Running a benchmark clears the current chat." else "Load the model in Engine first.", Modifier.padding(bottom = 12.dp))
    if (bench.isRunning) Panel {
        Column(Modifier.padding(14.dp)) {
            Row {
                Text(bench.stage, Modifier.weight(1f), color = c.text, style = Ui.item)
                Text("${bench.progressPct}%", color = c.muted, style = Ui.figures)
            }
            Muted(bench.detail, Modifier.padding(top = 2.dp, bottom = 12.dp))
            Meter(bench.progressPct / 100f)
            Spacer(Modifier.height(14.dp))
            Btn("Stop", vm::stopBenchmark, icon = Icons.Stop)
        }
    } else Panel {
        Suites.forEachIndexed { i, s ->
            if (i > 0) Divider()
            Row(Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 11.dp), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(s.title, color = c.text, style = Ui.item)
                    Muted(s.sub)
                }
                Spacer(Modifier.width(12.dp))
                Btn("Run", { vm.runBenchmark(s.id) }, enabled = status.loaded && !gen.isGenerating && !loading)
            }
        }
    }
    if (!bench.isRunning && bench.stage == "Error") Text("The benchmark failed: ${bench.detail}", Modifier.padding(top = 10.dp), color = c.bad, style = Ui.small)

    val latest = bench.latestReport
    if (latest != null) {
        SectionLabel("Latest result")
        ReportPanel(latest, startOpen = true, onShare)
    }
    val older = bench.history.filter { it !== latest }
    if (older.isNotEmpty()) {
        SectionLabel("Earlier")
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) { older.forEach { key(it.timestamp, it.suite) { ReportPanel(it, startOpen = false, onShare) } } }
    }
}

@Composable
private fun ReportPanel(r: BenchReport, startOpen: Boolean, onShare: (BenchReport) -> Unit) {
    val c = Ui.c
    var open by rememberSaveable { mutableStateOf(startOpen) }
    Panel {
        Row(Modifier.fillMaxWidth().clickable(role = Role.Button) { open = !open }.padding(start = 14.dp, end = 4.dp, top = 5.dp, bottom = 5.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(suiteTitle(r.suite) + if (r.stopped) ", stopped early" else "", color = c.text, style = Ui.item)
                Muted(r.timestamp.take(16))
            }
            IconBtn(Icons.Share, "Share the raw result", { onShare(r) }, glyph = 19)
        }
        if (open) {
            if (!r.ok) { Divider(); Text(r.error.ifEmpty { "This run failed." }, Modifier.padding(14.dp), color = c.bad, style = Ui.small) }
            r.items.forEach { Divider(); ItemRow(it) }
        }
    }
}

@Composable
private fun ItemRow(b: BenchItem) {
    val c = Ui.c
    Column(Modifier.padding(horizontal = 14.dp, vertical = 11.dp)) {
        Row(Modifier.fillMaxWidth()) {
            Text(itemTitle(b.name), Modifier.weight(1f).alignByBaseline(), color = c.text, style = Ui.item)
            Text(num(b.tgTps, 1), Modifier.alignByBaseline(), color = c.text, style = Ui.figures)
            Text(" tok/s", Modifier.alignByBaseline(), color = c.muted, style = Ui.tiny)
        }
        Muted(buildList {
            if (b.baseTps > 0) add("${num(b.speedup, 2)}× the ${num(b.baseTps, 1)} without drafting")
            if (b.ppTps > 0 && b.ttftMs > 0) add("read the prompt at ${num(b.ppTps)} tok/s")
            if (b.ttftMs > 0) add("first token after ${num(b.ttftMs / 1000, 2)} s")
        }.joinToString(", ").replaceFirstChar { it.uppercase() })
    }
}
