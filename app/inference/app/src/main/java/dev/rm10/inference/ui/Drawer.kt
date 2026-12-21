package dev.rm10.inference.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.rm10.inference.InferenceViewModel

enum class Screen(val label: String, val icon: ImageVector) { CHAT("Chat", Icons.Plus), ENGINE("Engine", Icons.Engine), BENCH("Benchmarks", Icons.Gauge), BOARD("Leaderboard", Icons.Podium) }

@Composable
fun DrawerContent(vm: InferenceViewModel, visible: Boolean, current: Screen, onGo: (Screen) -> Unit, onNewChat: () -> Unit) {
    val c = Ui.c
    val messages by vm.messages.collectAsState()
    Column(Modifier.fillMaxHeight().width(304.dp).background(c.panel).windowInsetsPadding(WindowInsets.systemBars).padding(horizontal = 12.dp)) {
        Wordmark(19.dp, Modifier.padding(start = 4.dp, top = 17.dp, bottom = 17.dp))
        Btn("New chat", onNewChat, Modifier.fillMaxWidth(), Tone.Primary, icon = Icons.Plus)
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(top = 8.dp)) {
            if (current != Screen.CHAT && messages.isNotEmpty()) NavRow("Back to the chat", null, false) { onGo(Screen.CHAT) }
            Screen.entries.drop(1).forEach { s -> NavRow(s.label, s.icon, s == current) { onGo(s) } }
            SectionLabel("This phone", Modifier.padding(start = 4.dp))
            if (visible) PhoneStats(vm)
        }
        Divider()
        ThemePicker(vm)
    }
}

@Composable
private fun NavRow(label: String, icon: ImageVector?, on: Boolean, onClick: () -> Unit) {
    val c = Ui.c
    Row(
        Modifier.fillMaxWidth().heightIn(min = 46.dp).clip(R8).selectable(on, role = Role.Tab, onClick = onClick).padding(horizontal = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (icon != null) { Glyph(icon, if (on) c.accent else c.muted); Spacer(Modifier.width(11.dp)) }
        Text(label, color = if (on) c.accent else c.text, style = Ui.item)
    }
}

/** Read once a second; composed only while the drawer shows, so it costs nothing during a chat. */
@Composable
private fun PhoneStats(vm: InferenceViewModel) {
    val c = Ui.c
    val t by vm.telemetry.collectAsState()
    Column(Modifier.padding(horizontal = 4.dp), verticalArrangement = Arrangement.spacedBy(13.dp)) {
        val hot = when { t.batteryTempC >= 42f -> c.bad; t.batteryTempC >= 38f -> c.warn; else -> c.accent }
        Stat("Battery temperature", "${num(t.batteryTempC, 1)} °C", (t.batteryTempC - 20f) / 24f, hot)
        val used = if (t.totalRamMb > 0) 1f - t.freeRamMb.toFloat() / t.totalRamMb else 0f
        Stat("Memory in use", "${num((t.totalRamMb - t.freeRamMb) / 1024f, 1)} of ${num(t.totalRamMb / 1024f, 1)} GB", used, if (used > 0.92f) c.warn else c.accent)
        Stat(if (t.isCharging) "Battery, plugged in" else "Battery", "${t.batteryPct}%", t.batteryPct / 100f, if (t.batteryPct < 15) c.warn else c.accent)
        Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
            Line(if (t.isCharging) "Power at the battery" else "Power use", "${num(t.powerWatts, 1)} W")
            if (t.perfClusterMhz > 0) Line("Six main cores", "${num(t.perfClusterMhz)} MHz")
            if (t.primeClusterMhz > 0) Line("Two fast cores", "${num(t.primeClusterMhz)} MHz")
            Line("Slowed by heat", if (t.thermalStatusCode == 0) "No" else t.thermalStatusLabel, if (t.thermalStatusCode == 0) c.text else c.warn)
        }
    }
}

@Composable
private fun Stat(name: String, value: String, fraction: Float, color: Color) = Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
    Line(name, value)
    Meter(fraction, color, height = 6)
}

@Composable
private fun Line(name: String, value: String, color: Color = Ui.c.text) = Row(Modifier.fillMaxWidth()) {
    Muted(name, Modifier.weight(1f)); Text(value, color = color, style = Ui.small.copy(fontFeatureSettings = "tnum"))
}

@Composable
private fun ThemePicker(vm: InferenceViewModel) {
    val c = Ui.c
    var open by remember { mutableStateOf(false) }
    if (open) Column(Modifier.padding(top = 8.dp).clip(R14).background(c.panel2).border(1.dp, c.line, R14).padding(5.dp)) {
        Palettes.forEach { p ->
            val on = p.id == c.id
            Row(
                Modifier.fillMaxWidth().heightIn(min = 44.dp).clip(R8).selectable(on, role = Role.RadioButton) { vm.setTheme(p.id) }.padding(horizontal = 10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Swatch(p); Spacer(Modifier.width(10.dp))
                Text(p.name, Modifier.weight(1f), color = c.text, style = Ui.item.copy(fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal))
                if (on) Glyph(Icons.Check, c.accent, 18.dp)
            }
        }
    }
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp).heightIn(min = 46.dp).clip(R8).clickable(role = Role.DropdownList) { open = !open }.padding(horizontal = 10.dp), verticalAlignment = Alignment.CenterVertically) {
        Swatch(c); Spacer(Modifier.width(10.dp))
        Text("Theme", Modifier.weight(1f), color = c.text, style = Ui.item)
        Glyph(Icons.Chevron, c.muted, 17.dp, modifier = Modifier.rotate(if (open) 0f else 180f))
    }
}

@Composable
private fun Swatch(p: Palette) = Row(Modifier.size(30.dp, 20.dp).clip(R8).border(1.dp, Ui.c.line, R8)) {
    Box(Modifier.weight(1f).fillMaxHeight().background(p.bg)); Box(Modifier.weight(0.55f).fillMaxHeight().background(p.accent))
}
