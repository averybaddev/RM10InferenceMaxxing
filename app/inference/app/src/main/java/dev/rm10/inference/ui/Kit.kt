package dev.rm10.inference.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale

/** Numbers always use a point and grouping commas, whatever the phone's language: the interface is in English. */
fun num(v: Number, digits: Int = 0): String = String.format(Locale.US, "%,.${digits}f", v.toDouble())

val R8: Shape = RoundedCornerShape(8.dp)
val R10: Shape = RoundedCornerShape(10.dp)
val R14: Shape = RoundedCornerShape(14.dp)

@Composable
fun Muted(text: String, modifier: Modifier = Modifier, color: Color = Ui.c.muted, maxLines: Int = Int.MAX_VALUE) =
    Text(text, modifier, color = color, style = Ui.small, maxLines = maxLines, overflow = TextOverflow.Ellipsis)

@Composable
fun SectionLabel(text: String, modifier: Modifier = Modifier) = Text(
    text.uppercase(), modifier.padding(top = 22.dp, bottom = 8.dp),
    color = Ui.c.muted, style = Ui.tiny.copy(letterSpacing = 0.75.sp)
)

@Composable
fun Panel(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    val c = Ui.c
    Column(modifier.fillMaxWidth().clip(R14).background(c.panel).border(1.dp, c.line, R14), content = content)
}

@Composable
fun Divider() = Box(Modifier.fillMaxWidth().height(1.dp).background(Ui.c.line))

enum class Tone { Plain, Primary, Quiet }

@Composable
fun Btn(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    tone: Tone = Tone.Plain,
    enabled: Boolean = true,
    icon: ImageVector? = null
) {
    val c = Ui.c
    val fg = if (tone == Tone.Primary) c.onAccent else c.text
    Row(
        modifier
            .alpha(if (enabled) 1f else 0.45f)
            .heightIn(min = 44.dp)
            .clip(R10)
            .background(when (tone) { Tone.Primary -> c.accent; Tone.Plain -> c.panel2; Tone.Quiet -> Color.Transparent })
            .then(if (tone == Tone.Plain) Modifier.border(1.dp, c.line, R10) else Modifier)
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .padding(horizontal = 16.dp),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (icon != null) { Glyph(icon, fg, 18.dp); Spacer(Modifier.width(7.dp)) }
        Text(text, color = fg, style = Ui.item.copy(fontWeight = if (tone == Tone.Primary) FontWeight.SemiBold else FontWeight.Medium))
    }
}

/** 44 dp touch target; `boxed` draws a bordered button inside it. */
@Composable
fun IconBtn(icon: ImageVector, label: String, onClick: () -> Unit, modifier: Modifier = Modifier, boxed: Boolean = false, tint: Color = Ui.c.muted, glyph: Int = 20) {
    val c = Ui.c
    Box(modifier.size(44.dp).clip(R10).clickable(role = Role.Button, onClick = onClick), Alignment.Center) {
        val box = if (boxed) Modifier.size(38.dp).clip(R8).background(c.panel2).border(1.dp, c.line, R8) else Modifier
        Box(box, Alignment.Center) { Glyph(icon, if (boxed) c.text else tint, glyph.dp, label) }
    }
}

@Composable
fun Meter(fraction: Float, color: Color = Ui.c.accent, modifier: Modifier = Modifier, height: Int = 7) {
    val f by animateFloatAsState(fraction.coerceIn(0f, 1f), label = "meter")
    Box(modifier.fillMaxWidth().height(height.dp).clip(CircleShape).background(Ui.c.line)) {
        Box(Modifier.fillMaxHeight().fillMaxWidth(f).clip(CircleShape).background(color))
    }
}

/** Pill switcher */
@Composable
fun <T> Seg(options: List<Pair<T, String>>, selected: T, onSelect: (T) -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) {
    val c = Ui.c
    Row(
        modifier.alpha(if (enabled) 1f else 0.45f).clip(CircleShape).background(c.panel2).border(1.dp, c.line, CircleShape)
            .horizontalScroll(rememberScrollState()).padding(3.dp)
    ) {
        options.forEach { (value, label) ->
            val on = value == selected
            Box(
                Modifier.heightIn(min = 36.dp).clip(CircleShape).background(if (on) c.accent else Color.Transparent)
                    .selectable(on, enabled = enabled, role = Role.Tab) { onSelect(value) }.padding(horizontal = 14.dp),
                Alignment.Center
            ) { Text(label, color = if (on) c.onAccent else c.muted, style = Ui.small.copy(fontWeight = FontWeight.Medium), maxLines = 1) }
        }
    }
}

@Composable
fun ChoiceRow(title: String, sub: String, selected: Boolean, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) {
    val c = Ui.c
    Row(
        modifier.fillMaxWidth().alpha(if (enabled) 1f else 0.45f).selectable(selected, enabled = enabled, role = Role.RadioButton, onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 11.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(Modifier.weight(1f)) {
            Text(title, color = c.text, style = Ui.item)
            Muted(sub)
        }
        Box(Modifier.padding(start = 12.dp).size(20.dp)) { if (selected) Glyph(Icons.Check, c.accent) }
    }
}

@Composable
fun SwitchRow(title: String, sub: String, checked: Boolean, enabled: Boolean, onChange: (Boolean) -> Unit) {
    val c = Ui.c
    Row(
        Modifier.fillMaxWidth().alpha(if (enabled) 1f else 0.45f).toggleable(checked, enabled = enabled, role = Role.Switch, onValueChange = onChange)
            .padding(horizontal = 14.dp, vertical = 11.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(Modifier.weight(1f)) {
            Text(title, color = c.text, style = Ui.item)
            Muted(sub)
        }
        Spacer(Modifier.width(12.dp))
        Switch(
            checked, null,
            colors = SwitchDefaults.colors(
                checkedThumbColor = c.onAccent, checkedTrackColor = c.accent,
                uncheckedThumbColor = c.muted, uncheckedTrackColor = c.panel2, uncheckedBorderColor = c.line
            )
        )
    }
}

/** A page other than the chat: menu button, title, scrolling content. */
@Composable
fun Page(title: String, onMenu: () -> Unit, content: @Composable ColumnScope.() -> Unit) {
    val c = Ui.c
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(start = 11.dp, end = 14.dp, top = 6.dp, bottom = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            IconBtn(Icons.Menu, "Menu", onMenu, boxed = true)
            Spacer(Modifier.width(9.dp))
            Text(title, color = c.text, style = Ui.title)
        }
        Column(
            Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()).padding(start = 14.dp, end = 14.dp, top = 4.dp, bottom = 28.dp),
            content = content
        )
    }
}
