package dev.rm10.inference.ui

import androidx.compose.foundation.layout.*
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.rm10.inference.LeaderboardData
import dev.rm10.inference.MetricCategory

@Composable
fun LeaderboardScreen(onMenu: () -> Unit) = Page("Leaderboard", onMenu) {
    val c = Ui.c
    var cat by rememberSaveable { mutableStateOf(MetricCategory.DECODE) }
    val rows = LeaderboardData.entriesFor(cat)
    val max = rows.maxOf { it.value }

    Seg(MetricCategory.entries.map { it to it.title }, cat, { cat = it })
    Text(cat.summary, Modifier.padding(top = 18.dp), color = c.text, style = Ui.body)
    Muted("Qwen3 4B, 4-bit. ${cat.method}", Modifier.padding(top = 6.dp, bottom = 16.dp))
    Panel {
        rows.forEachIndexed { i, e ->
            if (i > 0) Divider()
            Column(Modifier.padding(horizontal = 14.dp, vertical = 11.dp)) {
                Row(Modifier.fillMaxWidth()) {
                    Text(e.label, Modifier.weight(1f).alignByBaseline(), color = if (e.isOurs) c.text else c.muted, style = Ui.item.copy(fontWeight = if (e.isOurs) FontWeight.SemiBold else FontWeight.Medium))
                    Text(num(e.value, cat.digits), Modifier.alignByBaseline(), color = if (e.isOurs) c.accent else c.text, style = Ui.figures)
                    Text(" " + cat.unit, Modifier.alignByBaseline(), color = c.muted, style = Ui.tiny)
                }
                Spacer(Modifier.height(7.dp))
                Meter(e.value / max, if (e.isOurs) c.accent else c.muted, height = 5)
                if (e.detail.isNotEmpty()) Muted(e.detail, Modifier.padding(top = 6.dp))
            }
        }
    }
}
