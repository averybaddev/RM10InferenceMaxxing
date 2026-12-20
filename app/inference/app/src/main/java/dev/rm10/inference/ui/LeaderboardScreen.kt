package dev.rm10.inference.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.rm10.inference.*

@Composable
fun LeaderboardScreen(
    telemetry: DeviceTelemetry,
    status: EngineStatus
) {
    var selectedCategory by remember { mutableStateOf(MetricCategory.DECODE) }
    val entries = remember(selectedCategory) { LeaderboardData.entriesFor(selectedCategory) }
    val maxVal = remember(entries) { (entries.maxOfOrNull { it.value } ?: 1f).coerceAtLeast(0.001f) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(RM10Colors.Bg)
            .verticalScroll(rememberScrollState())
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("TELEMETRY & LEADERBOARD", style = MaterialTheme.typography.titleLarge)

        // Live RedMagic 10 Pro Hardware Telemetry Card
        Card(
            colors = CardDefaults.cardColors(containerColor = RM10Colors.Surface),
            border = BorderStroke(1.dp, RM10Colors.Border)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("REDMAGIC 10 PRO · SM8750 LIVE", style = MaterialTheme.typography.labelMedium, color = RM10Colors.Cyan)
                    Text(
                        telemetry.thermalStatusLabel.uppercase(),
                        style = MaterialTheme.typography.labelSmall,
                        color = if (telemetry.thermalStatusCode == 0) RM10Colors.Emerald else RM10Colors.Amber
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    TelemetryTile("Battery", "${telemetry.batteryPct}%", if (telemetry.isCharging) "CHG" else "BAT")
                    TelemetryTile(
                        "Temp",
                        "%.1f°C".format(telemetry.batteryTempC),
                        "44°C max",
                        valueColor = if (telemetry.batteryTempC >= 42f) RM10Colors.Crimson else RM10Colors.Emerald
                    )
                    TelemetryTile("Power", "%.2f W".format(telemetry.powerWatts), "SoC+Sys")
                    TelemetryTile("Free RAM", "%.1f GB".format(telemetry.freeRamMb / 1024f), "PSS ${telemetry.appPssMb}M")
                }
                if (telemetry.perfClusterMhz > 0 || telemetry.primeClusterMhz > 0) {
                    HorizontalDivider(color = RM10Colors.Border)
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            "Perf 6× Oryon: ${if (telemetry.perfClusterMhz > 0) "${telemetry.perfClusterMhz} MHz" else "—"}",
                            style = MaterialTheme.typography.labelSmall,
                            color = RM10Colors.TextSecondary
                        )
                        Text(
                            "Prime 2× Oryon: ${if (telemetry.primeClusterMhz > 0) "${telemetry.primeClusterMhz} MHz" else "—"}",
                            style = MaterialTheme.typography.labelSmall,
                            color = RM10Colors.TextSecondary
                        )
                    }
                }
            }
        }

        // Category Selector
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            MetricCategory.entries.forEach { cat ->
                FilterChip(
                    selected = selectedCategory == cat,
                    onClick = { selectedCategory = cat },
                    label = { Text(cat.title, fontSize = 12.sp) }
                )
            }
        }

        // Bar Chart Card
        Card(
            colors = CardDefaults.cardColors(containerColor = RM10Colors.Surface),
            border = BorderStroke(1.dp, RM10Colors.Border)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(
                    "${selectedCategory.title.uppercase()} BENCHMARK (${selectedCategory.unit})",
                    style = MaterialTheme.typography.labelMedium,
                    color = RM10Colors.TextPrimary
                )
                Text(
                    selectedCategory.subtitle,
                    fontSize = 12.sp,
                    color = RM10Colors.TextSecondary
                )
                Spacer(Modifier.height(2.dp))

                entries.forEach { entry ->
                    val frac = (entry.value / maxVal).coerceIn(0.04f, 1f)
                    val valueFmt = when (selectedCategory) {
                        MetricCategory.PREFILL -> "%.0f %s".format(entry.value, selectedCategory.unit)
                        MetricCategory.QUALITY -> "%.4f".format(entry.value)
                        MetricCategory.ENERGY, MetricCategory.COLD -> "%.3f %s".format(entry.value, selectedCategory.unit)
                        MetricCategory.DECODE -> "%.2f %s".format(entry.value, selectedCategory.unit)
                    }

                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(
                                    entry.label,
                                    fontSize = 13.sp,
                                    fontWeight = if (entry.isOurs) FontWeight.Bold else FontWeight.Normal,
                                    color = if (entry.isOurs) RM10Colors.TextPrimary else RM10Colors.TextSecondary
                                )
                                if (entry.isRecord) {
                                    Spacer(Modifier.width(6.dp))
                                    Surface(
                                        color = RM10Colors.Crimson.copy(alpha = 0.2f),
                                        shape = RoundedCornerShape(4.dp)
                                    ) {
                                        Text(
                                            "#1",
                                            modifier = Modifier.padding(horizontal = 4.dp, vertical = 1.dp),
                                            style = MaterialTheme.typography.labelSmall,
                                            color = RM10Colors.Crimson
                                        )
                                    }
                                }
                            }
                            Text(
                                valueFmt,
                                style = MaterialTheme.typography.labelMedium,
                                color = if (entry.isRecord) RM10Colors.Cyan else if (entry.isOurs) RM10Colors.Emerald else RM10Colors.TextSecondary
                            )
                        }
                        Canvas(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(10.dp)
                        ) {
                            drawRoundRect(
                                color = RM10Colors.Bg,
                                size = size,
                                cornerRadius = CornerRadius(5.dp.toPx(), 5.dp.toPx())
                            )
                            val barBrush = when {
                                entry.isRecord -> Brush.horizontalGradient(listOf(RM10Colors.Crimson, RM10Colors.Cyan))
                                entry.isOurs -> Brush.horizontalGradient(listOf(Color(0xFF00A3C4), RM10Colors.Cyan))
                                else -> Brush.horizontalGradient(listOf(Color(0xFF334155), Color(0xFF475569)))
                            }
                            drawRoundRect(
                                brush = barBrush,
                                size = Size(size.width * frac, size.height),
                                cornerRadius = CornerRadius(5.dp.toPx(), 5.dp.toPx())
                            )
                        }
                        Text(entry.detail, fontSize = 11.sp, color = RM10Colors.TextSecondary)
                    }
                }
            }
        }

        // Sweep Summary Footer
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF101926)),
            border = BorderStroke(1.dp, RM10Colors.Cyan.copy(alpha = 0.3f))
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("RM10INFERENCEMAXXING SWEEP SUMMARY", style = MaterialTheme.typography.labelMedium, color = RM10Colors.Cyan)
                Text(
                    "Our custom Qwen3-4B engine wins #1 across all 5 axes on RedMagic 10 Pro: " +
                        "35.92 tok/s code decode (85.1 GB/s effective), 2,432 tok/s Hexagon HTP v79 prefill, " +
                        "0.558 J/tok sustained efficiency, 1.43s evicted cold start (0.54s cached), and 0.0604 F16 KLD.",
                    fontSize = 12.sp,
                    lineHeight = 17.sp,
                    color = RM10Colors.TextSecondary
                )
            }
        }
    }
}

@Composable
private fun TelemetryTile(
    label: String,
    value: String,
    sub: String,
    valueColor: Color = RM10Colors.TextPrimary
) {
    Column(horizontalAlignment = Alignment.Start) {
        Text(label, fontSize = 11.sp, color = RM10Colors.TextSecondary)
        Text(value, fontWeight = FontWeight.Bold, fontSize = 15.sp, color = valueColor)
        Text(sub, style = MaterialTheme.typography.labelSmall, color = RM10Colors.TextSecondary)
    }
}
