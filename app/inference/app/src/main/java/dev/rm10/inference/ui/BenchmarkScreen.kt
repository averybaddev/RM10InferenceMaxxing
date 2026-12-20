package dev.rm10.inference.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.rm10.inference.*

@Composable
fun BenchmarkScreen(
    status: EngineStatus,
    telemetry: DeviceTelemetry,
    bench: BenchUiState,
    onRunSuite: (String) -> Unit,
    onStop: () -> Unit,
    onShare: (BenchReport) -> Unit
) {
    val ctx = LocalContext.current

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(RM10Colors.Bg)
            .verticalScroll(rememberScrollState())
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("ON-DEVICE BENCHMARK", style = MaterialTheme.typography.titleLarge)
            Text(
                "%.1f°C · %.1fW".format(telemetry.batteryTempC, telemetry.powerWatts),
                style = MaterialTheme.typography.labelMedium,
                color = if (telemetry.batteryTempC >= 42f) RM10Colors.Crimson else RM10Colors.Cyan
            )
        }

        // Suite Launcher Cards
        BenchSuiteButton(
            title = "Quick Check (pp512 + tg128)",
            subtitle = "Verify Hexagon HTP prefill, 6-core CPU decode, and EAGLE-3 coding speed (~12s)",
            enabled = status.loaded && !bench.isRunning,
            accent = RM10Colors.Cyan,
            onClick = { onRunSuite("quick") }
        )
        BenchSuiteButton(
            title = "Speculative Suite (Code · Math · Prose)",
            subtitle = "Head-to-head Baseline vs EAGLE-3 Adaptive on all 3 realistic prompts (~45s)",
            enabled = status.loaded && !bench.isRunning,
            accent = RM10Colors.Crimson,
            onClick = { onRunSuite("spec") }
        )
        BenchSuiteButton(
            title = "Multi-Turn KV Growth (5 Turns)",
            subtitle = "512 + 4×256 prefill & 5×128 decode tracking TTFT + decode stability (~35s)",
            enabled = status.loaded && !bench.isRunning,
            accent = RM10Colors.Emerald,
            onClick = { onRunSuite("multiturn") }
        )

        // Active Progress Card
        if (bench.isRunning) {
            Card(
                colors = CardDefaults.cardColors(containerColor = RM10Colors.SurfaceElevated),
                border = BorderStroke(1.dp, RM10Colors.Cyan)
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(bench.stage, fontWeight = FontWeight.Bold, color = RM10Colors.Cyan)
                        Text("${bench.progressPct}%", style = MaterialTheme.typography.labelMedium)
                    }
                    LinearProgressIndicator(
                        progress = { bench.progressPct / 100f },
                        modifier = Modifier.fillMaxWidth(),
                        color = RM10Colors.Cyan,
                        trackColor = RM10Colors.Bg
                    )
                    Text(bench.detail, fontSize = 12.sp, color = RM10Colors.TextSecondary)
                    OutlinedButton(
                        onClick = onStop,
                        border = BorderStroke(1.dp, RM10Colors.Crimson),
                        modifier = Modifier.align(Alignment.End)
                    ) {
                        Icon(Icons.Default.Stop, null, tint = RM10Colors.Crimson, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("Abort", color = RM10Colors.Crimson)
                    }
                }
            }
        }

        // Latest Report Card
        bench.latestReport?.let { report ->
            ReportCard(
                report = report,
                title = "LATEST RESULT · ${report.suite.uppercase()}",
                onShare = { onShare(report) }
            )
        }

        // Saved History
        if (bench.history.size > 1) {
            Text(
                "SAVED RUN HISTORY (${bench.history.size})",
                style = MaterialTheme.typography.labelMedium,
                color = RM10Colors.TextSecondary
            )
            bench.history.drop(1).forEach { rep ->
                ReportCard(
                    report = rep,
                    title = "${rep.suite.uppercase()} · ${rep.timestamp}",
                    onShare = { onShare(rep) }
                )
            }
        }
    }
}

@Composable
private fun BenchSuiteButton(
    title: String,
    subtitle: String,
    enabled: Boolean,
    accent: Color,
    onClick: () -> Unit
) {
    Surface(
        onClick = onClick,
        enabled = enabled,
        color = RM10Colors.Surface,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, if (enabled) accent.copy(alpha = 0.5f) else RM10Colors.Border),
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier.padding(14.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(Icons.Default.Speed, null, tint = if (enabled) accent else RM10Colors.TextSecondary)
            Spacer(Modifier.width(12.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(title, fontWeight = FontWeight.Bold, fontSize = 14.sp, color = RM10Colors.TextPrimary)
                Text(subtitle, fontSize = 12.sp, color = RM10Colors.TextSecondary)
            }
            Icon(Icons.Default.PlayArrow, null, tint = if (enabled) accent else RM10Colors.TextSecondary)
        }
    }
}

@Composable
private fun ReportCard(report: BenchReport, title: String, onShare: () -> Unit) {
    Card(
        colors = CardDefaults.cardColors(containerColor = RM10Colors.Surface),
        border = BorderStroke(1.dp, RM10Colors.Border)
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column {
                    Text(title, style = MaterialTheme.typography.labelMedium, color = RM10Colors.Cyan)
                    Text(
                        "${report.backend} · PSS ${report.pssMb} MB · Free ${report.freeRamMb} MB",
                        style = MaterialTheme.typography.labelSmall,
                        color = RM10Colors.TextSecondary
                    )
                }
                IconButton(onClick = onShare, modifier = Modifier.size(32.dp)) {
                    Icon(Icons.Default.Share, contentDescription = "Share JSON", tint = RM10Colors.TextSecondary, modifier = Modifier.size(18.dp))
                }
            }
            HorizontalDivider(color = RM10Colors.Border)
            report.items.forEach { item ->
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(item.name, fontWeight = FontWeight.SemiBold, fontSize = 13.sp, color = RM10Colors.TextPrimary)
                        val speedTxt = if (item.baseTps > 0 && item.speedup > 1.01) {
                            "%.2f tok/s (%.2fx)".format(item.tgTps, item.speedup)
                        } else {
                            "%.2f tok/s".format(item.tgTps)
                        }
                        Text(speedTxt, style = MaterialTheme.typography.labelMedium, color = RM10Colors.Emerald)
                    }
                    val meta = buildString {
                        if (item.baseTps > 0) append("Base %.2f · ".format(item.baseTps))
                        append("Eff %.1f GB/s".format(item.effGbs))
                        if (item.ppTps > 0) append(" · PP %.0f".format(item.ppTps))
                        append(" · TTFT %.0fms".format(item.ttftMs))
                        if (item.tokPerCycle > 1.05) {
                            append(" · %.2f tok/cyc (%.0f%%)".format(item.tokPerCycle, item.accPct))
                        }
                    }
                    Text(meta, style = MaterialTheme.typography.labelSmall, color = RM10Colors.TextSecondary)
                }
                HorizontalDivider(color = RM10Colors.Border.copy(alpha = 0.4f))
            }
        }
    }
}
