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
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.rm10.inference.*
import java.io.File

@Composable
fun EngineScreen(
    status: EngineStatus,
    config: EngineConfigUi,
    files: ModelFilesState,
    isLoading: Boolean,
    loadBanner: String?,
    onApplyPreset: (Boolean, Boolean, Boolean) -> Unit,
    onUpdateConfig: ((EngineConfigUi) -> EngineConfigUi) -> Unit,
    onReload: () -> Unit,
    onUnload: () -> Unit,
    onRescan: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(RM10Colors.Bg)
            .verticalScroll(rememberScrollState())
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("ENGINE CONTROL", style = MaterialTheme.typography.titleLarge, color = RM10Colors.TextPrimary)

        // Status Summary Card
        Card(
            colors = CardDefaults.cardColors(containerColor = RM10Colors.Surface),
            border = BorderStroke(1.dp, if (status.loaded) RM10Colors.Cyan.copy(alpha = 0.5f) else RM10Colors.Border)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        if (status.loaded) "ACTIVE · ${status.backend}" else "ENGINE UNLOADED",
                        style = MaterialTheme.typography.labelMedium,
                        color = if (status.loaded) RM10Colors.Emerald else RM10Colors.Crimson
                    )
                    if (isLoading) {
                        CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                    }
                }
                if (loadBanner != null) {
                    Text(loadBanner, fontSize = 12.sp, color = RM10Colors.TextSecondary)
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    StatChip("HTP v79", if (status.htpActive) "ON" else "OFF", if (status.htpActive) RM10Colors.Cyan else RM10Colors.TextSecondary)
                    StatChip("EAGLE-3", if (status.eagle3Enabled) "ON" else "OFF", if (status.eagle3Enabled) RM10Colors.Emerald else RM10Colors.TextSecondary)
                    StatChip("PSS", "${status.pssMb} MB", RM10Colors.TextPrimary)
                    StatChip("CTX", "${status.ctxUsed}/${status.maxCtx}", RM10Colors.TextPrimary)
                }
                Spacer(Modifier.height(4.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = onReload,
                        enabled = !isLoading && files.modelFile != null && files.tokenizerFile != null,
                        colors = ButtonDefaults.buttonColors(containerColor = RM10Colors.Cyan, contentColor = Color(0xFF002026)),
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.PlayArrow, null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text(if (status.loaded) "Reload" else "Load Model", fontWeight = FontWeight.Bold)
                    }
                    OutlinedButton(
                        onClick = onUnload,
                        enabled = status.loaded && !isLoading,
                        border = BorderStroke(1.dp, RM10Colors.Crimson.copy(alpha = 0.6f))
                    ) {
                        Text("Unload", color = RM10Colors.Crimson)
                    }
                }
            }
        }

        // One-Tap Engine Presets
        SectionLabel("PERFORMANCE PRESETS")
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            PresetCard(
                title = "Max Speed",
                sub = "HTP + EAGLE-3\n~36 tok/s",
                selected = config.useHtp && config.useEagle3 && !config.useNgram,
                onClick = { onApplyPreset(true, true, false) },
                modifier = Modifier.weight(1f)
            )
            PresetCard(
                title = "Hybrid Base",
                sub = "HTP + 6-Core\n~25 tok/s",
                selected = config.useHtp && !config.useEagle3 && !config.useNgram,
                onClick = { onApplyPreset(true, false, false) },
                modifier = Modifier.weight(1f)
            )
            PresetCard(
                title = "Pure CPU",
                sub = "No NPU\n~24.6 tok/s",
                selected = !config.useHtp && !config.useEagle3,
                onClick = { onApplyPreset(false, false, false) },
                modifier = Modifier.weight(1f)
            )
        }

        // Acceleration Toggles
        SectionLabel("ACCELERATION & SPECULATIVE DECODING")
        Card(
            colors = CardDefaults.cardColors(containerColor = RM10Colors.Surface),
            border = BorderStroke(1.dp, RM10Colors.Border)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                ToggleRow(
                    title = "Hexagon HTP v79 Prefill",
                    subtitle = "2,432 tok/s prefill & zero-copy Q8_0 KV cache (reloads engine)",
                    checked = config.useHtp,
                    enabled = !isLoading,
                    onCheckedChange = { v -> onUpdateConfig { it.copy(useHtp = v) } }
                )
                HorizontalDivider(color = RM10Colors.Border)
                ToggleRow(
                    title = "EAGLE-3 Neural Drafter",
                    subtitle = "Lossless 1.22x–1.47x decode speedup (+122 MB RAM, 0 KLD)",
                    checked = config.useEagle3,
                    enabled = !isLoading && files.eagle3File != null,
                    onCheckedChange = { v -> onUpdateConfig { it.copy(useEagle3 = v) } }
                )
                HorizontalDivider(color = RM10Colors.Border)
                ToggleRow(
                    title = "Prompt-Lookup N-gram",
                    subtitle = "Zero-RAM copy drafter (best for RAG / editing / multi-turn)",
                    checked = config.useNgram,
                    enabled = !isLoading,
                    onCheckedChange = { v -> onUpdateConfig { it.copy(useNgram = v) } }
                )

                if (config.useEagle3) {
                    HorizontalDivider(color = RM10Colors.Border)
                    Text("Draft Strategy", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = RM10Colors.TextPrimary)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(1 to "Adaptive (Best)", 0 to "Fixed Chain", 2 to "Tree").forEach { (mode, label) ->
                            FilterChip(
                                selected = config.specMode == mode,
                                onClick = { onUpdateConfig { it.copy(specMode = mode) } },
                                label = { Text(label, fontSize = 12.sp) }
                            )
                        }
                    }
                }
            }
        }

        // Context & Generation Params
        SectionLabel("CONTEXT & GENERATION")
        Card(
            colors = CardDefaults.cardColors(containerColor = RM10Colors.Surface),
            border = BorderStroke(1.dp, RM10Colors.Border)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Max Context Window (KV Cache)", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(2048, 4096, 8192).forEach { ctx ->
                        FilterChip(
                            selected = config.maxCtx == ctx,
                            onClick = { onUpdateConfig { it.copy(maxCtx = ctx) } },
                            label = { Text("${ctx / 1024}K") }
                        )
                    }
                }
                Text("Max Tokens / Turn: ${config.maxNewTokens}", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                Slider(
                    value = config.maxNewTokens.toFloat(),
                    onValueChange = { v -> onUpdateConfig { it.copy(maxNewTokens = (v.toInt() / 64) * 64) } },
                    valueRange = 128f..2048f,
                    steps = 29,
                    colors = SliderDefaults.colors(thumbColor = RM10Colors.Cyan, activeTrackColor = RM10Colors.Cyan)
                )
                OutlinedTextField(
                    value = config.systemPrompt,
                    onValueChange = { s -> onUpdateConfig { it.copy(systemPrompt = s) } },
                    label = { Text("System Prompt") },
                    modifier = Modifier.fillMaxWidth(),
                    maxLines = 3
                )
            }
        }

        // Model Files Card
        SectionLabel("ON-DEVICE MODEL STORAGE")
        Card(
            colors = CardDefaults.cardColors(containerColor = RM10Colors.Surface),
            border = BorderStroke(1.dp, RM10Colors.Border)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                FileStatusRow("Base Model (.rm10)", files.modelFile)
                FileStatusRow("EAGLE-3 Drafter (.rm10e3)", files.eagle3File)
                FileStatusRow("Qwen3 Tokenizer (.rm10tok)", files.tokenizerFile)
                HorizontalDivider(color = RM10Colors.Border)
                Text(
                    "Path: ${files.modelsDirPath}",
                    style = MaterialTheme.typography.labelSmall,
                    color = RM10Colors.TextSecondary
                )
                OutlinedButton(onClick = onRescan, modifier = Modifier.fillMaxWidth()) {
                    Icon(Icons.Default.FolderOpen, null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Rescan Model Directory")
                }
            }
        }
    }
}

@Composable
private fun SectionLabel(text: String) {
    Text(
        text,
        style = MaterialTheme.typography.labelMedium,
        color = RM10Colors.TextSecondary,
        modifier = Modifier.padding(top = 4.dp)
    )
}

@Composable
private fun StatChip(label: String, value: String, color: Color) {
    Column {
        Text(label, fontSize = 10.sp, color = RM10Colors.TextSecondary)
        Text(value, style = MaterialTheme.typography.labelMedium, color = color)
    }
}

@Composable
private fun PresetCard(
    title: String,
    sub: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        modifier = modifier,
        color = if (selected) Color(0xFF142634) else RM10Colors.Surface,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.5.dp, if (selected) RM10Colors.Cyan else RM10Colors.Border)
    ) {
        Column(modifier = Modifier.padding(10.dp)) {
            Text(
                title,
                fontWeight = FontWeight.Bold,
                fontSize = 13.sp,
                color = if (selected) RM10Colors.Cyan else RM10Colors.TextPrimary
            )
            Spacer(Modifier.height(2.dp))
            Text(sub, fontSize = 11.sp, lineHeight = 14.sp, color = RM10Colors.TextSecondary)
        }
    }
}

@Composable
private fun ToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    enabled: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(title, fontWeight = FontWeight.SemiBold, fontSize = 14.sp, color = RM10Colors.TextPrimary)
            Text(subtitle, fontSize = 12.sp, color = RM10Colors.TextSecondary)
        }
        Spacer(Modifier.width(8.dp))
        Switch(
            checked = checked,
            enabled = enabled,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = Color(0xFF002026),
                checkedTrackColor = RM10Colors.Cyan
            )
        )
    }
}

@Composable
private fun FileStatusRow(label: String, file: File?) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(label, fontSize = 13.sp, fontWeight = FontWeight.Medium, color = RM10Colors.TextPrimary)
            Text(
                file?.name ?: "Not found",
                style = MaterialTheme.typography.labelSmall,
                color = if (file != null) RM10Colors.Emerald else RM10Colors.Crimson
            )
        }
        if (file != null) {
            val mb = file.length() / (1024.0 * 1024.0)
            val txt = if (mb >= 1024.0) "%.2f GB".format(mb / 1024.0) else "%.1f MB".format(mb)
            Text(txt, style = MaterialTheme.typography.labelMedium, color = RM10Colors.TextSecondary)
        }
    }
}
