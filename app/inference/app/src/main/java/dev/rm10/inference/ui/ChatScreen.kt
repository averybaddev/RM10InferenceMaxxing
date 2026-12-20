package dev.rm10.inference.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.widget.Toast
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.rm10.inference.*

private val QuickPrompts = listOf(
    "Python LRU Cache" to "Write a clean Python implementation of an LRU cache using a doubly linked list and dictionary with O(1) get and put operations, including type hints.",
    "Math Train Problem" to "A train leaves Station A at 9:00 AM traveling at 80 km/h. Another train leaves Station B, 420 km away, at 9:30 AM traveling toward Station A at 100 km/h. At what exact time and how far from Station A do they meet? Show step-by-step calculations.",
    "Why Speculative Decode?" to "Explain in 4 concise bullets how memory bandwidth limits mobile LLM decode and how EAGLE-3 speculative decoding breaks past it with zero quality loss.",
    "ARMv8.6 i8mm Tip" to "Write a compact C++ ARM NEON i8mm dot-product snippet explaining vmmlaq_s32 tile layout."
)

@Composable
fun ChatScreen(
    status: EngineStatus,
    telemetry: DeviceTelemetry,
    messages: List<ChatMessage>,
    liveGen: LiveGenMetrics,
    isLoading: Boolean,
    loadBanner: String?,
    onSend: (String) -> Unit,
    onStop: () -> Unit,
    onNewChat: () -> Unit
) {
    var input by remember { mutableStateOf("") }
    val listState = rememberLazyListState()
    val ctx = LocalContext.current

    LaunchedEffect(messages.size, messages.lastOrNull()?.text?.length) {
        if (messages.isNotEmpty()) {
            listState.animateScrollToItem(messages.lastIndex)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(RM10Colors.Bg)
    ) {
        // Live Telemetry + Engine HUD Bar
        LiveHudBar(status = status, telemetry = telemetry, liveGen = liveGen, onNewChat = onNewChat)

        if (isLoading || loadBanner != null) {
            Surface(
                color = RM10Colors.SurfaceElevated,
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    if (isLoading) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(14.dp),
                            strokeWidth = 2.dp,
                            color = RM10Colors.Cyan
                        )
                        Spacer(Modifier.width(8.dp))
                    }
                    Text(
                        text = loadBanner ?: "",
                        style = MaterialTheme.typography.labelSmall,
                        color = if (isLoading) RM10Colors.Cyan else RM10Colors.TextSecondary,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }

        // Chat Feed or Empty Quick-Start State
        if (messages.isEmpty()) {
            EmptyChatState(
                status = status,
                onSelectPrompt = { onSend(it) },
                modifier = Modifier.weight(1f)
            )
        } else {
            LazyColumn(
                state = listState,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                items(messages, key = { it.id }) { msg ->
                    MessageBubble(msg = msg, onCopy = { text ->
                        val cm = ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                        cm.setPrimaryClip(ClipData.newPlainText("RM10 Output", text))
                        Toast.makeText(ctx, "Copied to clipboard", Toast.LENGTH_SHORT).show()
                    })
                }
            }
        }

        // Bottom Input Bar
        Surface(
            color = RM10Colors.Surface,
            tonalElevation = 4.dp,
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier
                    .padding(horizontal = 10.dp, vertical = 8.dp)
                    .fillMaxWidth(),
                verticalAlignment = Alignment.Bottom
            ) {
                OutlinedTextField(
                    value = input,
                    onValueChange = { input = it },
                    modifier = Modifier.weight(1f),
                    placeholder = {
                        Text(
                            if (status.loaded) "Ask Qwen3-4B on Snapdragon 8 Elite..." else "Loading engine...",
                            color = RM10Colors.TextSecondary,
                            fontSize = 14.sp
                        )
                    },
                    maxLines = 4,
                    shape = RoundedCornerShape(16.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = RM10Colors.Cyan,
                        unfocusedBorderColor = RM10Colors.Border,
                        focusedContainerColor = RM10Colors.Bg,
                        unfocusedContainerColor = RM10Colors.Bg
                    ),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                    keyboardActions = KeyboardActions(onSend = {
                        if (input.isNotBlank() && !liveGen.isGenerating) {
                            onSend(input)
                            input = ""
                        }
                    })
                )
                Spacer(Modifier.width(8.dp))
                if (liveGen.isGenerating) {
                    FilledIconButton(
                        onClick = onStop,
                        colors = IconButtonDefaults.filledIconButtonColors(
                            containerColor = RM10Colors.Crimson,
                            contentColor = Color.White
                        ),
                        modifier = Modifier.size(48.dp)
                    ) {
                        Icon(Icons.Default.Stop, contentDescription = "Stop")
                    }
                } else {
                    FilledIconButton(
                        onClick = {
                            if (input.isNotBlank()) {
                                onSend(input)
                                input = ""
                            }
                        },
                        enabled = status.loaded && input.isNotBlank(),
                        colors = IconButtonDefaults.filledIconButtonColors(
                            containerColor = RM10Colors.Cyan,
                            contentColor = Color(0xFF002026)
                        ),
                        modifier = Modifier.size(48.dp)
                    ) {
                        Icon(Icons.Default.ArrowUpward, contentDescription = "Send")
                    }
                }
            }
        }
    }
}

@Composable
private fun LiveHudBar(
    status: EngineStatus,
    telemetry: DeviceTelemetry,
    liveGen: LiveGenMetrics,
    onNewChat: () -> Unit
) {
    Surface(
        color = RM10Colors.Surface,
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        "RM10",
                        fontWeight = FontWeight.Black,
                        fontSize = 18.sp,
                        color = RM10Colors.Crimson
                    )
                    Text(
                        " INFERENCE",
                        fontWeight = FontWeight.Bold,
                        fontSize = 15.sp,
                        color = RM10Colors.TextPrimary
                    )
                    Spacer(Modifier.width(8.dp))
                    val badgeText = when {
                        !status.loaded -> "OFFLINE"
                        status.htpActive && status.eagle3Enabled -> "HTP+EAGLE3"
                        status.htpActive && status.ngramEnabled -> "HTP+NGRAM"
                        status.htpActive -> "HTP+CPU"
                        status.eagle3Enabled -> "CPU+EAGLE3"
                        else -> "PURE CPU"
                    }
                    Surface(
                        color = if (status.htpActive) Color(0xFF0D2E38) else Color(0xFF2B1C24),
                        shape = RoundedCornerShape(6.dp),
                        border = BorderStroke(1.dp, if (status.htpActive) RM10Colors.Cyan else RM10Colors.Crimson)
                    ) {
                        Text(
                            badgeText,
                            modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                            style = MaterialTheme.typography.labelSmall,
                            color = if (status.htpActive) RM10Colors.Cyan else RM10Colors.Crimson
                        )
                    }
                }
                TextButton(
                    onClick = onNewChat,
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                ) {
                    Icon(Icons.Default.Refresh, contentDescription = "New Chat", modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("New", fontSize = 12.sp)
                }
            }
            Spacer(Modifier.height(4.dp))
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                if (liveGen.isGenerating) {
                    HudPill("%.1f tok/s".format(liveGen.liveTokPerSec), RM10Colors.Emerald)
                    HudPill("%.0f GB/s".format(liveGen.liveEffGbs), RM10Colors.Cyan)
                    if (liveGen.liveTokPerCycle > 1.05) {
                        HudPill("%.2fx cyc".format(liveGen.liveTokPerCycle), RM10Colors.Amber)
                    }
                }
                val tempColor = when {
                    telemetry.batteryTempC >= 42f -> RM10Colors.Crimson
                    telemetry.batteryTempC >= 38f -> RM10Colors.Amber
                    else -> RM10Colors.Emerald
                }
                HudPill("%.1f°C".format(telemetry.batteryTempC), tempColor)
                HudPill("%.1fW".format(telemetry.powerWatts), RM10Colors.TextSecondary)
                HudPill("RAM %.1fGB".format(telemetry.freeRamMb / 1024f), RM10Colors.TextSecondary)
                HudPill("CTX ${status.ctxUsed}/${status.maxCtx}", RM10Colors.TextSecondary)
            }
        }
    }
}

@Composable
private fun HudPill(text: String, color: Color) {
    Surface(
        color = RM10Colors.Bg,
        shape = RoundedCornerShape(6.dp),
        border = BorderStroke(0.8.dp, RM10Colors.Border)
    ) {
        Text(
            text = text,
            modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
            style = MaterialTheme.typography.labelSmall,
            color = color
        )
    }
}

@Composable
private fun EmptyChatState(
    status: EngineStatus,
    onSelectPrompt: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .padding(20.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Icon(
            Icons.Default.Bolt,
            contentDescription = null,
            tint = RM10Colors.Crimson,
            modifier = Modifier.size(44.dp)
        )
        Spacer(Modifier.height(8.dp))
        Text(
            "Qwen3-4B · Snapdragon 8 Elite",
            style = MaterialTheme.typography.titleLarge,
            color = RM10Colors.TextPrimary
        )
        Spacer(Modifier.height(4.dp))
        Text(
            "Hexagon HTP v79 Prefill · 6-Core CPU + EAGLE-3 Speculative Decode",
            style = MaterialTheme.typography.bodySmall,
            color = RM10Colors.TextSecondary
        )
        Spacer(Modifier.height(20.dp))
        QuickPrompts.forEach { (title, prompt) ->
            OutlinedCard(
                onClick = { if (status.loaded) onSelectPrompt(prompt) },
                enabled = status.loaded,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 4.dp),
                colors = CardDefaults.outlinedCardColors(containerColor = RM10Colors.Surface),
                border = BorderStroke(1.dp, RM10Colors.Border)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        Icons.Default.AutoAwesome,
                        contentDescription = null,
                        tint = RM10Colors.Cyan,
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(Modifier.width(10.dp))
                    Column(modifier = Modifier.weight(1f)) {
                        Text(title, fontWeight = FontWeight.SemiBold, fontSize = 13.sp, color = RM10Colors.TextPrimary)
                        Text(
                            prompt,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            fontSize = 12.sp,
                            color = RM10Colors.TextSecondary
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun MessageBubble(msg: ChatMessage, onCopy: (String) -> Unit) {
    val align = if (msg.isUser) Alignment.End else Alignment.Start
    Column(
        modifier = Modifier.fillMaxWidth(),
        horizontalAlignment = align
    ) {
        Surface(
            color = if (msg.isUser) Color(0xFF281420) else RM10Colors.Surface,
            shape = RoundedCornerShape(
                topStart = 14.dp,
                topEnd = 14.dp,
                bottomStart = if (msg.isUser) 14.dp else 4.dp,
                bottomEnd = if (msg.isUser) 4.dp else 14.dp
            ),
            border = BorderStroke(
                1.dp,
                if (msg.isUser) RM10Colors.Crimson.copy(alpha = 0.5f) else RM10Colors.Border
            ),
            modifier = Modifier.widthIn(max = 340.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                if (msg.isUser) {
                    Text(msg.text, style = MaterialTheme.typography.bodyMedium, color = RM10Colors.TextPrimary)
                } else {
                    FormattedAssistantText(
                        text = if (msg.isStreaming && msg.text.isEmpty()) "Prefilling on Hexagon HTP..." else msg.text,
                        isStreaming = msg.isStreaming
                    )
                }

                if (!msg.isUser && (msg.genTokens > 0 || msg.ttftMs > 0)) {
                    Spacer(Modifier.height(8.dp))
                    HorizontalDivider(color = RM10Colors.Border.copy(alpha = 0.6f))
                    Spacer(Modifier.height(6.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        val metrics = buildString {
                            append("%.1f tok/s".format(msg.tokPerSec))
                            append(" · %.0f GB/s".format(msg.effGbs))
                            append(" · TTFT %.0fms".format(msg.ttftMs))
                            if (msg.tokPerCycle > 1.05) {
                                append(" · E3 %.2fx".format(msg.tokPerCycle))
                            }
                        }
                        Text(
                            text = metrics,
                            style = MaterialTheme.typography.labelSmall,
                            color = RM10Colors.Cyan,
                            modifier = Modifier.weight(1f)
                        )
                        IconButton(
                            onClick = { onCopy(msg.text) },
                            modifier = Modifier.size(24.dp)
                        ) {
                            Icon(
                                Icons.Default.ContentCopy,
                                contentDescription = "Copy",
                                tint = RM10Colors.TextSecondary,
                                modifier = Modifier.size(14.dp)
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun FormattedAssistantText(text: String, isStreaming: Boolean) {
    // Lightweight fenced code block splitter for crisp Python/C++ readability
    val parts = remember(text) { text.split("```") }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        parts.forEachIndexed { idx, part ->
            val trimmed = part.trim('\n')
            if (trimmed.isEmpty() && parts.size > 1) return@forEachIndexed
            if (idx % 2 == 1) {
                // Code block
                val firstNl = trimmed.indexOf('\n')
                val lang = if (firstNl in 1..16) trimmed.substring(0, firstNl).trim() else ""
                val code = if (lang.isNotEmpty()) trimmed.substring(firstNl + 1) else trimmed
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(RM10Colors.CodeBg)
                        .padding(10.dp)
                ) {
                    if (lang.isNotEmpty()) {
                        Text(
                            lang.uppercase(),
                            style = MaterialTheme.typography.labelSmall,
                            color = RM10Colors.Amber
                        )
                        Spacer(Modifier.height(4.dp))
                    }
                    Text(
                        text = code + if (isStreaming && idx == parts.lastIndex) " ▍" else "",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 12.sp,
                        lineHeight = 17.sp,
                        color = Color(0xFFD6E4FF),
                        modifier = Modifier.horizontalScroll(rememberScrollState())
                    )
                }
            } else {
                Text(
                    text = trimmed + if (isStreaming && idx == parts.lastIndex) " ▍" else "",
                    style = MaterialTheme.typography.bodyMedium,
                    color = RM10Colors.TextPrimary
                )
            }
        }
    }
}
