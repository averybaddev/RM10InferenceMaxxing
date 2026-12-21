package dev.rm10.inference.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.PathParser
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/** Line icons on a 24-unit grid, drawn with a 1.8 stroke. */
private fun icon(name: String, path: String, filled: Boolean = false): ImageVector =
    ImageVector.Builder(name, 24.dp, 24.dp, 24f, 24f).addPath(
        pathData = addPathNodes(path),
        fill = if (filled) SolidColor(Color.Black) else null,
        stroke = if (filled) null else SolidColor(Color.Black),
        strokeLineWidth = 1.8f,
        strokeLineCap = StrokeCap.Round,
        strokeLineJoin = StrokeJoin.Round
    ).build()

object Icons {
    val Menu = icon("menu", "M4 7h16M4 12h16M4 17h16")
    val Plus = icon("plus", "M12 5v14M5 12h14")
    val Up = icon("up", "M12 19V5M5.5 11.5L12 5l6.5 6.5")
    val Down = icon("down", "M12 5v14M5.5 12.5L12 19l6.5-6.5")
    val Stop = icon("stop", "M8.5 7h7A1.5 1.5 0 0 1 17 8.5v7a1.5 1.5 0 0 1-1.5 1.5h-7A1.5 1.5 0 0 1 7 15.5v-7A1.5 1.5 0 0 1 8.5 7z", filled = true)
    val Chevron = icon("chevron", "M7 10l5 5 5-5")
    val Check = icon("check", "M5 12.5l4.5 4.5L19 7.5")
    val Copy = icon("copy", "M10 9h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-8a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2zM5 15.5A2 2 0 0 1 4 14V5a2 2 0 0 1 2-2h8a2 2 0 0 1 1.6.8")
    val Share = icon("share", "M12 15V4M7.5 8L12 3.5 16.5 8M5 13v5a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-5")
    val Engine = icon("engine", "M8 6h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2zM10 10h4v4h-4zM9.5 6V3M14.5 6V3M9.5 21v-3M14.5 21v-3M6 9.5H3M6 14.5H3M21 9.5h-3M21 14.5h-3")
    val Gauge = icon("gauge", "M4.9 18.5a9 9 0 1 1 14.2 0M12 14l4-4.5")
    val Podium = icon("podium", "M9 20V5h6v15M3 20v-9h6M15 14h6v6M2.5 20h19")
}

@Composable
fun Glyph(icon: ImageVector, tint: Color, size: Dp = 20.dp, label: String? = null, modifier: Modifier = Modifier) {
    Icon(icon, label, modifier.size(size), tint)
}

private const val R_PATH = "M12 200 V50 H66 A41 41 0 0 1 66 132 H12 M62 132 L108 200"
private const val M_PATH = "M158 212 V62 L228 140 L298 62 V212"
private const val TEN_PATH = "M346 78 L382 50 V200 M430 98 A48 48 0 0 1 526 98 V152 A48 48 0 0 1 430 152 Z"

/** RM10 in stroke lettering; the M takes the theme's accent. */
@Composable
fun Wordmark(height: Dp = 20.dp, modifier: Modifier = Modifier) {
    val c = Ui.c
    val paths = remember { listOf(R_PATH, M_PATH, TEN_PATH).map { PathParser().parsePathString(it).toPath() } }
    Canvas(modifier.semantics { contentDescription = "RM10" }.height(height).aspectRatio(538f / 174f)) {
        val k = size.height / 174f
        scale(k, k, pivot = androidx.compose.ui.geometry.Offset.Zero) {
            translate(0f, -38f) {
                val word = Stroke(24f, cap = StrokeCap.Round, join = StrokeJoin.Round)
                drawPath(paths[0], c.text, style = word)
                drawPath(paths[2], c.text, style = word)
                drawPath(paths[1], c.accent, style = Stroke(27f, join = StrokeJoin.Round))
            }
        }
    }
}
