package dev.rm10.inference.ui

import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.ExperimentalTextApi
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import dev.rm10.inference.R

/** One flat palette per theme, one accent. */
@Immutable
data class Palette(
    val id: String,
    val name: String,
    val bg: Color,
    val panel: Color,
    val panel2: Color,
    val line: Color,
    val text: Color,
    val muted: Color,
    val accent: Color,
    val onAccent: Color,
    val warn: Color,
    val bad: Color,
    val good: Color,
    val codeBg: Color,
    val light: Boolean = false
)

private fun c(rgb: Long) = Color(0xFF000000 or rgb)

val Palettes = listOf(
    Palette("original", "Original", c(0x0F1115), c(0x161920), c(0x1D212A), c(0x2A2F3A), c(0xE6E8EE), c(0x8D95A6), c(0x7C9CFF), c(0x0B0D12), c(0xF0B04A), c(0xEF6B6B), c(0x5FD39A), c(0x0A0C10)),
    Palette("oled", "OLED", c(0x000000), c(0x000000), c(0x0C0D10), c(0x25282F), c(0xE6E8EE), c(0x8B93A3), c(0x7C9CFF), c(0x0B0D12), c(0xF0B04A), c(0xEF6B6B), c(0x5FD39A), c(0x000000)),
    Palette("night", "Night", c(0x000000), c(0x0C0303), c(0x1A0707), c(0x3A1010), c(0xFFB3A8), c(0xB25A50), c(0xFF3B30), c(0x1A0000), c(0xFF8A3D), c(0xFF2D2D), c(0xFF6A4D), c(0x000000)),
    Palette("terminal", "Terminal", c(0x000000), c(0x040A05), c(0x0B1A0E), c(0x16381C), c(0xB8F5C4), c(0x5FA571), c(0x33FF66), c(0x00160A), c(0xE6C229), c(0xFF5555), c(0x33FF66), c(0x000000)),
    Palette("nord", "Nord", c(0x2E3440), c(0x3B4252), c(0x434C5E), c(0x4C566A), c(0xECEFF4), c(0xA3ADC2), c(0x88C0D0), c(0x232831), c(0xEBCB8B), c(0xBF616A), c(0xA3BE8C), c(0x272C36)),
    Palette("clear", "Clear", c(0xF6F7FA), c(0xFFFFFF), c(0xECEFF5), c(0xD5DAE4), c(0x1B1F29), c(0x5F6878), c(0x3556D6), c(0xFFFFFF), c(0xB86E00), c(0xC62F2F), c(0x1F8A5B), c(0xEEF1F6), light = true)
)

fun paletteById(id: String?) = Palettes.firstOrNull { it.id == id } ?: Palettes.first()

private val LocalPalette = staticCompositionLocalOf { Palettes.first() }

/** Atkinson Hyperlegible Next and Mono (SIL Open Font License 1.1, notice inside the font files). */
@OptIn(ExperimentalTextApi::class)
private fun face(res: Int, weight: Int, style: FontStyle = FontStyle.Normal) = Font(
    res, FontWeight(weight), style,
    variationSettings = FontVariation.Settings(FontVariation.weight(weight))
)

val Sans = FontFamily(
    face(R.font.atkinson_next, 400),
    face(R.font.atkinson_next, 500),
    face(R.font.atkinson_next, 600),
    face(R.font.atkinson_next, 700),
    face(R.font.atkinson_next_italic, 400, FontStyle.Italic),
    face(R.font.atkinson_next_italic, 700, FontStyle.Italic)
)
val Mono = FontFamily(face(R.font.atkinson_mono, 400), face(R.font.atkinson_mono, 600))

object Ui {
    val c: Palette
        @Composable get() = LocalPalette.current

    val title = TextStyle(fontFamily = Sans, fontWeight = FontWeight.Bold, fontSize = 20.sp, lineHeight = 26.sp)
    val body = TextStyle(fontFamily = Sans, fontSize = 16.sp, lineHeight = 24.sp)
    val item = TextStyle(fontFamily = Sans, fontWeight = FontWeight.Medium, fontSize = 15.5.sp, lineHeight = 21.sp)
    val small = TextStyle(fontFamily = Sans, fontSize = 13.5.sp, lineHeight = 19.sp)
    val tiny = TextStyle(fontFamily = Sans, fontSize = 12.5.sp, lineHeight = 17.sp)
    val figures = TextStyle(fontFamily = Sans, fontWeight = FontWeight.SemiBold, fontSize = 15.5.sp, lineHeight = 21.sp, fontFeatureSettings = "tnum")
    val code = TextStyle(fontFamily = Mono, fontSize = 13.5.sp, lineHeight = 20.sp)
}

@Composable
fun RM10Theme(palette: Palette, content: @Composable () -> Unit) {
    val base = if (palette.light) lightColorScheme() else darkColorScheme()
    MaterialTheme(
        colorScheme = base.copy(
            primary = palette.accent, onPrimary = palette.onAccent,
            background = palette.bg, onBackground = palette.text,
            surface = palette.panel, onSurface = palette.text,
            surfaceVariant = palette.panel2, onSurfaceVariant = palette.muted,
            outline = palette.line, error = palette.bad
        )
    ) {
        CompositionLocalProvider(
            LocalPalette provides palette,
            LocalTextSelectionColors provides TextSelectionColors(palette.accent, palette.accent.copy(alpha = 0.3f)),
            content = content
        )
    }
}
