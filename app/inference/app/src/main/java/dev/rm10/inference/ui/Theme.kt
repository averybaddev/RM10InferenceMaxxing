package dev.rm10.inference.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

object RM10Colors {
    val Bg = Color(0xFF090B10)
    val Surface = Color(0xFF121621)
    val SurfaceElevated = Color(0xFF1A2030)
    val Border = Color(0xFF262F45)
    val Crimson = Color(0xFFFF2E54)
    val Cyan = Color(0xFF00E5FF)
    val Emerald = Color(0xFF00E676)
    val Amber = Color(0xFFFFB300)
    val TextPrimary = Color(0xFFF2F5FA)
    val TextSecondary = Color(0xFF94A3B8)
    val CodeBg = Color(0xFF0B0E16)
}

private val RM10ColorScheme = darkColorScheme(
    primary = RM10Colors.Crimson,
    onPrimary = Color.White,
    primaryContainer = Color(0xFF4A1020),
    onPrimaryContainer = Color(0xFFFFD9E0),
    secondary = RM10Colors.Cyan,
    onSecondary = Color(0xFF002026),
    secondaryContainer = Color(0xFF0D2E38),
    onSecondaryContainer = Color(0xFFB3F7FF),
    tertiary = RM10Colors.Emerald,
    background = RM10Colors.Bg,
    onBackground = RM10Colors.TextPrimary,
    surface = RM10Colors.Surface,
    onSurface = RM10Colors.TextPrimary,
    surfaceVariant = RM10Colors.SurfaceElevated,
    onSurfaceVariant = RM10Colors.TextSecondary,
    outline = RM10Colors.Border
)

private val RM10Typography = Typography(
    titleLarge = TextStyle(fontWeight = FontWeight.Bold, fontSize = 20.sp, letterSpacing = 0.2.sp),
    titleMedium = TextStyle(fontWeight = FontWeight.SemiBold, fontSize = 16.sp),
    bodyMedium = TextStyle(fontSize = 14.sp, lineHeight = 20.sp),
    labelMedium = TextStyle(fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Medium, fontSize = 12.sp),
    labelSmall = TextStyle(fontFamily = FontFamily.Monospace, fontSize = 11.sp)
)

@Composable
fun RM10Theme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = RM10ColorScheme,
        typography = RM10Typography,
        content = content
    )
}
