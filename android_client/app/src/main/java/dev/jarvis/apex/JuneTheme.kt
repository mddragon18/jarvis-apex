package dev.jarvis.apex

import androidx.compose.ui.graphics.Color

/**
 * Hardware-native Nothing OS / Braun field-instrument palette.
 * Pure OLED #000000 canvas, matte dark surfaces, hairline dividers,
 * and Nothing Signal Red reserved strictly for armed, capture, and stop states.
 */
object JuneColors {
    val Oled = Color(0xFF000000)
    val MeterWell = Color(0xFF0C0C0B)
    val SheetBg = Color(0xFF111110)
    val Surface = Color(0xFF141413)
    val SurfaceRaised = Color(0xFF1C1C1B)
    val Hairline = Color(0xFF262626)
    val MeterWellBorder = Color(0xFF1F1F1E)
    val SheetBorder = Color(0xFF2C2C2A)

    val InkPrimary = Color(0xFFF2F2EE)
    val InkMuted = Color(0xFF8A8A86)
    val InkDim = Color(0xFF5C5C58)
    val InkOff = Color(0xFF222220)
    val InkOfflineDot = Color(0xFF4A4A47)

    val SignalRed = Color(0xFFD71921)
    val OkGreen = Color(0xFF34D399)
}
