package dev.jarvis.apex

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.unit.dp
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * Signature dot-matrix acoustic LED field (24x7 on Edge Home, 24x3 on Assistant Overlay).
 * Driven smoothly by live microphone RMS and VoicePhase.
 */
@Composable
fun DotMatrixMeter(
    cols: Int,
    rows: Int,
    phase: VoicePhase,
    rmsDb: Float,
    dotRadiusDp: Float = 2.4f,
    modifier: Modifier = Modifier
) {
    var timeSec by remember { mutableFloatStateOf(0f) }

    LaunchedEffect(phase) {
        if (phase == VoicePhase.PAUSED) {
            return@LaunchedEffect
        }
        val startNanos = withFrameNanos { it }
        while (true) {
            withFrameNanos { frame ->
                timeSec = (frame - startNanos) / 1_000_000_000f
            }
        }
    }

    // Normalize dBFS [-58..-10] -> [0..1] for lively audio response
    val liveLevel = ((rmsDb + 58f) / 48f).coerceIn(0f, 1f)

    Canvas(modifier = modifier) {
        val stepX = size.width / cols
        val stepY = size.height / rows
        val midRow = (rows - 1) / 2f
        val radius = dotRadiusDp.dp.toPx()

        for (c in 0 until cols) {
            val x = c.toFloat() / (cols - 1).coerceAtLeast(1)
            val centerFade = sin(x * PI).toFloat()
            val amp = when (phase) {
                VoicePhase.PAUSED -> 0f
                VoicePhase.IDLE -> {
                    val breathe = 0.5f + 0.5f * sin(timeSec * 1.4f - c * 0.22f)
                    val base = (0.14f + 0.18f * breathe + liveLevel * 0.35f) * (0.45f + 0.55f * centerFade)
                    base.coerceIn(0.08f, 0.95f)
                }
                VoicePhase.LISTENING -> {
                    val w1 = abs(sin(timeSec * 5.2f + c * 0.52f))
                    val w2 = abs(sin(timeSec * 3.1f - c * 0.85f))
                    val gain = (0.40f + liveLevel * 0.65f).coerceAtMost(1f)
                    ((0.22f + 0.78f * (w1 * 0.6f + w2 * 0.4f)) * gain * (0.35f + 0.65f * centerFade)).coerceIn(0f, 1f)
                }
                VoicePhase.THINKING -> {
                    val pos = ((sin(timeSec * 2.8f) + 1f) * 0.5f) * (cols - 1)
                    val dist = abs(c - pos)
                    when {
                        dist < 1.2f -> 0.85f
                        dist < 2.6f -> 0.45f
                        dist < 4.0f -> 0.20f
                        else -> 0.06f
                    }
                }
                VoicePhase.SPEAKING -> {
                    val cadence = 0.55f + 0.45f * sin(timeSec * 6.5f) * sin(timeSec * 2.3f + 0.7f)
                    val shape = abs(sin(timeSec * 7.8f + c * 0.68f)) * 0.65f +
                        abs(cos(timeSec * 4.4f - c * 0.42f)) * 0.35f
                    ((0.22f + 0.78f * cadence * shape) * (0.4f + 0.6f * centerFade)).coerceIn(0f, 1f)
                }
            }

            val maxHalfRows = amp * (midRow + 0.45f)

            for (r in 0 until rows) {
                val cx = stepX * c + stepX * 0.5f
                val cy = stepY * r + stepY * 0.5f
                val distFromMid = abs(r - midRow)

                val color = when {
                    phase == VoicePhase.PAUSED -> {
                        if (distFromMid == 0f) JuneColors.InkDim else JuneColors.InkOff
                    }
                    phase == VoicePhase.THINKING -> {
                        when {
                            distFromMid <= 0.6f && amp > 0.3f -> JuneColors.InkPrimary
                            distFromMid <= 1.2f && amp > 0.6f -> JuneColors.SignalRed
                            distFromMid == 0f && amp > 0.15f -> JuneColors.InkMuted
                            else -> JuneColors.InkOff
                        }
                    }
                    distFromMid <= maxHalfRows -> {
                        val peakRow = if (rows >= 5) 2.2f else 0.9f
                        when {
                            (phase == VoicePhase.LISTENING || phase == VoicePhase.SPEAKING) &&
                                distFromMid >= peakRow -> JuneColors.SignalRed
                            phase == VoicePhase.IDLE &&
                                (c == cols / 2 || c == cols / 2 - 1) &&
                                distFromMid == 0f -> JuneColors.SignalRed
                            else -> JuneColors.InkPrimary
                        }
                    }
                    else -> JuneColors.InkOff
                }

                drawCircle(
                    color = color,
                    radius = radius,
                    center = Offset(cx, cy)
                )
            }
        }
    }
}
