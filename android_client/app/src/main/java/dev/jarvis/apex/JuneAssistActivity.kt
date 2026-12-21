package dev.jarvis.apex

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.delay

/**
 * Translucent floating bottom sheet fallback for Bluetooth VOICE_COMMAND / ACTION_ASSIST.
 * Keeps the underlying app visible; zero pills, zero "text · text".
 */
class JuneAssistActivity : ComponentActivity() {

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (!intent.getBooleanExtra(JuneVoiceInteractionService.EXTRA_FROM_WAKE_WORD, false)) {
            triggerWake()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (!intent.getBooleanExtra(JuneVoiceInteractionService.EXTRA_FROM_WAKE_WORD, false)) {
            triggerWake()
        }

        setContent {
            val ui by JuneState.state.collectAsState()
            var sawActive by remember { mutableStateOf(false) }

            LaunchedEffect(ui.phase) {
                if (ui.phase == VoicePhase.LISTENING || ui.phase == VoicePhase.THINKING || ui.phase == VoicePhase.SPEAKING) {
                    sawActive = true
                } else if (sawActive && ui.phase == VoicePhase.IDLE) {
                    delay(1800L)
                    finish()
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.35f))
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null
                    ) { finish() }
            ) {
                Column(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                        .background(Color(0xFF141414))
                        .clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null
                        ) {}
                        .navigationBarsPadding()
                        .padding(horizontal = 24.dp, vertical = 18.dp)
                ) {
                    val barColor = when (ui.phase) {
                        VoicePhase.SPEAKING -> JuneColors.OkGreen
                        VoicePhase.THINKING -> JuneColors.InkPrimary
                        VoicePhase.PAUSED -> JuneColors.InkDim
                        else -> JuneColors.SignalRed
                    }
                    val level = if (ui.phase == VoicePhase.THINKING) {
                        0.55f
                    } else {
                        ((ui.rmsDb + 58f) / 48f).coerceIn(0.18f, 1f)
                    }

                    // Thin horizontal voice-level line
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(3.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .fillMaxHeight()
                                .fillMaxWidth(level)
                                .background(barColor)
                        )
                    }

                    Spacer(Modifier.height(18.dp))

                    val mainText = when {
                        ui.lastError != null -> ui.lastError ?: ""
                        ui.transcript.isNotBlank() -> ui.transcript
                        ui.phase == VoicePhase.THINKING -> "Thinking..."
                        ui.phase == VoicePhase.SPEAKING -> "Speaking..."
                        else -> "Listening..."
                    }
                    Text(
                        text = mainText,
                        color = if (ui.lastError != null) JuneColors.SignalRed else JuneColors.InkPrimary,
                        fontSize = 20.sp,
                        lineHeight = 26.sp,
                        fontWeight = FontWeight.Medium
                    )

                    if (ui.replyText.isNotBlank()) {
                        Spacer(Modifier.height(12.dp))
                        Text(
                            text = ui.replyText,
                            color = Color(0xFFC8C8C4),
                            fontSize = 17.sp,
                            lineHeight = 23.sp
                        )
                    }

                    Spacer(Modifier.height(22.dp))

                    // Plain borderless text actions
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "Stop",
                            color = JuneColors.SignalRed,
                            fontSize = 15.sp,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier
                                .clickable { stopSession() }
                                .padding(vertical = 8.dp, horizontal = 4.dp)
                        )
                        Text(
                            text = "Close",
                            color = JuneColors.InkMuted,
                            fontSize = 15.sp,
                            modifier = Modifier
                                .clickable { finish() }
                                .padding(vertical = 8.dp, horizontal = 4.dp)
                        )
                    }
                }
            }
        }
    }

    private fun triggerWake() {
        val intent = Intent(this, JarvisWakeService::class.java)
            .setAction(JarvisWakeService.ACTION_FORCE_WAKE)
        try {
            if (JuneState.current().serviceRunning) {
                startService(intent)
            } else {
                ContextCompat.startForegroundService(this, intent)
            }
        } catch (_: Exception) {}
    }

    private fun stopSession() {
        if (JuneState.current().serviceRunning) {
            startService(
                Intent(this, JarvisWakeService::class.java)
                    .setAction(JarvisWakeService.ACTION_STOP_SESSION)
            )
        }
        finish()
    }
}
