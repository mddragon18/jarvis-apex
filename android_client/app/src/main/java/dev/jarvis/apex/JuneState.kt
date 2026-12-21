package dev.jarvis.apex

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class VoicePhase {
    IDLE,
    LISTENING,
    THINKING,
    SPEAKING,
    PAUSED
}

data class ElectionRecord(
    val timeLabel: String,
    val winner: String,
    val detail: String,
    val wonByPhone: Boolean
)

data class JuneUiState(
    val phase: VoicePhase = VoicePhase.IDLE,
    val rmsDb: Float = -42f,
    val serviceRunning: Boolean = false,
    val hubOnline: Boolean = false,
    val hubLatencyMs: Int? = null,
    val audioOutputName: String = "Phone speaker",
    val a2dpSafe: Boolean = true,
    val wakeModelName: String = "loading...",
    val lastElectionLabel: String = "phone standby",
    val elections: List<ElectionRecord> = emptyList(),
    val transcript: String = "",
    val toolLine: String = "",
    val replyText: String = "",
    val batteryUnrestricted: Boolean = false,
    val lastError: String? = null
)

object JuneState {
    private const val MAX_ELECTIONS = 8
    private val timeFmt = SimpleDateFormat("HH:mm:ss", Locale.US)

    private val _state = MutableStateFlow(JuneUiState())
    val state: StateFlow<JuneUiState> = _state.asStateFlow()

    fun current(): JuneUiState = _state.value

    fun updatePhase(phase: VoicePhase) {
        _state.update { it.copy(phase = phase) }
    }

    fun updateRms(db: Float) {
        _state.update { it.copy(rmsDb = db) }
    }

    fun setServiceRunning(running: Boolean) {
        _state.update { it.copy(serviceRunning = running) }
    }

    fun updateHubHealth(online: Boolean, latencyMs: Int?) {
        _state.update { it.copy(hubOnline = online, hubLatencyMs = latencyMs) }
    }

    fun updateAudioOutput(name: String, a2dpSafe: Boolean = true) {
        _state.update { it.copy(audioOutputName = name, a2dpSafe = a2dpSafe) }
    }

    fun updateWakeModel(name: String) {
        _state.update { it.copy(wakeModelName = name) }
    }

    fun updateBatteryUnrestricted(unrestricted: Boolean) {
        _state.update { it.copy(batteryUnrestricted = unrestricted) }
    }

    fun recordElection(winner: String, detail: String, wonByPhone: Boolean) {
        val now = timeFmt.format(Date())
        val rec = ElectionRecord(
            timeLabel = now,
            winner = winner,
            detail = detail,
            wonByPhone = wonByPhone
        )
        _state.update { cur ->
            val label = if (wonByPhone) "phone won" else "$winner won"
            cur.copy(
                lastElectionLabel = label,
                elections = (listOf(rec) + cur.elections).take(MAX_ELECTIONS)
            )
        }
    }

    fun updateOverlay(
        transcript: String? = null,
        toolLine: String? = null,
        replyText: String? = null
    ) {
        _state.update { cur ->
            cur.copy(
                transcript = transcript ?: cur.transcript,
                toolLine = toolLine ?: cur.toolLine,
                replyText = replyText ?: cur.replyText
            )
        }
    }

    fun setError(message: String?) {
        _state.update { it.copy(lastError = message) }
    }
}
