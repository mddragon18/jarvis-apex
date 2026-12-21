package dev.jarvis.apex

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.service.quicksettings.TileService
import androidx.core.app.NotificationCompat
import io.livekit.android.AudioOptions
import io.livekit.android.AudioType
import io.livekit.android.LiveKit
import io.livekit.android.LiveKitOverrides
import io.livekit.android.events.RoomEvent
import io.livekit.android.events.collect
import io.livekit.android.room.Room
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.nio.charset.StandardCharsets
import java.util.concurrent.TimeUnit
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * June (Jarvis Apex) Android Foreground Service.
 *
 * Strictly uses MediaRecorder.AudioSource.MIC + AudioManager.MODE_NORMAL so connected
 * Bluetooth earbuds (CMF Buds 2 Plus) remain locked in stereo A2DP (never degraded to SCO/HFP).
 * Runs local openWakeWord ONNX inference on 80ms frames (0 kbps idle), maintains a 2-second
 * 16kHz PCM pre-roll ring buffer, and races serpent's 100ms Wake Arbiter at
 * http://100.114.72.57:8650/wake-claim before connecting to wss://serpent.peacock-skink.ts.net:7443.
 */
class JarvisWakeService : Service() {

    companion object {
        const val CHANNEL_ID = "jarvis_apex_wake"
        const val NOTIF_ID = 8650
        const val ARBITER_BASE = "http://100.114.72.57:8650"
        const val ARBITER_CLAIM_URL = "$ARBITER_BASE/wake-claim"
        const val ARBITER_HEALTH_URL = "$ARBITER_BASE/health"
        const val LIVEKIT_WSS_URL = "wss://serpent.peacock-skink.ts.net:7443"
        const val DEVICE_ID = "nothing-phone-4a-pro"
        const val SAMPLE_RATE = 16000
        const val FRAME_SAMPLES = OpenWakeWordEngine.FRAME_SAMPLES // 1280 samples = 80ms
        const val PRE_ROLL_BYTES = SAMPLE_RATE * 2 * 2 // 2.0s mono 16-bit PCM

        const val WAKE_THRESHOLD = 0.50f
        const val WAKE_COOLDOWN_MS = 2500L

        const val ACTION_FORCE_WAKE = "dev.jarvis.apex.FORCE_WAKE"
        const val ACTION_STOP_SESSION = "dev.jarvis.apex.STOP_SESSION"
        const val ACTION_PAUSE = "dev.jarvis.apex.PAUSE"
        const val ACTION_RESUME = "dev.jarvis.apex.RESUME"
        const val ACTION_TOGGLE_PAUSE = "dev.jarvis.apex.TOGGLE_PAUSE"
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val http = OkHttpClient.Builder()
        .connectTimeout(2, TimeUnit.SECONDS)
        .readTimeout(3, TimeUnit.SECONDS)
        .build()

    private val preRoll = ByteArray(PRE_ROLL_BYTES)
    private var preRollPos = 0

    @Volatile
    private var isPaused = false

    @Volatile
    private var lastWakeMs = 0L

    private var wakeEngine: OpenWakeWordEngine? = null
    @Volatile
    private var activeRoom: Room? = null
    private var roomEventsJob: Job? = null
    private var turnTimeoutJob: Job? = null
    private var autoCloseJob: Job? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createChannel()
        val notif = buildNotification("Listening locally on built-in mic (A2DP safe)", paused = false)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } else {
            startForeground(NOTIF_ID, notif)
        }

        JuneState.setServiceRunning(true)
        JuneState.updatePhase(VoicePhase.IDLE)
        enforceBluetoothA2dpSafeMode()
        refreshAudioOutputInfo()
        refreshBatteryState()

        scope.launch {
            val engine = OpenWakeWordEngine(assets)
            wakeEngine = engine
            JuneState.updateWakeModel(engine.modelName)
            if (!engine.loaded) {
                JuneState.setError("Wake model unavailable: ${engine.loadError}")
            }
        }
        scope.launch { captureLoop() }
        scope.launch { healthLoop() }
        requestTileRefresh()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_FORCE_WAKE -> {
                isPaused = false
                refreshBatteryState()
                scope.launch {
                    val rms = JuneState.current().rmsDb.toDouble().coerceAtLeast(-28.0)
                    raceWakeClaim(confidence = 0.99, rmsDb = rms, source = "Push-to-wake")
                }
            }
            ACTION_STOP_SESSION -> {
                disconnectRoom()
                val next = if (isPaused) VoicePhase.PAUSED else VoicePhase.IDLE
                JuneState.updatePhase(next)
                updateNotificationForCurrentState()
                requestTileRefresh()
            }
            ACTION_PAUSE -> setPaused(true)
            ACTION_RESUME -> setPaused(false)
            ACTION_TOGGLE_PAUSE -> setPaused(!isPaused)
        }
        return START_STICKY
    }

    override fun onDestroy() {
        disconnectRoom()
        wakeEngine?.close()
        wakeEngine = null
        JuneState.setServiceRunning(false)
        JuneState.updatePhase(VoicePhase.PAUSED)
        requestTileRefresh()
        scope.cancel()
        super.onDestroy()
    }

    private fun setPaused(paused: Boolean) {
        isPaused = paused
        if (paused) {
            disconnectRoom()
            wakeEngine?.reset()
            JuneState.updatePhase(VoicePhase.PAUSED)
            JuneState.updateRms(-90f)
        } else {
            enforceBluetoothA2dpSafeMode()
            JuneState.updatePhase(VoicePhase.IDLE)
        }
        updateNotificationForCurrentState()
        requestTileRefresh()
    }

    private fun enforceBluetoothA2dpSafeMode() {
        val am = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        am.mode = AudioManager.MODE_NORMAL
        @Suppress("DEPRECATION")
        if (am.isBluetoothScoOn) {
            am.stopBluetoothSco()
            am.isBluetoothScoOn = false
        }
    }

    private fun refreshAudioOutputInfo() {
        val am = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        val outs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        val bt = outs.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP ||
                it.type == AudioDeviceInfo.TYPE_BLE_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_BLE_SPEAKER
        }
        val wired = outs.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
                it.type == AudioDeviceInfo.TYPE_USB_HEADSET
        }
        val label = when {
            bt != null && !bt.productName.isNullOrBlank() -> bt.productName.toString()
            bt != null -> "Bluetooth audio"
            wired != null -> "Wired audio"
            else -> "Phone speaker"
        }
        JuneState.updateAudioOutput(label, a2dpSafe = am.mode == AudioManager.MODE_NORMAL)
    }

    private fun refreshBatteryState() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        JuneState.updateBatteryUnrestricted(pm.isIgnoringBatteryOptimizations(packageName))
    }

    private suspend fun healthLoop() {
        while (scope.isActive) {
            val req = Request.Builder().url(ARBITER_HEALTH_URL).get().build()
            val t0 = SystemClock.elapsedRealtime()
            try {
                http.newCall(req).execute().use { resp ->
                    val rtt = (SystemClock.elapsedRealtime() - t0).toInt().coerceAtLeast(1)
                    JuneState.updateHubHealth(resp.isSuccessful, if (resp.isSuccessful) rtt else null)
                }
            } catch (_: Exception) {
                JuneState.updateHubHealth(false, null)
            }
            refreshAudioOutputInfo()
            refreshBatteryState()
            delay(8_000L)
        }
    }

    private suspend fun captureLoop() {
        val frameBytes = FRAME_SAMPLES * 2
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(frameBytes * 4)

        val pcmShorts = ShortArray(FRAME_SAMPLES)
        val pcmBytes = ByteArray(frameBytes)
        var lastRmsEmitMs = 0L

        while (scope.isActive) {
            if (isPaused || activeRoom != null) {
                delay(200L)
                continue
            }

            val recorder = try {
                AudioRecord(
                    MediaRecorder.AudioSource.MIC, // Built-in mic, NEVER VOICE_COMMUNICATION / SCO
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    minBuf
                )
            } catch (_: SecurityException) {
                JuneState.setError("Microphone permission required")
                stopSelf()
                return
            }

            if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                recorder.release()
                JuneState.setError("AudioRecord failed to initialize")
                delay(1500L)
                continue
            }

            try {
                recorder.startRecording()
                while (scope.isActive && !isPaused && activeRoom == null) {
                    val read = recorder.read(pcmShorts, 0, FRAME_SAMPLES)
                    if (read <= 0) continue

                    // Convert to little-endian PCM16 bytes for pre-roll ring buffer
                    var bi = 0
                    for (i in 0 until read) {
                        val s = pcmShorts[i].toInt()
                        pcmBytes[bi++] = (s and 0xFF).toByte()
                        pcmBytes[bi++] = ((s shr 8) and 0xFF).toByte()
                    }
                    writePreRoll(pcmBytes, bi)

                    val rmsDb = computeRmsDb(pcmShorts, read)
                    val nowMs = SystemClock.elapsedRealtime()
                    if (nowMs - lastRmsEmitMs >= 120L) {
                        lastRmsEmitMs = nowMs
                        JuneState.updateRms(rmsDb.toFloat())
                    }

                    // Run local openWakeWord inference only when idle (not already in a LiveKit turn)
                    if (activeRoom == null && read == FRAME_SAMPLES) {
                        val engine = wakeEngine
                        if (engine != null && engine.loaded) {
                            val score = engine.predictFrame(pcmShorts)
                            if (score >= WAKE_THRESHOLD && nowMs - lastWakeMs > WAKE_COOLDOWN_MS) {
                                lastWakeMs = nowMs
                                engine.reset()
                                scope.launch {
                                    raceWakeClaim(
                                        confidence = score.toDouble(),
                                        rmsDb = rmsDb,
                                        source = "Wake word"
                                    )
                                }
                            }
                        }
                    }
                }
            } catch (_: SecurityException) {
                stopSelf()
                return
            } finally {
                try {
                    recorder.stop()
                } catch (_: Exception) {}
                try {
                    recorder.release()
                } catch (_: Exception) {}
            }
        }
    }

    @Synchronized
    private fun writePreRoll(src: ByteArray, len: Int) {
        for (i in 0 until len) {
            preRoll[preRollPos] = src[i]
            preRollPos = (preRollPos + 1) % PRE_ROLL_BYTES
        }
    }

    private fun computeRmsDb(pcm: ShortArray, len: Int): Double {
        if (len <= 0) return -90.0
        var sum = 0.0
        for (i in 0 until len) {
            val f = pcm[i] / 32768.0
            sum += f * f
        }
        val rms = sqrt(sum / len)
        return if (rms < 1e-6) -90.0 else (20.0 * log10(rms)).coerceAtLeast(-90.0)
    }

    private suspend fun raceWakeClaim(confidence: Double, rmsDb: Double, source: String) {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val payload = JSONObject()
            .put("device_id", DEVICE_ID)
            .put("confidence", confidence)
            .put("rms_db", rmsDb)
            .put("screen_active", pm.isInteractive)
            .put("ts_ms", System.currentTimeMillis())

        val req = Request.Builder()
            .url(ARBITER_CLAIM_URL)
            .post(payload.toString().toRequestBody("application/json".toMediaType()))
            .build()

        JuneState.updatePhase(VoicePhase.THINKING)
        JuneState.updateOverlay(
            transcript = "",
            toolLine = "",
            replyText = ""
        )

        try {
            http.newCall(req).execute().use { resp ->
                val body = resp.body?.string() ?: run {
                    JuneState.setError("Empty arbiter response")
                    JuneState.updatePhase(if (isPaused) VoicePhase.PAUSED else VoicePhase.IDLE)
                    return
                }
                val json = JSONObject(body)
                val granted = json.optBoolean("grant", false)
                val winner = json.optString("winner", "unknown")
                val dbLabel = "%.0f dB".format(rmsDb)
                val detail = "$source, $dbLabel" + if (pm.isInteractive) " (screen on)" else ""
                JuneState.recordElection(
                    winner = if (winner == DEVICE_ID) "phone" else winner,
                    detail = detail,
                    wonByPhone = granted
                )
                JuneState.setError(null)

                if (granted) {
                    if (source == "Wake word") {
                        Handler(Looper.getMainLooper()).post {
                            if (!JuneVoiceInteractionService.showOverlayForWakeWord()) {
                                val fallback = Intent(applicationContext, JuneAssistActivity::class.java)
                                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP)
                                    .putExtra(JuneVoiceInteractionService.EXTRA_FROM_WAKE_WORD, true)
                                try {
                                    startActivity(fallback)
                                } catch (_: Exception) {}
                            }
                        }
                    }
                    val token = json.optString("token", "")
                    val url = json.optString("livekit_url", LIVEKIT_WSS_URL)
                    if (token.isNotEmpty()) {
                        connectLiveKit(url, token)
                    } else {
                        JuneState.setError("Arbiter granted wake without LiveKit token")
                        JuneState.updatePhase(VoicePhase.IDLE)
                    }
                } else {
                    JuneState.updateOverlay(
                        toolLine = "$winner won election",
                        replyText = ""
                    )
                    JuneState.updatePhase(VoicePhase.IDLE)
                }
            }
        } catch (e: Exception) {
            JuneState.setError("Hub unreachable: ${e.message ?: "timeout"}")
            JuneState.recordElection(
                winner = "offline",
                detail = "Could not reach serpent:8650",
                wonByPhone = false
            )
            JuneState.updatePhase(if (isPaused) VoicePhase.PAUSED else VoicePhase.IDLE)
        } finally {
            updateNotificationForCurrentState()
            requestTileRefresh()
        }
    }

    private suspend fun connectLiveKit(url: String, token: String) {
        enforceBluetoothA2dpSafeMode()
        disconnectRoom()

        try {
            val room = LiveKit.create(
                appContext = applicationContext,
                overrides = LiveKitOverrides(
                    audioOptions = AudioOptions(
                        audioOutputType = AudioType.MediaAudioType()
                    )
                )
            )
            activeRoom = room
            resetTurnWatchdog()
            roomEventsJob = scope.launch {
                room.events.collect { event ->
                    when (event) {
                        is RoomEvent.ActiveSpeakersChanged -> {
                            resetTurnWatchdog()
                            val remoteSpeaking = event.speakers.any { it != room.localParticipant }
                            val localSpeaking = event.speakers.any { it == room.localParticipant }
                            when {
                                remoteSpeaking -> {
                                    JuneState.updatePhase(VoicePhase.SPEAKING)
                                    updateNotificationForCurrentState()
                                }
                                localSpeaking && JuneState.current().phase == VoicePhase.LISTENING -> {
                                    JuneState.updatePhase(VoicePhase.LISTENING)
                                    updateNotificationForCurrentState()
                                }
                            }
                        }
                        is RoomEvent.DataReceived -> {
                            resetTurnWatchdog()
                            val raw = String(event.data, StandardCharsets.UTF_8)
                            handleRoomData(raw)
                        }
                        is RoomEvent.Disconnected -> {
                            turnTimeoutJob?.cancel()
                            autoCloseJob?.cancel()
                            activeRoom = null
                            JuneState.updatePhase(if (isPaused) VoicePhase.PAUSED else VoicePhase.IDLE)
                            updateNotificationForCurrentState()
                            requestTileRefresh()
                        }
                        else -> Unit
                    }
                }
            }

            room.connect(url, token)
            room.localParticipant.setMicrophoneEnabled(true)
            JuneState.updatePhase(VoicePhase.LISTENING)
            JuneState.updateOverlay(toolLine = "LiveKit connected")
            updateNotificationForCurrentState()
        } catch (e: Exception) {
            turnTimeoutJob?.cancel()
            autoCloseJob?.cancel()
            activeRoom = null
            JuneState.setError("LiveKit failed: ${e.message ?: "connect error"}")
            JuneState.updatePhase(if (isPaused) VoicePhase.PAUSED else VoicePhase.IDLE)
            updateNotificationForCurrentState()
        }
    }

    private fun resetTurnWatchdog() {
        turnTimeoutJob?.cancel()
        turnTimeoutJob = scope.launch {
            delay(45_000L)
            if (activeRoom != null) {
                disconnectRoom()
                JuneState.updatePhase(if (isPaused) VoicePhase.PAUSED else VoicePhase.IDLE)
                updateNotificationForCurrentState()
                requestTileRefresh()
            }
        }
    }

    private fun handleRoomData(raw: String) {
        try {
            val json = JSONObject(raw)
            val transcript = json.optString("transcript", "").takeIf { it.isNotEmpty() }
            val tool = json.optString("tool", "").takeIf { it.isNotEmpty() }
            val reply = json.optString("reply", "").takeIf { it.isNotEmpty() }
            val phaseStr = json.optString("phase", "")
            JuneState.updateOverlay(transcript = transcript, toolLine = tool, replyText = reply)
            when (phaseStr) {
                "thinking" -> {
                    autoCloseJob?.cancel()
                    scope.launch {
                        try { activeRoom?.localParticipant?.setMicrophoneEnabled(false) } catch (_: Exception) {}
                    }
                    JuneState.updatePhase(VoicePhase.THINKING)
                    updateNotificationForCurrentState()
                }
                "speaking" -> {
                    autoCloseJob?.cancel()
                    scope.launch {
                        try { activeRoom?.localParticipant?.setMicrophoneEnabled(false) } catch (_: Exception) {}
                    }
                    JuneState.updatePhase(VoicePhase.SPEAKING)
                    updateNotificationForCurrentState()
                }
                "listening" -> {
                    autoCloseJob?.cancel()
                    JuneState.updatePhase(VoicePhase.LISTENING)
                    updateNotificationForCurrentState()
                }
                "done", "idle" -> {
                    autoCloseJob?.cancel()
                    autoCloseJob = scope.launch {
                        delay(1500L)
                        disconnectRoom()
                        JuneState.updatePhase(if (isPaused) VoicePhase.PAUSED else VoicePhase.IDLE)
                        updateNotificationForCurrentState()
                        requestTileRefresh()
                    }
                }
            }
        } catch (_: Exception) {
            if (raw.isNotBlank()) {
                JuneState.updateOverlay(replyText = raw.trim())
            }
        }
    }

    private fun disconnectRoom() {
        turnTimeoutJob?.cancel()
        turnTimeoutJob = null
        autoCloseJob?.cancel()
        autoCloseJob = null
        roomEventsJob?.cancel()
        roomEventsJob = null
        val room = activeRoom
        activeRoom = null
        if (room != null) {
            try {
                room.disconnect()
            } catch (_: Exception) {}
        }
    }

    private fun updateNotificationForCurrentState() {
        val text = when (JuneState.current().phase) {
            VoicePhase.IDLE -> "Listening locally on built-in mic (A2DP safe)"
            VoicePhase.LISTENING -> "Streaming mic to serpent via LiveKit"
            VoicePhase.THINKING -> "Waiting on June (serpent:8642)"
            VoicePhase.SPEAKING -> "Speaking reply via Juniper (AAC stereo)"
            VoicePhase.PAUSED -> "Hands-free listening paused. Power hold still works."
        }
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.notify(NOTIF_ID, buildNotification(text, paused = isPaused))
    }

    private fun requestTileRefresh() {
        try {
            TileService.requestListeningState(
                this,
                ComponentName(this, JuneTileService::class.java)
            )
        } catch (_: Exception) {}
    }

    private fun createChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "June Wake Service", NotificationManager.IMPORTANCE_LOW)
        )
    }

    private fun buildNotification(text: String, paused: Boolean): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            1,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val talkIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, JarvisWakeService::class.java).setAction(ACTION_FORCE_WAKE),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val toggleAction = if (paused) ACTION_RESUME else ACTION_PAUSE
        val toggleLabel = if (paused) "Resume" else "Pause"
        val toggleIntent = PendingIntent.getService(
            this,
            3,
            Intent(this, JarvisWakeService::class.java).setAction(toggleAction),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("June")
            .setContentText(text)
            .setSmallIcon(R.drawable.ic_june_dot_mic)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .setSilent(true)
            .addAction(0, "Talk now", talkIntent)
            .addAction(0, toggleLabel, toggleIntent)
            .build()
    }
}
