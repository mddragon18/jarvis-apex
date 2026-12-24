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
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.service.quicksettings.TileService
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import org.json.JSONObject
import java.util.concurrent.TimeUnit
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * June (Jarvis Apex) Android Foreground Service — Direct Persistent Tailscale WebSocket Transport.
 *
 * - Strictly uses MediaRecorder.AudioSource.MIC + AudioManager.MODE_NORMAL + AudioAttributes.USAGE_MEDIA
 *   so Bluetooth earbuds (CMF Buds 2 Plus) remain locked in stereo A2DP (never degraded to SCO/HFP).
 * - Maintains a persistent WebSocket (`ws://100.114.72.57:8651/ws/voice`) over WireGuard Tailscale
 *   (0 kbps idle, 0ms cold-connect penalty on turns, zero WebRTC/ICE/DTLS negotiation lag).
 * - Push-to-Wake skips the 100ms multi-device arbiter race and streams mic PCM immediately.
 * - Hands-free "Hey June" runs local openWakeWord ONNX, races serpent's arbiter, and immediately
 *   flushes the rolling pre-roll PCM buffer over the open WebSocket so zero opening syllables clip.
 * - Incoming 24kHz mono PCM16 TTS frames play gaplessly via a warm AudioTrack on STREAM_MUSIC.
 */
class JarvisWakeService : Service() {

    companion object {
        const val CHANNEL_ID = "jarvis_apex_wake"
        const val NOTIF_ID = 8650
        const val ARBITER_BASE = "http://100.114.72.57:8650"
        const val ARBITER_CLAIM_URL = "$ARBITER_BASE/wake-claim"
        const val ARBITER_HEALTH_URL = "$ARBITER_BASE/health"
        const val WS_VOICE_URL = "ws://100.114.72.57:8651/ws/voice?device_id=nothing-phone-4a-pro"
        const val DEVICE_ID = "nothing-phone-4a-pro"

        const val SAMPLE_RATE_IN = 16000
        const val SAMPLE_RATE_OUT = 24000
        const val OWW_FRAME_SAMPLES = OpenWakeWordEngine.FRAME_SAMPLES // 1280 samples = 80ms
        const val STREAM_CHUNK_SAMPLES = 640 // 40ms low-latency capture frames
        const val PRE_ROLL_BYTES = SAMPLE_RATE_IN * 2 * 2 // 2.0s mono 16-bit PCM
        const val PRE_ROLL_FLUSH_BYTES = (SAMPLE_RATE_IN * 2 * 12) / 10 // Flush last 1.2s on wake-word

        const val WAKE_THRESHOLD = 0.50f
        const val MIN_WAKE_RMS_DB = -38.0
        const val WAKE_STREAK_REQUIRED = 2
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
        .readTimeout(0, TimeUnit.MILLISECONDS) // Required for persistent WebSockets
        .pingInterval(20, TimeUnit.SECONDS)
        .build()

    private val arbiterHttp = OkHttpClient.Builder()
        .connectTimeout(2, TimeUnit.SECONDS)
        .readTimeout(3, TimeUnit.SECONDS)
        .build()

    private val preRoll = ByteArray(PRE_ROLL_BYTES)
    private var preRollPos = 0
    private var preRollFilled = 0

    @Volatile
    private var handsFreeEnabled = false

    @Volatile
    private var micNeededForTurn = false

    @Volatile
    private var streamingToServer = false

    @Volatile
    private var turnInProgress = false

    @Volatile
    private var lastWakeMs = 0L

    @Volatile
    private var activeRecorder: AudioRecord? = null

    private var wakeEngine: OpenWakeWordEngine? = null

    @Volatile
    private var activeWs: WebSocket? = null

    @Volatile
    private var wsOpen = false

    private val wsLock = Any()
    private var wsConnectDeferred: CompletableDeferred<Boolean>? = null
    private var wsReconnectJob: Job? = null
    private var turnTimeoutJob: Job? = null
    private var autoCloseJob: Job? = null
    private var followupTimeoutJob: Job? = null

    @Volatile
    private var pendingFollowupMs: Long = 0L

    private val playbackChannel = Channel<ByteArray>(Channel.UNLIMITED)
    private val trackLock = Any()
    private var audioTrack: AudioTrack? = null

    @Volatile
    private var playbackPendingChunks = 0

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        handsFreeEnabled = JunePrefs.isHandsFreeEnabled(this)
        createChannel()
        val initText = if (handsFreeEnabled) {
            "Listening locally on built-in mic (A2DP safe)"
        } else {
            "Connecting to June..."
        }
        val notif = buildNotification(initText, paused = !handsFreeEnabled)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } else {
            startForeground(NOTIF_ID, notif)
        }

        JuneState.setServiceRunning(true)
        JuneState.updatePhase(if (handsFreeEnabled) VoicePhase.IDLE else VoicePhase.PAUSED)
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
        scope.launch { playbackLoop() }
        scope.launch { captureLoop() }
        scope.launch { healthLoop() }
        if (handsFreeEnabled) {
            ensureWebSocketConnectedAsync()
        }
        requestTileRefresh()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_FORCE_WAKE -> {
                refreshBatteryState()
                scope.launch { startDirectTurn(source = "push_to_wake", flushPreRoll = false) }
            }
            ACTION_STOP_SESSION -> {
                cancelActiveTurn()
                if (!JunePrefs.isHandsFreeEnabled(this)) {
                    stopCompletely()
                } else {
                    JuneState.updatePhase(VoicePhase.IDLE)
                    updateNotificationForCurrentState()
                    requestTileRefresh()
                }
            }
            ACTION_PAUSE -> {
                JunePrefs.setHandsFreeEnabled(this, false)
                handsFreeEnabled = false
                stopCompletely()
            }
            ACTION_RESUME -> {
                JunePrefs.setHandsFreeEnabled(this, true)
                handsFreeEnabled = true
                enforceBluetoothA2dpSafeMode()
                JuneState.updatePhase(VoicePhase.IDLE)
                ensureWebSocketConnectedAsync()
                updateNotificationForCurrentState()
                requestTileRefresh()
            }
            ACTION_TOGGLE_PAUSE -> {
                if (JunePrefs.isHandsFreeEnabled(this)) {
                    JunePrefs.setHandsFreeEnabled(this, false)
                    handsFreeEnabled = false
                    stopCompletely()
                } else {
                    JunePrefs.setHandsFreeEnabled(this, true)
                    handsFreeEnabled = true
                    enforceBluetoothA2dpSafeMode()
                    JuneState.updatePhase(VoicePhase.IDLE)
                    ensureWebSocketConnectedAsync()
                    updateNotificationForCurrentState()
                    requestTileRefresh()
                }
            }
            else -> {
                if (!JunePrefs.isHandsFreeEnabled(this) && !turnInProgress) {
                    stopCompletely()
                }
            }
        }
        return if (JunePrefs.isHandsFreeEnabled(this)) START_STICKY else START_NOT_STICKY
    }

    override fun onDestroy() {
        handsFreeEnabled = false
        micNeededForTurn = false
        streamingToServer = false
        turnInProgress = false
        turnTimeoutJob?.cancel()
        autoCloseJob?.cancel()
        followupTimeoutJob?.cancel()
        wsReconnectJob?.cancel()
        stopActiveRecorder()
        closeWebSocket()
        releaseAudioTrack()
        playbackChannel.close()
        wakeEngine?.close()
        wakeEngine = null
        JuneState.setServiceRunning(false)
        JuneState.updatePhase(VoicePhase.PAUSED)
        JuneState.updateRms(-90f)
        requestTileRefresh()
        scope.cancel()
        super.onDestroy()
    }

    private fun stopActiveRecorder() {
        val rec = activeRecorder
        activeRecorder = null
        if (rec != null) {
            try { rec.stop() } catch (_: Exception) {}
            try { rec.release() } catch (_: Exception) {}
        }
    }

    private fun stopCompletely() {
        handsFreeEnabled = false
        micNeededForTurn = false
        streamingToServer = false
        turnInProgress = false
        pendingFollowupMs = 0L
        turnTimeoutJob?.cancel()
        autoCloseJob?.cancel()
        followupTimeoutJob?.cancel()
        wsReconnectJob?.cancel()
        stopActiveRecorder()
        flushPlayback()
        closeWebSocket()
        wakeEngine?.reset()
        JuneState.setServiceRunning(false)
        JuneState.updatePhase(VoicePhase.PAUSED)
        JuneState.updateRms(-90f)
        requestTileRefresh()
        try {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } catch (_: Exception) {}
        stopSelf()
    }

    private fun finishTurnOrIdle() {
        streamingToServer = false
        micNeededForTurn = false
        turnInProgress = false
        pendingFollowupMs = 0L
        turnTimeoutJob?.cancel()
        followupTimeoutJob?.cancel()
        wakeEngine?.reset()
        if (!JunePrefs.isHandsFreeEnabled(this)) {
            stopCompletely()
        } else {
            handsFreeEnabled = true
            JuneState.updatePhase(VoicePhase.IDLE)
            ensureWebSocketConnectedAsync()
            updateNotificationForCurrentState()
            requestTileRefresh()
        }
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

    // ---- Warm 24kHz Media AudioTrack Playback (A2DP stereo safe) ----

    private fun ensureAudioTrack(): AudioTrack {
        synchronized(trackLock) {
            val existing = audioTrack
            if (existing != null && existing.state == AudioTrack.STATE_INITIALIZED) {
                if (existing.playState != AudioTrack.PLAYSTATE_PLAYING) {
                    existing.play()
                }
                return existing
            }
            val minBuf = AudioTrack.getMinBufferSize(
                SAMPLE_RATE_OUT,
                AudioFormat.CHANNEL_OUT_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            ).coerceAtLeast(SAMPLE_RATE_OUT / 4 * 2) // >=250ms smooth buffer

            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setSampleRate(SAMPLE_RATE_OUT)
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build()
                )
                .setBufferSizeInBytes(minBuf * 2)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()
            track.play()
            audioTrack = track
            return track
        }
    }

    private fun flushPlayback() {
        while (playbackChannel.tryReceive().isSuccess) {
            playbackPendingChunks = (playbackPendingChunks - 1).coerceAtLeast(0)
        }
        playbackPendingChunks = 0
        synchronized(trackLock) {
            val t = audioTrack
            if (t != null && t.state == AudioTrack.STATE_INITIALIZED) {
                try {
                    t.pause()
                    t.flush()
                    t.play()
                } catch (_: Exception) {}
            }
        }
    }

    private fun releaseAudioTrack() {
        flushPlayback()
        synchronized(trackLock) {
            val t = audioTrack
            audioTrack = null
            if (t != null) {
                try { t.stop() } catch (_: Exception) {}
                try { t.release() } catch (_: Exception) {}
            }
        }
    }

    private suspend fun playbackLoop() {
        for (pcm in playbackChannel) {
            try {
                if (pcm.isNotEmpty()) {
                    val track = ensureAudioTrack()
                    var offset = 0
                    while (offset < pcm.size && scope.isActive) {
                        val written = track.write(pcm, offset, pcm.size - offset, AudioTrack.WRITE_BLOCKING)
                        if (written <= 0) break
                        offset += written
                    }
                }
            } catch (_: Exception) {
            } finally {
                playbackPendingChunks = (playbackPendingChunks - 1).coerceAtLeast(0)
            }
        }
    }

    // ---- Persistent Tailscale WebSocket ----

    private fun ensureWebSocketConnectedAsync() {
        scope.launch { ensureWebSocketConnected() }
    }

    private suspend fun ensureWebSocketConnected(timeoutMs: Long = 2500L): Boolean {
        val deferred: CompletableDeferred<Boolean>
        synchronized(wsLock) {
            if (wsOpen && activeWs != null) return true
            val pending = wsConnectDeferred
            if (pending != null && !pending.isCompleted) {
                deferred = pending
            } else {
                deferred = CompletableDeferred()
                wsConnectDeferred = deferred
                openWebSocketLocked(deferred)
            }
        }
        return withTimeoutOrNull(timeoutMs) { deferred.await() } ?: false
    }

    private fun openWebSocketLocked(deferred: CompletableDeferred<Boolean>) {
        wsReconnectJob?.cancel()
        val req = Request.Builder().url(WS_VOICE_URL).build()
        activeWs = http.newWebSocket(req, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                synchronized(wsLock) {
                    if (activeWs === webSocket) {
                        wsOpen = true
                        deferred.complete(true)
                    }
                }
                JuneState.setError(null)
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                handleServerJson(text)
            }

            override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                resetTurnWatchdog()
                val raw = bytes.toByteArray()
                if (raw.isNotEmpty()) {
                    playbackPendingChunks++
                    playbackChannel.trySend(raw)
                }
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                handleWsDrop(webSocket, null)
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                handleWsDrop(webSocket, t.message)
            }
        })
    }

    private fun handleWsDrop(webSocket: WebSocket, errMsg: String?) {
        synchronized(wsLock) {
            if (activeWs !== webSocket) return
            activeWs = null
            wsOpen = false
            wsConnectDeferred?.complete(false)
            wsConnectDeferred = null
        }
        if (turnInProgress) {
            streamingToServer = false
            turnInProgress = false
            if (!errMsg.isNullOrBlank()) {
                JuneState.setError("Voice link dropped: $errMsg")
            }
            finishTurnOrIdle()
        }
        if (handsFreeEnabled && scope.isActive) {
            wsReconnectJob?.cancel()
            wsReconnectJob = scope.launch {
                var backoffMs = 1500L
                while (scope.isActive && handsFreeEnabled && !wsOpen) {
                    delay(backoffMs)
                    if (!handsFreeEnabled || wsOpen) break
                    val ok = ensureWebSocketConnected(3000L)
                    if (ok) break
                    backoffMs = (backoffMs * 2L).coerceAtMost(10_000L)
                }
            }
        }
    }

    private fun closeWebSocket() {
        val ws: WebSocket?
        synchronized(wsLock) {
            ws = activeWs
            activeWs = null
            wsOpen = false
            wsConnectDeferred?.complete(false)
            wsConnectDeferred = null
        }
        try {
            ws?.close(1000, "client_stop")
        } catch (_: Exception) {}
    }

    private fun cancelActiveTurn() {
        streamingToServer = false
        micNeededForTurn = false
        turnInProgress = false
        pendingFollowupMs = 0L
        turnTimeoutJob?.cancel()
        autoCloseJob?.cancel()
        followupTimeoutJob?.cancel()
        flushPlayback()
        try {
            activeWs?.send(JSONObject().put("type", "stop").toString())
        } catch (_: Exception) {}
    }

    private suspend fun beginFollowupWindow(windowMs: Long) {
        val ws = activeWs
        if (ws == null || !wsOpen || !turnInProgress) {
            finishTurnOrIdle()
            return
        }
        // Short echo-tail guard so June's final speaker tail never self-triggers VAD
        delay(350L)
        if (!turnInProgress || !wsOpen) return

        val startPayload = JSONObject()
            .put("type", "turn_start")
            .put("device_id", DEVICE_ID)
            .put("source", "followup")
            .put("followup", true)
            .put("sample_rate", SAMPLE_RATE_IN)
        ws.send(startPayload.toString())

        micNeededForTurn = true
        streamingToServer = true
        JuneState.updatePhase(VoicePhase.LISTENING)
        updateNotificationForCurrentState()
        resetTurnWatchdog()

        followupTimeoutJob?.cancel()
        followupTimeoutJob = scope.launch {
            delay(windowMs.coerceIn(4_000L, 15_000L))
            if (streamingToServer && turnInProgress) {
                try {
                    activeWs?.send(JSONObject().put("type", "stop").toString())
                } catch (_: Exception) {}
                finishTurnOrIdle()
            }
        }
    }

    private suspend fun startDirectTurn(source: String, flushPreRoll: Boolean) {
        enforceBluetoothA2dpSafeMode()
        autoCloseJob?.cancel()
        flushPlayback()

        JuneState.setError(null)
        JuneState.updateOverlay(transcript = "", toolLine = "", replyText = "")
        JuneState.updatePhase(VoicePhase.LISTENING)
        turnInProgress = true
        micNeededForTurn = true
        updateNotificationForCurrentState()

        val connected = ensureWebSocketConnected(2500L)
        if (!connected) {
            JuneState.setError("Could not connect to serpent:8651")
            finishTurnOrIdle()
            return
        }

        val ws = activeWs
        if (ws == null) {
            JuneState.setError("Voice socket unavailable")
            finishTurnOrIdle()
            return
        }

        val startPayload = JSONObject()
            .put("type", "turn_start")
            .put("device_id", DEVICE_ID)
            .put("source", source)
            .put("sample_rate", SAMPLE_RATE_IN)
        ws.send(startPayload.toString())

        if (flushPreRoll) {
            val preBytes = snapshotPreRoll(PRE_ROLL_FLUSH_BYTES)
            if (preBytes.isNotEmpty()) {
                // Burst-flush pre-roll in 4KB chunks so opening words after "Hey June" never clip
                var off = 0
                while (off < preBytes.size) {
                    val end = (off + 4096).coerceAtMost(preBytes.size)
                    ws.send(preBytes.toByteString(off, end - off))
                    off = end
                }
            }
        }

        streamingToServer = true
        resetTurnWatchdog()
        JuneState.recordElection(
            winner = "phone",
            detail = if (source == "push_to_wake") "Push-to-wake (direct WS)" else "Wake word (direct WS)",
            wonByPhone = true
        )
    }

    private fun handleServerJson(raw: String) {
        try {
            val json = JSONObject(raw)
            val mtype = json.optString("type", "")
            if (mtype == "ready" || mtype == "pong") return

            resetTurnWatchdog()
            val transcript = if (json.has("transcript")) json.optString("transcript", "") else null
            val tool = if (json.has("tool")) json.optString("tool", "") else null
            val reply = if (json.has("reply")) json.optString("reply", "") else null
            val phaseStr = json.optString("phase", "")

            JuneState.updateOverlay(
                transcript = transcript?.takeIf { it.isNotEmpty() || phaseStr == "listening" },
                toolLine = tool?.takeIf { it.isNotEmpty() || phaseStr == "listening" || phaseStr == "thinking" },
                replyText = reply?.takeIf { it.isNotEmpty() || phaseStr == "listening" }
            )

            when (phaseStr) {
                "listening" -> {
                    autoCloseJob?.cancel()
                    if (!transcript.isNullOrBlank()) {
                        followupTimeoutJob?.cancel()
                    }
                    JuneState.updatePhase(VoicePhase.LISTENING)
                    updateNotificationForCurrentState()
                }
                "thinking", "tool" -> {
                    autoCloseJob?.cancel()
                    followupTimeoutJob?.cancel()
                    streamingToServer = false
                    JuneState.updatePhase(VoicePhase.THINKING)
                    updateNotificationForCurrentState()
                }
                "speaking" -> {
                    autoCloseJob?.cancel()
                    followupTimeoutJob?.cancel()
                    streamingToServer = false
                    JuneState.updatePhase(VoicePhase.SPEAKING)
                    updateNotificationForCurrentState()
                }
                "followup" -> {
                    val fuMs = json.optLong("followup_ms", 10_000L)
                    pendingFollowupMs = fuMs
                    streamingToServer = false
                    autoCloseJob?.cancel()
                    autoCloseJob = scope.launch {
                        var waited = 0
                        while (playbackPendingChunks > 0 && waited < 600) {
                            delay(25L)
                            waited++
                        }
                        if (pendingFollowupMs > 0L && turnInProgress) {
                            val ms = pendingFollowupMs
                            pendingFollowupMs = 0L
                            beginFollowupWindow(ms)
                        }
                    }
                }
                "done", "idle" -> {
                    streamingToServer = false
                    val fuMs = json.optLong("followup_ms", -1L)
                    autoCloseJob?.cancel()
                    autoCloseJob = scope.launch {
                        // Brief grace window so a trailing "followup" message can supersede closing
                        if (fuMs < 0L) {
                            delay(120L)
                            if (pendingFollowupMs > 0L) return@launch
                        }
                        var waited = 0
                        while (playbackPendingChunks > 0 && waited < 600) {
                            delay(25L)
                            waited++
                        }
                        if (pendingFollowupMs > 0L && turnInProgress) {
                            val ms = pendingFollowupMs
                            pendingFollowupMs = 0L
                            beginFollowupWindow(ms)
                        } else if (fuMs > 0L && turnInProgress) {
                            beginFollowupWindow(fuMs)
                        } else {
                            delay(450L)
                            finishTurnOrIdle()
                        }
                    }
                }
            }
        } catch (_: Exception) {
            if (raw.isNotBlank()) {
                JuneState.updateOverlay(replyText = raw.trim())
            }
        }
    }

    private fun resetTurnWatchdog() {
        turnTimeoutJob?.cancel()
        turnTimeoutJob = scope.launch {
            delay(45_000L)
            if (turnInProgress) {
                cancelActiveTurn()
                finishTurnOrIdle()
            }
        }
    }

    // ---- Health & Mic Capture Loop ----

    private suspend fun healthLoop() {
        while (scope.isActive) {
            val req = Request.Builder().url(ARBITER_HEALTH_URL).get().build()
            val t0 = SystemClock.elapsedRealtime()
            try {
                arbiterHttp.newCall(req).execute().use { resp ->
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
        val chunkBytes = STREAM_CHUNK_SAMPLES * 2
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE_IN,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(chunkBytes * 8)

        val pcmShorts = ShortArray(STREAM_CHUNK_SAMPLES)
        val owwShorts = ShortArray(OWW_FRAME_SAMPLES)
        var owwOffset = 0
        val pcmBytes = ByteArray(chunkBytes)
        var lastRmsEmitMs = 0L
        var wakeHitStreak = 0

        while (scope.isActive) {
            if (!handsFreeEnabled && !micNeededForTurn) {
                delay(80L)
                continue
            }

            val recorder = try {
                AudioRecord(
                    MediaRecorder.AudioSource.MIC, // Built-in mic, NEVER VOICE_COMMUNICATION / SCO
                    SAMPLE_RATE_IN,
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
                delay(1200L)
                continue
            }

            try {
                activeRecorder = recorder
                recorder.startRecording()
                while (scope.isActive && (handsFreeEnabled || micNeededForTurn)) {
                    val read = recorder.read(pcmShorts, 0, STREAM_CHUNK_SAMPLES)
                    if (read <= 0) continue

                    var bi = 0
                    for (i in 0 until read) {
                        val s = pcmShorts[i].toInt()
                        pcmBytes[bi++] = (s and 0xFF).toByte()
                        pcmBytes[bi++] = ((s shr 8) and 0xFF).toByte()
                    }
                    writePreRoll(pcmBytes, bi)

                    if (streamingToServer) {
                        val ws = activeWs
                        if (ws != null && wsOpen) {
                            ws.send(pcmBytes.toByteString(0, bi))
                        }
                    }

                    val rmsDb = computeRmsDb(pcmShorts, read)
                    val nowMs = SystemClock.elapsedRealtime()
                    if (nowMs - lastRmsEmitMs >= 100L) {
                        lastRmsEmitMs = nowMs
                        JuneState.updateRms(rmsDb.toFloat())
                    }

                    // Run local openWakeWord on 80ms frames only when idle & hands-free armed
                    if (handsFreeEnabled && !turnInProgress && !streamingToServer) {
                        var srcPos = 0
                        while (srcPos < read) {
                            val take = (OWW_FRAME_SAMPLES - owwOffset).coerceAtMost(read - srcPos)
                            System.arraycopy(pcmShorts, srcPos, owwShorts, owwOffset, take)
                            owwOffset += take
                            srcPos += take
                            if (owwOffset == OWW_FRAME_SAMPLES) {
                                owwOffset = 0
                                val engine = wakeEngine
                                if (engine != null && engine.loaded) {
                                    val score = engine.predictFrame(owwShorts)
                                    if (rmsDb >= MIN_WAKE_RMS_DB && score >= WAKE_THRESHOLD) {
                                        wakeHitStreak++
                                        if (wakeHitStreak >= WAKE_STREAK_REQUIRED && nowMs - lastWakeMs > WAKE_COOLDOWN_MS) {
                                            lastWakeMs = nowMs
                                            wakeHitStreak = 0
                                            engine.reset()
                                            scope.launch {
                                                raceWakeWordAndStart(
                                                    confidence = score.toDouble(),
                                                    rmsDb = rmsDb
                                                )
                                            }
                                        }
                                    } else {
                                        wakeHitStreak = 0
                                    }
                                }
                            }
                        }
                    } else {
                        owwOffset = 0
                        wakeHitStreak = 0
                    }
                }
            } catch (_: SecurityException) {
                stopSelf()
                return
            } finally {
                if (activeRecorder === recorder) {
                    activeRecorder = null
                }
                try { recorder.stop() } catch (_: Exception) {}
                try { recorder.release() } catch (_: Exception) {}
            }
        }
    }

    @Synchronized
    private fun writePreRoll(src: ByteArray, len: Int) {
        for (i in 0 until len) {
            preRoll[preRollPos] = src[i]
            preRollPos = (preRollPos + 1) % PRE_ROLL_BYTES
        }
        preRollFilled = (preRollFilled + len).coerceAtMost(PRE_ROLL_BYTES)
    }

    @Synchronized
    private fun snapshotPreRoll(maxBytes: Int): ByteArray {
        val count = preRollFilled.coerceAtMost(maxBytes)
        if (count <= 0) return ByteArray(0)
        val out = ByteArray(count)
        var start = (preRollPos - count + PRE_ROLL_BYTES) % PRE_ROLL_BYTES
        val firstPart = (PRE_ROLL_BYTES - start).coerceAtMost(count)
        System.arraycopy(preRoll, start, out, 0, firstPart)
        if (firstPart < count) {
            System.arraycopy(preRoll, 0, out, firstPart, count - firstPart)
        }
        return out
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

    private suspend fun raceWakeWordAndStart(confidence: Double, rmsDb: Double) {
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

        try {
            arbiterHttp.newCall(req).execute().use { resp ->
                val body = resp.body?.string() ?: return
                val json = JSONObject(body)
                val granted = json.optBoolean("grant", false)
                val winner = json.optString("winner", "unknown")
                val dbLabel = "%.0f dB".format(rmsDb)
                val detail = "Wake word, $dbLabel" + if (pm.isInteractive) " (screen on)" else ""
                JuneState.recordElection(
                    winner = if (winner == DEVICE_ID) "phone" else winner,
                    detail = detail,
                    wonByPhone = granted
                )
                if (granted) {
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
                    startDirectTurn(source = "wake_word", flushPreRoll = true)
                } else {
                    JuneState.updateOverlay(toolLine = "$winner won election", replyText = "")
                }
            }
        } catch (e: Exception) {
            JuneState.setError("Hub unreachable: ${e.message ?: "timeout"}")
        }
    }

    private fun updateNotificationForCurrentState() {
        val text = when (JuneState.current().phase) {
            VoicePhase.IDLE -> "Listening locally on built-in mic (A2DP safe)"
            VoicePhase.LISTENING -> "Streaming mic to serpent (direct WS)"
            VoicePhase.THINKING -> "Waiting on June (serpent)"
            VoicePhase.SPEAKING -> "Speaking reply via Juniper (A2DP stereo)"
            VoicePhase.PAUSED -> "Hands-free listening paused. Power hold still works."
        }
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.notify(NOTIF_ID, buildNotification(text, paused = !handsFreeEnabled))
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
