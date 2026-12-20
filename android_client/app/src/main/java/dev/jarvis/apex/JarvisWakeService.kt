package dev.jarvis.apex

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import io.livekit.android.LiveKit
import io.livekit.android.room.Room
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.util.concurrent.TimeUnit
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * Jarvis Apex Android Foreground Service.
 *
 * Strictly uses MediaRecorder.AudioSource.MIC + AudioManager.MODE_NORMAL so connected
 * Bluetooth earbuds remain locked in crisp stereo A2DP (never degraded to 16kHz HFP/SCO).
 * Maintains a 2-second 16kHz PCM pre-roll ring buffer and races serpent's 100ms Wake Arbiter
 * at http://100.114.72.57:8650/wake-claim before connecting to wss://serpent.peacock-skink.ts.net:7443.
 */
class JarvisWakeService : Service() {

    companion object {
        const val CHANNEL_ID = "jarvis_apex_wake"
        const val NOTIF_ID = 8650
        const val ARBITER_URL = "http://100.114.72.57:8650/wake-claim"
        const val LIVEKIT_WSS_URL = "wss://serpent.peacock-skink.ts.net:7443"
        const val DEVICE_ID = "nothing-phone-4a-pro"
        const val SAMPLE_RATE = 16000
        const val PRE_ROLL_BYTES = SAMPLE_RATE * 2 * 2 // 2.0s mono 16-bit PCM
        const val ACTION_FORCE_WAKE = "dev.jarvis.apex.FORCE_WAKE"
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val http = OkHttpClient.Builder()
        .connectTimeout(2, TimeUnit.SECONDS)
        .readTimeout(2, TimeUnit.SECONDS)
        .build()

    private val preRoll = ByteArray(PRE_ROLL_BYTES)
    private var preRollPos = 0
    private var activeRoom: Room? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createChannel()
        val notif = buildNotification("Listening locally (A2DP safe, 0 kbps idle)")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } else {
            startForeground(NOTIF_ID, notif)
        }
        enforceBluetoothA2dpSafeMode()
        scope.launch { captureLoop() }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_FORCE_WAKE) {
            scope.launch { raceWakeClaim(confidence = 0.99, rmsDb = -14.0) }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        activeRoom?.disconnect()
        scope.cancel()
        super.onDestroy()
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

    private fun captureLoop() {
        val frameBytes = 1280 * 2 // 80ms @ 16kHz int16
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(frameBytes * 4)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC, // Built-in mic, NEVER VOICE_COMMUNICATION / SCO
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf
        )
        val buf = ByteArray(frameBytes)
        try {
            recorder.startRecording()
            while (scope.isActive) {
                val read = recorder.read(buf, 0, frameBytes)
                if (read > 0) {
                    writePreRoll(buf, read)
                }
            }
        } catch (_: SecurityException) {
            stopSelf()
        } finally {
            try {
                recorder.stop()
                recorder.release()
            } catch (_: Exception) {}
        }
    }

    @Synchronized
    private fun writePreRoll(src: ByteArray, len: Int) {
        for (i in 0 until len) {
            preRoll[preRollPos] = src[i]
            preRollPos = (preRollPos + 1) % PRE_ROLL_BYTES
        }
    }

    private fun computeRmsDb(pcm: ByteArray, len: Int): Double {
        var sum = 0.0
        var count = 0
        var i = 0
        while (i + 1 < len) {
            val s = ((pcm[i + 1].toInt() shl 8) or (pcm[i].toInt() and 0xFF)).toShort()
            val f = s / 32768.0
            sum += f * f
            count++
            i += 2
        }
        val rms = sqrt(sum / count.coerceAtLeast(1))
        return if (rms < 1e-6) -90.0 else (20.0 * log10(rms)).coerceAtLeast(-90.0)
    }

    private suspend fun raceWakeClaim(confidence: Double, rmsDb: Double) {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val payload = JSONObject()
            .put("device_id", DEVICE_ID)
            .put("confidence", confidence)
            .put("rms_db", rmsDb)
            .put("screen_active", pm.isInteractive)
            .put("ts_ms", System.currentTimeMillis())

        val req = Request.Builder()
            .url(ARBITER_URL)
            .post(payload.toString().toRequestBody("application/json".toMediaType()))
            .build()

        try {
            http.newCall(req).execute().use { resp ->
                val body = resp.body?.string() ?: return
                val json = JSONObject(body)
                if (json.optBoolean("grant", false)) {
                    val token = json.optString("token", "")
                    val url = json.optString("livekit_url", LIVEKIT_WSS_URL)
                    if (token.isNotEmpty()) {
                        connectLiveKit(url, token)
                    }
                }
            }
        } catch (_: Exception) {
        }
    }

    private suspend fun connectLiveKit(url: String, token: String) {
        enforceBluetoothA2dpSafeMode()
        val room = LiveKit.create(applicationContext)
        activeRoom?.disconnect()
        activeRoom = room
        room.connect(url, token)
        room.localParticipant.setMicrophoneEnabled(true)
    }

    private fun createChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "Jarvis Apex Wake", NotificationManager.IMPORTANCE_LOW)
        )
    }

    private fun buildNotification(text: String): Notification =
        NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Jarvis Apex")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .build()
}
