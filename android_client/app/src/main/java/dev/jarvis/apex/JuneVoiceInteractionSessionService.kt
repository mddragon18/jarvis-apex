package dev.jarvis.apex

import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.service.voice.VoiceInteractionSession
import android.service.voice.VoiceInteractionSessionService
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class JuneVoiceInteractionSessionService : VoiceInteractionSessionService() {
    override fun onNewSession(args: Bundle?): VoiceInteractionSession {
        return JuneVoiceInteractionSession(this)
    }
}

/**
 * True floating system overlay rendered directly inside VoiceInteractionSession.
 * Never opens MainActivity — current app stays right behind it.
 */
private class JuneVoiceInteractionSession(
    private val appContext: Context
) : VoiceInteractionSession(appContext) {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var stateJob: Job? = null
    private var autoHideJob: Job? = null
    private var sawActiveTurn = false

    private var levelBar: View? = null
    private var transcriptView: TextView? = null
    private var replyView: TextView? = null

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            v.toFloat(),
            appContext.resources.displayMetrics
        ).toInt()

    override fun onCreateContentView(): View {
        val root = FrameLayout(appContext).apply {
            layoutParams = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
            setBackgroundColor(Color.argb(96, 0, 0, 0))
            setOnClickListener { hide() }
        }

        val sheetBg = GradientDrawable().apply {
            setColor(Color.parseColor("#141414"))
            val r = dp(24).toFloat()
            cornerRadii = floatArrayOf(r, r, r, r, 0f, 0f, 0f, 0f)
        }

        val sheet = LinearLayout(appContext).apply {
            orientation = LinearLayout.VERTICAL
            background = sheetBg
            isClickable = true
            isFocusable = true
            setPadding(dp(24), dp(16), dp(24), dp(22))
            layoutParams = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM
            )
        }

        ViewCompat.setOnApplyWindowInsetsListener(sheet) { v, insets ->
            val nav = insets.getInsets(WindowInsetsCompat.Type.navigationBars()).bottom
            v.setPadding(dp(24), dp(16), dp(24), dp(22) + nav)
            insets
        }

        // Thin 3dp horizontal voice-level bar (no pills)
        val barTrack = FrameLayout(appContext).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(3)
            ).apply { bottomMargin = dp(18) }
        }
        val bar = View(appContext).apply {
            setBackgroundColor(Color.parseColor("#D71921"))
            layoutParams = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                dp(3),
                Gravity.START
            )
            pivotX = 0f
            scaleX = 0.25f
        }
        barTrack.addView(bar)
        levelBar = bar

        val transcript = TextView(appContext).apply {
            text = "Listening..."
            setTextColor(Color.parseColor("#F2F2EE"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
            setLineSpacing(0f, 1.25f)
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            )
        }
        transcriptView = transcript

        val reply = TextView(appContext).apply {
            visibility = View.GONE
            setTextColor(Color.parseColor("#C8C8C4"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            setLineSpacing(0f, 1.3f)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(12) }
        }
        replyView = reply

        val actions = LinearLayout(appContext).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(20) }
        }

        val stopBtn = TextView(appContext).apply {
            text = "Stop"
            setTextColor(Color.parseColor("#D71921"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setPadding(0, dp(8), dp(24), dp(8))
            setOnClickListener {
                if (JuneState.current().serviceRunning) {
                    appContext.startService(
                        Intent(appContext, JarvisWakeService::class.java)
                            .setAction(JarvisWakeService.ACTION_STOP_SESSION)
                    )
                }
                hide()
            }
        }

        val spacer = View(appContext).apply {
            layoutParams = LinearLayout.LayoutParams(0, 1, 1f)
        }

        val closeBtn = TextView(appContext).apply {
            text = "Close"
            setTextColor(Color.parseColor("#8A8A86"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            setPadding(dp(24), dp(8), 0, dp(8))
            setOnClickListener { hide() }
        }

        actions.addView(stopBtn)
        actions.addView(spacer)
        actions.addView(closeBtn)

        sheet.addView(barTrack)
        sheet.addView(transcript)
        sheet.addView(reply)
        sheet.addView(actions)
        root.addView(sheet)
        return root
    }

    override fun onShow(args: Bundle?, showFlags: Int) {
        super.onShow(args, showFlags)
        sawActiveTurn = false
        autoHideJob?.cancel()

        val fromWakeWord = args?.getBoolean(JuneVoiceInteractionService.EXTRA_FROM_WAKE_WORD, false) == true
        if (!fromWakeWord) {
            // Start foreground service if needed and immediately claim wake arbiter
            val wakeIntent = Intent(appContext, JarvisWakeService::class.java)
                .setAction(JarvisWakeService.ACTION_FORCE_WAKE)
            try {
                if (JuneState.current().serviceRunning) {
                    appContext.startService(wakeIntent)
                } else {
                    ContextCompat.startForegroundService(appContext, wakeIntent)
                }
            } catch (_: Exception) {}
        }

        stateJob?.cancel()
        stateJob = scope.launch {
            JuneState.state.collect { ui ->
                render(ui)
            }
        }
    }

    private fun render(ui: JuneUiState) {
        val barColor = when (ui.phase) {
            VoicePhase.SPEAKING -> Color.parseColor("#34D399")
            VoicePhase.THINKING -> Color.parseColor("#F2F2EE")
            VoicePhase.PAUSED -> Color.parseColor("#5C5C58")
            else -> Color.parseColor("#D71921")
        }
        val normLevel = ((ui.rmsDb + 58f) / 48f).coerceIn(0.18f, 1f)
        levelBar?.setBackgroundColor(barColor)
        levelBar?.animate()?.scaleX(
            if (ui.phase == VoicePhase.THINKING) 0.55f else normLevel
        )?.setDuration(110)?.start()

        val primaryText = when {
            ui.lastError != null -> ui.lastError
            ui.phase == VoicePhase.THINKING && ui.toolLine.isNotBlank() && ui.transcript.isNotBlank() ->
                "${ui.transcript}\n${ui.toolLine}..."
            ui.transcript.isNotBlank() -> ui.transcript
            ui.phase == VoicePhase.THINKING && ui.toolLine.isNotBlank() -> "${ui.toolLine}..."
            ui.phase == VoicePhase.THINKING -> "Thinking..."
            ui.phase == VoicePhase.SPEAKING -> "Speaking..."
            else -> "Listening..."
        }
        transcriptView?.text = primaryText

        if (ui.replyText.isNotBlank()) {
            replyView?.text = ui.replyText
            replyView?.visibility = View.VISIBLE
        } else {
            replyView?.visibility = View.GONE
        }

        if (ui.phase == VoicePhase.LISTENING || ui.phase == VoicePhase.THINKING || ui.phase == VoicePhase.SPEAKING) {
            sawActiveTurn = true
            autoHideJob?.cancel()
        } else if (sawActiveTurn && ui.phase == VoicePhase.IDLE) {
            autoHideJob?.cancel()
            autoHideJob = scope.launch {
                delay(1800L)
                hide()
            }
        }
    }

    override fun onHide() {
        autoHideJob?.cancel()
        stateJob?.cancel()
        super.onHide()
    }

    override fun onDestroy() {
        autoHideJob?.cancel()
        stateJob?.cancel()
        scope.cancel()
        super.onDestroy()
    }
}
