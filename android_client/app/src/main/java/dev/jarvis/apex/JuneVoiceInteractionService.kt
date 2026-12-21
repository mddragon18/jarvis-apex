package dev.jarvis.apex

import android.os.Bundle
import android.service.voice.VoiceInteractionService
import android.service.voice.VoiceInteractionSession

/**
 * System Default Digital Assistant hook so Power-button long-press,
 * CMF Buds 2 Plus pinch-and-hold, and hands-free "Hey June" wakes
 * pop up the floating bottom sheet over any app without opening MainActivity.
 */
class JuneVoiceInteractionService : VoiceInteractionService() {

    companion object {
        const val EXTRA_FROM_WAKE_WORD = "from_wake_word"

        @Volatile
        var instance: JuneVoiceInteractionService? = null
            private set

        fun showOverlayForWakeWord(): Boolean {
            val svc = instance ?: return false
            return try {
                val args = Bundle().apply { putBoolean(EXTRA_FROM_WAKE_WORD, true) }
                svc.showSession(args, VoiceInteractionSession.SHOW_WITH_ASSIST)
                true
            } catch (_: Exception) {
                false
            }
        }
    }

    override fun onReady() {
        super.onReady()
        instance = this
    }

    override fun onShutdown() {
        if (instance === this) {
            instance = null
        }
        super.onShutdown()
    }
}
