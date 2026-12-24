package dev.jarvis.apex

import android.content.Intent
import android.os.Build
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService
import androidx.core.content.ContextCompat

/**
 * Nothing OS Quick Settings Tile for June.
 * Active = Hands-free wake ON (local openWakeWord), Inactive = OFF (0% mic, no green dot).
 */
class JuneTileService : TileService() {

    override fun onStartListening() {
        super.onStartListening()
        syncTile()
    }

    override fun onClick() {
        super.onClick()
        val nextEnabled = !JunePrefs.isHandsFreeEnabled(this)
        JunePrefs.setHandsFreeEnabled(this, nextEnabled)
        if (nextEnabled) {
            ContextCompat.startForegroundService(
                this,
                Intent(this, JarvisWakeService::class.java)
                    .setAction(JarvisWakeService.ACTION_RESUME)
            )
        } else {
            val stopIntent = Intent(this, JarvisWakeService::class.java)
                .setAction(JarvisWakeService.ACTION_PAUSE)
            if (JuneState.current().serviceRunning) {
                startService(stopIntent)
            } else {
                JuneState.updatePhase(VoicePhase.PAUSED)
            }
        }
        syncTile()
    }

    private fun syncTile() {
        val tile = qsTile ?: return
        val enabled = JunePrefs.isHandsFreeEnabled(this)
        val cur = JuneState.current()
        tile.label = "June"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            tile.subtitle = when {
                !enabled -> "Off"
                cur.phase == VoicePhase.LISTENING -> "Listening"
                cur.phase == VoicePhase.THINKING -> "Thinking"
                cur.phase == VoicePhase.SPEAKING -> "Speaking"
                else -> "Armed"
            }
        }
        tile.state = if (enabled) Tile.STATE_ACTIVE else Tile.STATE_INACTIVE
        tile.updateTile()
    }
}
