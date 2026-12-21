package dev.jarvis.apex

import android.content.Intent
import android.os.Build
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService
import androidx.core.content.ContextCompat

/**
 * Nothing OS Quick Settings Tile for June.
 * Active = Armed / Listening (Nothing OS highlighted state), Inactive = Paused.
 */
class JuneTileService : TileService() {

    override fun onStartListening() {
        super.onStartListening()
        syncTile()
    }

    override fun onClick() {
        super.onClick()
        val state = JuneState.current()
        if (!state.serviceRunning) {
            ContextCompat.startForegroundService(
                this,
                Intent(this, JarvisWakeService::class.java)
            )
        } else {
            startService(
                Intent(this, JarvisWakeService::class.java)
                    .setAction(JarvisWakeService.ACTION_TOGGLE_PAUSE)
            )
        }
        syncTile()
    }

    private fun syncTile() {
        val tile = qsTile ?: return
        val cur = JuneState.current()
        val armed = cur.serviceRunning && cur.phase != VoicePhase.PAUSED
        tile.label = "June"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            tile.subtitle = when {
                !cur.serviceRunning -> "Stopped"
                cur.phase == VoicePhase.PAUSED -> "Paused"
                cur.phase == VoicePhase.LISTENING -> "Listening"
                cur.phase == VoicePhase.THINKING -> "Thinking"
                cur.phase == VoicePhase.SPEAKING -> "Speaking"
                else -> "Armed"
            }
        }
        tile.state = if (armed) Tile.STATE_ACTIVE else Tile.STATE_INACTIVE
        tile.updateTile()
    }
}
