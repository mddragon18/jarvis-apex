package dev.jarvis.apex

import android.content.Context

object JunePrefs {
    private const val PREFS_NAME = "june_prefs"
    private const val KEY_HANDS_FREE = "hands_free_enabled"

    fun isHandsFreeEnabled(context: Context): Boolean {
        return context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .getBoolean(KEY_HANDS_FREE, false)
    }

    fun setHandsFreeEnabled(context: Context, enabled: Boolean) {
        context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putBoolean(KEY_HANDS_FREE, enabled)
            .apply()
    }
}
