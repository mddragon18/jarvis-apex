package dev.jarvis.apex

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 96, 48, 48)
        }
        val title = TextView(this).apply {
            text = "Jarvis Apex — Android Edge Client\nArbiter: http://100.114.72.57:8650\nLiveKit: wss://serpent.peacock-skink.ts.net:7443"
            textSize = 15f
        }
        val startBtn = Button(this).apply {
            text = "Start Always-On Wake Service (A2DP Safe)"
            setOnClickListener {
                ensureMicPermission()
                ContextCompat.startForegroundService(
                    this@MainActivity,
                    Intent(this@MainActivity, JarvisWakeService::class.java)
                )
            }
        }
        val wakeBtn = Button(this).apply {
            text = "Push-to-Wake (Claim Arbiter)"
            setOnClickListener {
                startService(
                    Intent(this@MainActivity, JarvisWakeService::class.java)
                        .setAction(JarvisWakeService.ACTION_FORCE_WAKE)
                )
            }
        }

        layout.addView(title)
        layout.addView(startBtn)
        layout.addView(wakeBtn)
        setContentView(layout)
        ensureMicPermission()
    }

    private fun ensureMicPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), 101)
        }
    }
}
