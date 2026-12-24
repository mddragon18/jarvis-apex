package dev.jarvis.apex

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat

class MainActivity : ComponentActivity() {

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        if (results[Manifest.permission.RECORD_AUDIO] == true && JunePrefs.isHandsFreeEnabled(this)) {
            startWakeService()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        refreshBatteryFlag()
        if (!JunePrefs.isHandsFreeEnabled(this) && !JuneState.current().serviceRunning) {
            JuneState.updatePhase(VoicePhase.PAUSED)
        }
        ensurePermissionsAndStart()

        setContent {
            val ui by JuneState.state.collectAsState()
            var showDetails by remember { mutableStateOf(false) }

            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(JuneColors.Oled)
                    .statusBarsPadding()
                    .navigationBarsPadding()
            ) {
                if (!showDetails) {
                    JuneHomeScreen(
                        ui = ui,
                        onOpenDetails = { showDetails = true },
                        onToggleWake = { togglePause() },
                        onPrimaryButton = { handlePrimaryButton(ui) }
                    )
                } else {
                    JuneDetailsScreen(
                        ui = ui,
                        onBack = { showDetails = false },
                        onRequestBatteryUnrestricted = { openBatteryUnrestricted() }
                    )
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        refreshBatteryFlag()
    }

    private fun refreshBatteryFlag() {
        val pm = getSystemService(POWER_SERVICE) as PowerManager
        JuneState.updateBatteryUnrestricted(pm.isIgnoringBatteryOptimizations(packageName))
    }

    private fun ensurePermissionsAndStart() {
        val needed = mutableListOf<String>()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            needed.add(Manifest.permission.RECORD_AUDIO)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
            != PackageManager.PERMISSION_GRANTED
        ) {
            needed.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        if (needed.isNotEmpty()) {
            permLauncher.launch(needed.toTypedArray())
        } else if (JunePrefs.isHandsFreeEnabled(this)) {
            startWakeService()
        }
    }

    private fun startWakeService() {
        ContextCompat.startForegroundService(
            this,
            Intent(this, JarvisWakeService::class.java)
                .setAction(JarvisWakeService.ACTION_RESUME)
        )
    }

    private fun togglePause() {
        if (JunePrefs.isHandsFreeEnabled(this)) {
            JunePrefs.setHandsFreeEnabled(this, false)
            if (JuneState.current().serviceRunning) {
                startService(
                    Intent(this, JarvisWakeService::class.java)
                        .setAction(JarvisWakeService.ACTION_PAUSE)
                )
            } else {
                JuneState.updatePhase(VoicePhase.PAUSED)
                JuneState.updateRms(-90f)
            }
        } else {
            JunePrefs.setHandsFreeEnabled(this, true)
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED
            ) {
                permLauncher.launch(arrayOf(Manifest.permission.RECORD_AUDIO))
            } else {
                startWakeService()
            }
        }
    }

    private fun handlePrimaryButton(ui: JuneUiState) {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            permLauncher.launch(arrayOf(Manifest.permission.RECORD_AUDIO))
            return
        }
        when (ui.phase) {
            VoicePhase.LISTENING, VoicePhase.THINKING, VoicePhase.SPEAKING -> {
                if (ui.serviceRunning) {
                    startService(
                        Intent(this, JarvisWakeService::class.java)
                            .setAction(JarvisWakeService.ACTION_STOP_SESSION)
                    )
                }
            }
            VoicePhase.PAUSED, VoicePhase.IDLE -> {
                val wakeIntent = Intent(this, JarvisWakeService::class.java)
                    .setAction(JarvisWakeService.ACTION_FORCE_WAKE)
                if (ui.serviceRunning) {
                    startService(wakeIntent)
                } else {
                    ContextCompat.startForegroundService(this, wakeIntent)
                }
            }
        }
    }

    @SuppressLint("BatteryLife")
    private fun openBatteryUnrestricted() {
        val pm = getSystemService(POWER_SERVICE) as PowerManager
        if (!pm.isIgnoringBatteryOptimizations(packageName)) {
            val intent = Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS)
                .setData(Uri.parse("package:$packageName"))
            try {
                startActivity(intent)
            } catch (_: Exception) {
                startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
            }
        }
    }
}

@Composable
private fun JuneHomeScreen(
    ui: JuneUiState,
    onOpenDetails: () -> Unit,
    onToggleWake: () -> Unit,
    onPrimaryButton: () -> Unit
) {
    val active = ui.phase == VoicePhase.LISTENING ||
        ui.phase == VoicePhase.THINKING ||
        ui.phase == VoicePhase.SPEAKING
    val armed = ui.serviceRunning && ui.phase != VoicePhase.PAUSED

    val statusText = when {
        !ui.serviceRunning -> "Stopped"
        ui.phase == VoicePhase.PAUSED -> "Paused"
        ui.phase == VoicePhase.LISTENING -> "Listening"
        ui.phase == VoicePhase.THINKING -> "Thinking"
        ui.phase == VoicePhase.SPEAKING -> "Speaking"
        !ui.hubOnline -> "Offline"
        else -> "Ready"
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = 24.dp, vertical = 20.dp)
    ) {
        // Header — zero pills, zero "text · text"
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.Top
        ) {
            Column {
                Text(
                    text = "June",
                    color = JuneColors.InkPrimary,
                    fontSize = 32.sp,
                    fontWeight = FontWeight.SemiBold,
                    letterSpacing = (-0.6).sp
                )
                Spacer(Modifier.height(2.dp))
                Text(
                    text = statusText,
                    color = if (active) JuneColors.SignalRed else JuneColors.InkMuted,
                    fontSize = 15.sp
                )
            }

            Text(
                text = "Details",
                color = JuneColors.InkMuted,
                fontSize = 15.sp,
                modifier = Modifier
                    .clickable(onClick = onOpenDetails)
                    .padding(vertical = 8.dp, horizontal = 4.dp)
            )
        }

        // Open typography live transcript & reply area
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(vertical = 28.dp),
            verticalArrangement = Arrangement.Center
        ) {
            val mainLine = when {
                ui.lastError != null -> ui.lastError
                ui.transcript.isNotBlank() -> ui.transcript
                ui.phase == VoicePhase.LISTENING -> "Listening..."
                ui.phase == VoicePhase.THINKING -> "Thinking..."
                ui.phase == VoicePhase.SPEAKING -> "Speaking..."
                else -> "Hold your earbuds or tap Talk below."
            }
            Text(
                text = mainLine,
                color = when {
                    ui.lastError != null -> JuneColors.SignalRed
                    ui.transcript.isNotBlank() || active -> JuneColors.InkPrimary
                    else -> JuneColors.InkMuted
                },
                fontSize = 22.sp,
                lineHeight = 29.sp,
                fontWeight = FontWeight.Medium
            )

            if (ui.replyText.isNotBlank()) {
                Spacer(Modifier.height(18.dp))
                Text(
                    text = ui.replyText,
                    color = Color(0xFFA6A6A2),
                    fontSize = 17.sp,
                    lineHeight = 24.sp
                )
            }
        }

        // Hands-free wake toggle row
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(bottom = 18.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "Hands-free wake",
                color = JuneColors.InkPrimary,
                fontSize = 16.sp
            )
            Switch(
                checked = armed,
                onCheckedChange = { onToggleWake() },
                colors = SwitchDefaults.colors(
                    checkedThumbColor = Color.White,
                    checkedTrackColor = JuneColors.SignalRed,
                    uncheckedThumbColor = JuneColors.InkMuted,
                    uncheckedTrackColor = JuneColors.SurfaceRaised,
                    uncheckedBorderColor = JuneColors.Hairline
                )
            )
        }

        // Clean full-width bottom button
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(56.dp)
                .clip(RoundedCornerShape(16.dp))
                .background(if (active) JuneColors.SignalRed else JuneColors.InkPrimary)
                .clickable(onClick = onPrimaryButton),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = if (active) "Stop" else "Talk",
                color = if (active) Color.White else Color(0xFF0C0C0B),
                fontSize = 17.sp,
                fontWeight = FontWeight.SemiBold
            )
        }
    }
}

@Composable
private fun JuneDetailsScreen(
    ui: JuneUiState,
    onBack: () -> Unit,
    onRequestBatteryUnrestricted: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 24.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(20.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "Details",
                color = JuneColors.InkPrimary,
                fontSize = 28.sp,
                fontWeight = FontWeight.SemiBold
            )
            Text(
                text = "Done",
                color = JuneColors.InkPrimary,
                fontSize = 15.sp,
                modifier = Modifier
                    .clickable(onClick = onBack)
                    .padding(vertical = 8.dp, horizontal = 4.dp)
            )
        }

        DetailRow("Hub", if (ui.hubOnline) "Connected" else "Offline")
        if (ui.hubLatencyMs != null) {
            DetailRow("Latency", "${ui.hubLatencyMs} ms")
        }
        DetailRow("Audio output", ui.audioOutputName)
        DetailRow("Wake model", ui.wakeModelName)

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable(onClick = onRequestBatteryUnrestricted)
                .padding(vertical = 4.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Battery", color = JuneColors.InkMuted, fontSize = 15.sp)
            Text(
                text = if (ui.batteryUnrestricted) "Unrestricted" else "Tap to allow",
                color = if (ui.batteryUnrestricted) JuneColors.InkPrimary else JuneColors.SignalRed,
                fontSize = 15.sp
            )
        }

        if (ui.elections.isNotEmpty()) {
            Spacer(Modifier.height(8.dp))
            Text(
                text = "Recent wakes",
                color = JuneColors.InkMuted,
                fontSize = 14.sp
            )
            ui.elections.forEach { rec ->
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(rec.winner, color = JuneColors.InkPrimary, fontSize = 15.sp)
                        Text(rec.timeLabel, color = JuneColors.InkMuted, fontSize = 14.sp)
                    }
                    Text(rec.detail, color = JuneColors.InkMuted, fontSize = 13.sp)
                }
            }
        }
    }
}

@Composable
private fun DetailRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(text = label, color = JuneColors.InkMuted, fontSize = 15.sp)
        Text(text = value, color = JuneColors.InkPrimary, fontSize = 15.sp)
    }
}
