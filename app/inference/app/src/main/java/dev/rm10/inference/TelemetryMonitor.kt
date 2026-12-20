package dev.rm10.inference

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File
import kotlin.math.abs

data class DeviceTelemetry(
    val batteryPct: Int = 0,
    val batteryTempC: Float = 0f,
    val powerWatts: Float = 0f,
    val isCharging: Boolean = false,
    val thermalStatusLabel: String = "Nominal",
    val thermalStatusCode: Int = 0,
    val thermalHeadroom: Float = 0f,
    val freeRamMb: Long = 0,
    val totalRamMb: Long = 0,
    val appPssMb: Long = 0,
    val perfClusterMhz: Int = -1,
    val primeClusterMhz: Int = -1
)

class TelemetryMonitor(private val context: Context) {
    private val _state = MutableStateFlow(DeviceTelemetry())
    val state: StateFlow<DeviceTelemetry> = _state.asStateFlow()

    fun start(scope: CoroutineScope) {
        scope.launch(Dispatchers.IO) {
            val bm = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
            val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val memInfo = ActivityManager.MemoryInfo()

            while (isActive) {
                try {
                    val intent = context.registerReceiver(
                        null,
                        IntentFilter(Intent.ACTION_BATTERY_CHANGED)
                    )
                    val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
                    val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
                    val pct = if (level >= 0 && scale > 0) (level * 100) / scale else 0
                    val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
                    val tempC = tempTenths / 10f
                    val voltageMv = intent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0) ?: 0
                    val status = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
                    val charging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
                        status == BatteryManager.BATTERY_STATUS_FULL

                    // Qualcomm Android BatteryManager.BATTERY_PROPERTY_CURRENT_NOW is always in uA.
                    val rawCurrent = bm.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                    val currentAmps = abs(rawCurrent) / 1_000_000f
                    val voltageV = if (voltageMv > 100_000) voltageMv / 1_000_000f else voltageMv / 1_000f
                    val watts = voltageV * currentAmps

                    val thCode = pm.currentThermalStatus
                    val thLabel = when (thCode) {
                        PowerManager.THERMAL_STATUS_NONE -> "Nominal"
                        PowerManager.THERMAL_STATUS_LIGHT -> "Light"
                        PowerManager.THERMAL_STATUS_MODERATE -> "Moderate"
                        PowerManager.THERMAL_STATUS_SEVERE -> "Severe"
                        PowerManager.THERMAL_STATUS_CRITICAL -> "Critical"
                        PowerManager.THERMAL_STATUS_EMERGENCY -> "Emergency"
                        else -> "Status $thCode"
                    }
                    val headroom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                        runCatching { pm.getThermalHeadroom(10) }.getOrDefault(0f)
                    } else 0f

                    am.getMemoryInfo(memInfo)
                    val freeMb = memInfo.availMem / (1024L * 1024L)
                    val totalMb = memInfo.totalMem / (1024L * 1024L)
                    val pssMb = readSelfPssMb()
                    val perfMhz = readCpuMhz(0)
                    val primeMhz = readCpuMhz(6)

                    _state.value = DeviceTelemetry(
                        batteryPct = pct,
                        batteryTempC = tempC,
                        powerWatts = watts,
                        isCharging = charging,
                        thermalStatusLabel = thLabel,
                        thermalStatusCode = thCode,
                        thermalHeadroom = if (headroom.isNaN()) 0f else headroom,
                        freeRamMb = freeMb,
                        totalRamMb = totalMb,
                        appPssMb = pssMb,
                        perfClusterMhz = perfMhz,
                        primeClusterMhz = primeMhz
                    )
                } catch (_: Throwable) {
                }
                delay(1000L)
            }
        }
    }

    private fun readSelfPssMb(): Long {
        // Use O(1) /proc/self/status VmRSS instead of smaps_rollup to avoid kernel mmap_lock
        // page-table walks over the 2.4 GB mmap'd model during active inference!
        return try {
            val f = File("/proc/self/status")
            if (!f.canRead()) return 0L
            f.useLines { lines ->
                val rssLine = lines.firstOrNull { it.startsWith("VmRSS:") } ?: return@useLines 0L
                val kb = rssLine.removePrefix("VmRSS:").trim().split(Regex("\\s+")).firstOrNull()?.toLongOrNull() ?: 0L
                kb / 1024L
            }
        } catch (_: Throwable) {
            0L
        }
    }

    private fun readCpuMhz(cpu: Int): Int {
        return try {
            val f = File("/sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_cur_freq")
            if (!f.canRead()) return -1
            val khz = f.readText().trim().toIntOrNull() ?: return -1
            khz / 1000
        } catch (_: Throwable) {
            -1
        }
    }
}
