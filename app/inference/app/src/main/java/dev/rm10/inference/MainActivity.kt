package dev.rm10.inference

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import dev.rm10.inference.ui.*

private enum class AppTab(val label: String, val icon: ImageVector) {
    CHAT("Chat", Icons.Default.ChatBubbleOutline),
    ENGINE("Engine", Icons.Default.Memory),
    BENCH("Bench", Icons.Default.Speed),
    STATS("Stats", Icons.Default.Leaderboard)
}

class MainActivity : ComponentActivity() {
    private val vm: InferenceViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            RM10Theme {
                var currentTab by remember { mutableStateOf(AppTab.CHAT) }
                val status by vm.status.collectAsState()
                val telemetry by vm.telemetry.collectAsState()
                val config by vm.config.collectAsState()
                val files by vm.files.collectAsState()
                val isLoading by vm.isLoading.collectAsState()
                val loadBanner by vm.loadBanner.collectAsState()
                val messages by vm.messages.collectAsState()
                val liveGen by vm.liveGen.collectAsState()
                val bench by vm.bench.collectAsState()

                Scaffold(
                    containerColor = RM10Colors.Bg,
                    bottomBar = {
                        NavigationBar(
                            containerColor = RM10Colors.Surface,
                            contentColor = RM10Colors.TextPrimary
                        ) {
                            AppTab.entries.forEach { tab ->
                                NavigationBarItem(
                                    selected = currentTab == tab,
                                    onClick = { currentTab = tab },
                                    icon = { Icon(tab.icon, contentDescription = tab.label) },
                                    label = { Text(tab.label) },
                                    colors = NavigationBarItemDefaults.colors(
                                        selectedIconColor = RM10Colors.Cyan,
                                        selectedTextColor = RM10Colors.Cyan,
                                        indicatorColor = RM10Colors.SurfaceElevated,
                                        unselectedIconColor = RM10Colors.TextSecondary,
                                        unselectedTextColor = RM10Colors.TextSecondary
                                    )
                                )
                            }
                        }
                    }
                ) { innerPadding ->
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(innerPadding)
                    ) {
                        when (currentTab) {
                            AppTab.CHAT -> ChatScreen(
                                status = status,
                                telemetry = telemetry,
                                messages = messages,
                                liveGen = liveGen,
                                isLoading = isLoading,
                                loadBanner = loadBanner,
                                onSend = vm::sendMessage,
                                onStop = vm::stopGeneration,
                                onNewChat = vm::newChat
                            )
                            AppTab.ENGINE -> EngineScreen(
                                status = status,
                                config = config,
                                files = files,
                                isLoading = isLoading,
                                loadBanner = loadBanner,
                                onApplyPreset = vm::applyPreset,
                                onUpdateConfig = vm::updateConfig,
                                onReload = vm::loadEngine,
                                onUnload = vm::unloadEngine,
                                onRescan = { vm.scanModelsAndAutoLoad(autoLoad = false) }
                            )
                            AppTab.BENCH -> BenchmarkScreen(
                                status = status,
                                telemetry = telemetry,
                                bench = bench,
                                onRunSuite = vm::runBenchmark,
                                onStop = vm::stopBenchmark,
                                onShare = { report -> startActivity(vm.buildShareIntent(report)) }
                            )
                            AppTab.STATS -> LeaderboardScreen(
                                telemetry = telemetry,
                                status = status
                            )
                        }
                    }
                }
            }
        }
    }
}
