package dev.rm10.inference

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalFocusManager
import dev.rm10.inference.ui.*
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    private val vm: InferenceViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val themeId by vm.theme.collectAsState()
            val palette = paletteById(themeId)
            LaunchedEffect(palette) {
                val clear = Color.Transparent.toArgb()
                val bars = if (palette.light) SystemBarStyle.light(clear, clear) else SystemBarStyle.dark(clear)
                enableEdgeToEdge(bars, bars)
            }
            RM10Theme(palette) { App() }
        }
    }

    @Composable
    private fun App() {
        var screen by rememberSaveable { mutableStateOf(Screen.CHAT) }
        val drawer = rememberDrawerState(DrawerValue.Closed)
        val scope = rememberCoroutineScope()
        val focus = LocalFocusManager.current
        val menu: () -> Unit = { focus.clearFocus(); scope.launch { drawer.open() } }
        fun go(to: Screen) { screen = to; scope.launch { drawer.close() } }

        BackHandler(screen != Screen.CHAT) { screen = Screen.CHAT }
        BackHandler(drawer.isOpen) { scope.launch { drawer.close() } }

        ModalNavigationDrawer(
            drawerState = drawer,
            scrimColor = Color.Black.copy(alpha = 0.55f),
            drawerContent = {
                val visible by remember { derivedStateOf { drawer.isOpen || drawer.isAnimationRunning || drawer.targetValue == DrawerValue.Open } }
                DrawerContent(vm, visible, screen, ::go) { vm.newChat(); go(Screen.CHAT) }
            }
        ) {
            Box(Modifier.fillMaxSize().background(Ui.c.bg).windowInsetsPadding(WindowInsets.safeDrawing)) {
                when (screen) {
                    Screen.CHAT -> ChatScreen(vm, menu) { screen = Screen.ENGINE }
                    Screen.ENGINE -> EngineScreen(vm, menu)
                    Screen.BENCH -> BenchmarkScreen(vm, { startActivity(vm.buildShareIntent(it)) }, menu)
                    Screen.BOARD -> LeaderboardScreen(menu)
                }
            }
        }
    }
}
