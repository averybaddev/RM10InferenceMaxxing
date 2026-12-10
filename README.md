# RM10InferenceMaxxing

On-device LLM benchmarking plus a custom inference engine for the RedMagic 10 Pro (Snapdragon 8 Elite) only. See [PLAN.md](PLAN.md).

## Step 0 (groundwork)

```bash
tools/setup_pc.sh            # one-time: SDK, NDK, adb, ninja (you accept the licences)
tools/build_native.sh        # cross-compile native/ into build/android
tools/build_benchhost.sh && tools/adb/install_benchhost.sh   # bench host app (once)
tools/adb/npu_check.sh       # NPU / unsigned PD access check
tools/adb/step0.sh cleared   # background apps cleared, fan at max
tools/adb/step0.sh pocketpal_open   # same, with PocketPal open
```

Results go to `results/device_facts.json`, and the raw output goes to `results/raw/` (gitignored).

| Probe | What it measures |
|---|---|
| `native/micro/devinfo.sh` | props, CPU clusters/caches/features, memory, zram, GPU, thermal, NPU device nodes and libs |
| `native/micro/membw.c` | CPU read/write/copy GB/s at 1/2/6/8 pinned threads, plus a cache-size sweep on a prime core |
| `native/micro/clbw.c` | Adreno OpenCL read/write/copy GB/s (vendor libOpenCL loaded with dlopen) |
| `native/micro/memprobe.c` | allocates and touches memory until near the limit, logging every step (it sets its own OOM score so it dies first) |

### Bench host app (`app/benchhost`)

This is a pure-native APK (C, NativeActivity, no Gradle or JDK compiler needed). It is marked as a game, so RedMagic's game space can apply performance mode and fan settings while the adb benchmarks run.

- It keeps the screen on.
- It logs thermal status, 10-second thermal headroom, battery and free memory to logcat (tag `RM10`) once a second.
- `step0.sh` checks that it is in the foreground and saves its log with each run.
- The screen colour shows thermal status (green, amber, red), and the white bar shows the remaining headroom.
