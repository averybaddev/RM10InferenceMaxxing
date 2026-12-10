#!/usr/bin/env bash
# Repeatable NPU-access check: QNN validator with QAIRT's unsigned v79 skels.
# QAIRT_ROOT defaults to ~/qairt/qairt/2.50.0.260828.
set -euo pipefail; source "$(dirname "$0")/common.sh"
Q=${QAIRT_ROOT:-$HOME/qairt/qairt/2.50.0.260828}; D=$DEV_DIR/qnn
adb shell mkdir -p $D/dsp_unsigned >/dev/null
adb push $Q/bin/aarch64-android/qnn-platform-validator $Q/lib/aarch64-android/{libQnnHtp.so,libQnnHtpV79Stub.so,libQnnHtpV79CalculatorStub.so,libQnnHtpPrepare.so,libQnnSystem.so} $D/ >/dev/null
adb push $Q/lib/hexagon-v79/unsigned/. $D/dsp_unsigned/ >/dev/null
adb shell "cd $D && chmod 755 qnn-platform-validator && LD_LIBRARY_PATH=$D ADSP_LIBRARY_PATH='$D/dsp_unsigned;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/vendor/dsp' ./qnn-platform-validator --backend dsp --coreVersion --testBackend --targetPath $D/out" | grep -E 'Core Version|Unit Test|Overall'
