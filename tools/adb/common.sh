# Sourced by the adb helpers.
export PATH="${ANDROID_HOME:-$HOME/Android/Sdk}/platform-tools:$PATH"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DEV_DIR=/data/local/tmp/rm10
adb get-state >/dev/null 2>&1 || { echo "No phone: check 'adb devices'" >&2; exit 1; }
