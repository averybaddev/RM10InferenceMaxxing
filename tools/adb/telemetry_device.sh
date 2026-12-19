# Runs ON the phone (mksh, no root): one CSV line per interval with per-core clocks, the chip's
# frequency cap for cores 0-5, temperatures and battery power. Builtins only (read/echo), one
# `sleep` fork per sample, so it barely disturbs a benchmark.
#   sh telemetry_device.sh [interval_s]
# cpuN_mhz: current clock. cap0_mhz: hardware (dcvsh) limit for cores 0-5, below 3532 = throttled;
# max0/max6_mhz: OS limit per cluster. Temperatures in C: hottest sensor of each block, plus skin,
# DDR and battery. batt_ma < 0 = discharging (whole phone; only meaningful for energy when unplugged).
# discharging: 1 when battery status is Discharging, 0 otherwise.
iv=${1:-2}
C=/sys/devices/system/cpu; P=/sys/class/power_supply/battery
cpu= gpu= nsp= skin= ddr=
for z in /sys/class/thermal/thermal_zone*; do
  read -r t < $z/type 2>/dev/null || continue
  case $t in
    cpu-*) cpu="$cpu $z/temp" ;;
    gpuss-*) gpu="$gpu $z/temp" ;;
    nsphvx-*|nsphmx-*) nsp="$nsp $z/temp" ;;
    skin-msm-therm) skin=$z/temp ;;
    ddr) ddr=$z/temp ;;
  esac
done
hottest() { m=0; for f in "$@"; do read -r v < $f 2>/dev/null && [ "$v" -gt $m ] && m=$v; done; m=$((m / 100)); m=$((m / 10)).$((m % 10)); }
get() { v=; read -r v < $1 2>/dev/null; v=${v:-0}; }
echo "unix,cpu0_mhz,cpu1_mhz,cpu2_mhz,cpu3_mhz,cpu4_mhz,cpu5_mhz,cpu6_mhz,cpu7_mhz,cap0_mhz,max0_mhz,max6_mhz,cpu_c,gpu_c,npu_c,ddr_c,skin_c,batt_mv,batt_ma,batt_c,batt_pct,discharging"
while :; do
  l=${EPOCHREALTIME%????}
  for n in 0 1 2 3 4 5 6 7; do get $C/cpu$n/cpufreq/scaling_cur_freq; l=$l,$((v / 1000)); done
  get $C/cpu0/dcvsh_freq_limit; l=$l,$((v / 1000))
  get $C/cpu0/cpufreq/scaling_max_freq; l=$l,$((v / 1000))
  get $C/cpu6/cpufreq/scaling_max_freq; l=$l,$((v / 1000))
  hottest $cpu; l=$l,$m; hottest $gpu; l=$l,$m; hottest $nsp; l=$l,$m; hottest $ddr; l=$l,$m; hottest $skin; l=$l,$m
  get $P/voltage_now; l=$l,$((v / 1000)); get $P/current_now; l=$l,$((v / 1000))
  get $P/temp; l=$l,$((v / 10)).$((v % 10))
  get $P/capacity; l=$l,$v
  get $P/status; case $v in Discharging) d=1 ;; *) d=0 ;; esac; l=$l,$d
  echo "$l" || exit 0
  sleep $iv
done
