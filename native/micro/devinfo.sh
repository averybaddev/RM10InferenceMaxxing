#!/system/bin/sh
# Runs on the phone (adb shell). Dumps device facts as "## section" blocks
# that tools/collect_facts.py turns into results/device_facts.json.
# Read-only: changes nothing on the phone.

sec() { echo "## $1"; }

sec props
for p in ro.product.model ro.product.device ro.product.manufacturer ro.soc.manufacturer ro.soc.model \
         ro.board.platform ro.build.version.release ro.build.version.sdk ro.build.version.security_patch \
         ro.build.display.id ro.boot.verifiedbootstate ro.config.low_ram ro.lmk.use_minfree_levels \
         ro.vendor.qti.va_aosp.support persist.vendor.qti.npu.enabled; do
  echo "$p=$(getprop $p)"
done

sec kernel
uname -a

sec cpus
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  n=${c##*cpu}
  echo "cpu$n max_khz=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null) min_khz=$(cat $c/cpufreq/cpuinfo_min_freq 2>/dev/null) related=$(cat $c/cpufreq/related_cpus 2>/dev/null | tr ' ' ',') governor=$(cat $c/cpufreq/scaling_governor 2>/dev/null)"
done

sec caches
for c in /sys/devices/system/cpu/cpu0 /sys/devices/system/cpu/cpu7; do
  for i in $c/cache/index*; do
    [ -d "$i" ] && echo "${c##*/} L$(cat $i/level 2>/dev/null) $(cat $i/type 2>/dev/null) size=$(cat $i/size 2>/dev/null) line=$(cat $i/coherency_line_size 2>/dev/null) shared=$(cat $i/shared_cpu_list 2>/dev/null)"
  done
done

sec cpuinfo_features
grep -m1 Features /proc/cpuinfo
grep -m3 -E 'CPU (implementer|part|variant)' /proc/cpuinfo

sec meminfo
grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree|Mlocked|AnonHugePages|ShmemHugePages)' /proc/meminfo

sec zram
cat /sys/block/zram0/disksize 2>/dev/null
cat /sys/block/zram0/comp_algorithm 2>/dev/null

sec thp
cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null

sec gpu
for f in gpu_model max_gpuclk min_clock_mhz max_clock_mhz devfreq/available_frequencies; do
  echo "$f=$(cat /sys/class/kgsl/kgsl-3d0/$f 2>/dev/null)"
done

sec thermal
# Only the live HAL readings: the "Cached temperatures" block above them can be
# stale values from an earlier hot moment.
dumpsys thermalservice 2>/dev/null | grep -E -i '^(thermal status|IsStatusOverride)'
dumpsys thermalservice 2>/dev/null | sed -n '/^Current temperatures from HAL/,/^Temperature static thresholds/p' | grep -E 'Temperature\{|CoolingDevice\{'

sec battery
dumpsys battery 2>/dev/null | grep -E 'level|temperature|voltage|AC powered|USB powered|status'

sec npu_nodes
ls -l /dev/fastrpc-* /dev/adsprpc-* /dev/dma_heap/ 2>&1

sec npu_libs
ls /vendor/lib64 2>/dev/null | grep -i -E 'qnn|htp|cdsprpc|adsprpc|hexagon|genie|SNPE' | head -60
ls /vendor/lib/rfsa/adsp /vendor/dsp/cdsp /vendor/dsp 2>/dev/null | head -60

sec opencl_libs
ls -l /vendor/lib64/libOpenCL*.so /system/vendor/lib64/libOpenCL*.so 2>&1
ls /vendor/lib64 2>/dev/null | grep -i vulkan
ls /vendor/lib64/hw 2>/dev/null | grep -i vulkan

sec public_libs
cat /vendor/etc/public.libraries.txt 2>/dev/null

sec selinux
getenforce 2>&1
id

sec end
