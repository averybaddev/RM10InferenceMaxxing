# Flags hard-coded for the one target: Snapdragon 8 Elite (Oryon v2, Armv8.7-A class).
# No runtime feature detection anywhere in this repo: if it builds, it is for this chip.
set(RM10_ARCH_FLAGS "-march=armv8.6-a+dotprod+i8mm+fp16+bf16+crc+crypto")
set(CMAKE_C_FLAGS   "${CMAKE_C_FLAGS} ${RM10_ARCH_FLAGS} -O3 -ffast-math -fno-finite-math-only")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${RM10_ARCH_FLAGS} -O3 -ffast-math -fno-finite-math-only")
