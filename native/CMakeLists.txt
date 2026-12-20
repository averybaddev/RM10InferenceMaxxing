cmake_minimum_required(VERSION 3.22)
project(rm10 C CXX)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/rm10.cmake)

add_library(rm10_common INTERFACE)
target_include_directories(rm10_common INTERFACE common)

foreach(t membw memprobe clbw clbw_tune gemv_cpu)
  add_executable(${t} micro/${t}.c)
  target_link_libraries(${t} rm10_common m)
  if(t STREQUAL "clbw" OR t STREQUAL "clbw_tune")
    target_link_libraries(${t} dl)
  endif()
endforeach()

add_library(rm10_ours STATIC engines/ours/rm10_ours.cpp)
target_include_directories(rm10_ours PUBLIC common engines/ours)
target_link_libraries(rm10_ours PUBLIC rm10_common m)

add_executable(ours_session bench/ours_session.cpp)
target_include_directories(ours_session PRIVATE bench)
target_link_libraries(ours_session rm10_ours)

add_executable(ours_bench bench/ours_bench.cpp)
target_include_directories(ours_bench PRIVATE bench)
target_link_libraries(ours_bench rm10_ours)

add_executable(ours_kld engines/ours/ours_kld.cpp)
target_link_libraries(ours_kld rm10_ours)
