cmake_minimum_required(VERSION 3.16)
project(cpu_int8_baseline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

add_executable(cpu_infer cpu_infer.cpp)
target_link_libraries(cpu_infer PRIVATE Threads::Threads)
if(MSVC)
    target_compile_options(cpu_infer PRIVATE /O2 /arch:AVX2)
else()
    # -march=native picks AVX2 on the laptop and NEON on the KV260's Cortex-A53
    target_compile_options(cpu_infer PRIVATE -O3 -march=native)
endif()
