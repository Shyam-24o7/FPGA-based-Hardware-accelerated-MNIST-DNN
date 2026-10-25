cmake_minimum_required(VERSION 3.24)

# RTX 40-series (Ada) is sm_89. Override with -DCMAKE_CUDA_ARCHITECTURES=86 etc.
# Must be set before project(): enabling CUDA otherwise defaults it to 52,
# which has no __dp4a.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

project(fpga_vs_gpu_bench LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_executable(bench src/bench.cu)
set_target_properties(bench PROPERTIES CUDA_STANDARD 17 CXX_STANDARD 17)
# -lineinfo maps Nsight Compute metrics back to source lines
target_compile_options(bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)

if(TARGET CUDA::nvml)
    target_link_libraries(bench PRIVATE CUDA::nvml)
    target_compile_definitions(bench PRIVATE USE_NVML)
endif()
