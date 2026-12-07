# Build for one NVIDIA L4 (compute capability 8.9). See docs/SPEC.md section 12.
cmake_minimum_required(VERSION 3.24)
# sm_89 unless the user names an architecture (-DCMAKE_CUDA_ARCHITECTURES or CUDAARCHS). This
# must come before project(): enabling CUDA there defines CMAKE_CUDA_ARCHITECTURES from nvcc's
# default (75 for nvcc 13.5), so a check after project() never fires (SPEC 12, amendment of
# 2026-12-07). A build directory configured before this keeps 75 in its cache: delete it.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures (SPEC 12: the L4, sm_89)")
endif()
project(cuda_kernels_inference LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

# Warnings are errors, on the host compiler and on nvcc.
set(CK_HOST_WARNINGS -Wall -Wextra -Werror)
set(CK_CUDA_FLAGS --Werror all-warnings -lineinfo)
function(ck_warnings target)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${CK_HOST_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${CK_CUDA_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
endfunction()

set(CK_SOURCES
  kernels/reduce.cu
  kernels/softmax.cu
  kernels/softmax_long.cu
  kernels/layernorm.cu
  kernels/gemm.cu
  kernels/attention.cu)

# Static library for the benchmarks and the CUDA tests. Every CUDA target's file goes into
# CK_CUDA_FILES for the architecture check at the end (TESTING T10.4).
add_library(ck STATIC ${CK_SOURCES})
target_include_directories(ck PUBLIC kernels)
target_link_libraries(ck PUBLIC CUDA::cudart)
ck_warnings(ck)
list(APPEND CK_CUDA_FILES $<TARGET_FILE:ck>)

# Shared library libck.so for the Python binding (py/ckernels.py, ctypes).
add_library(ck_shared SHARED ${CK_SOURCES})
set_target_properties(ck_shared PROPERTIES OUTPUT_NAME ck)
target_include_directories(ck_shared PUBLIC kernels)
target_link_libraries(ck_shared PUBLIC CUDA::cudart)
ck_warnings(ck_shared)
list(APPEND CK_CUDA_FILES $<TARGET_FILE:ck_shared>)

# Benchmarks (SPEC 6, 7). Executables land in build/bench/.
foreach(name bandwidth reduction softmax softmax_long layernorm gemm attention)
  add_executable(bench_${name} bench/bench_${name}.cu)
  target_link_libraries(bench_${name} PRIVATE ck CUDA::cublas)
  target_include_directories(bench_${name} PRIVATE bench tests/cuda)
  set_target_properties(bench_${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bench)
  ck_warnings(bench_${name})
  list(APPEND CK_CUDA_FILES $<TARGET_FILE:bench_${name}>)
endforeach()

# One kernel at its profiling shape inside an NVTX range, for Nsight Compute (SPEC 8).
add_executable(profile_kernel bench/profile_kernel.cu)
target_link_libraries(profile_kernel PRIVATE ck CUDA::cublas)
target_include_directories(profile_kernel PRIVATE bench tests/cuda)
set_target_properties(profile_kernel PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bench)
ck_warnings(profile_kernel)
list(APPEND CK_CUDA_FILES $<TARGET_FILE:profile_kernel>)

# CUDA tests (TESTING.md). Exit code 77 = no GPU or not implemented: reported as skipped.
enable_testing()
foreach(name reduce softmax softmax_long layernorm gemm attention)
  add_executable(test_${name} tests/cuda/test_${name}.cu)
  target_link_libraries(test_${name} PRIVATE ck CUDA::cublas)
  target_include_directories(test_${name} PRIVATE tests/cuda)
  set_target_properties(test_${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  ck_warnings(test_${name})
  add_test(NAME test_${name} COMMAND test_${name})
  set_tests_properties(test_${name} PROPERTIES SKIP_RETURN_CODE 77)
  list(APPEND CK_CUDA_FILES $<TARGET_FILE:test_${name}>)
endforeach()

# The benchmark timer's order statistics (TESTING T7.5). Host code only: runs without a GPU.
add_executable(test_bench_util tests/cuda/test_bench_util.cu)
target_link_libraries(test_bench_util PRIVATE CUDA::cudart)
target_include_directories(test_bench_util PRIVATE bench tests/cuda)
set_target_properties(test_bench_util PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
ck_warnings(test_bench_util)
add_test(NAME test_bench_util COMMAND test_bench_util)
list(APPEND CK_CUDA_FILES $<TARGET_FILE:test_bench_util>)

# TESTING T10.4 (SPEC 12): every file above holds machine code for sm_89 and for no other
# architecture, read back from the built files with cuobjdump. Host code only: runs without a GPU;
# exit code 77 (no cuobjdump found) is reported as skipped.
add_test(NAME test_build_arch
  COMMAND bash ${CMAKE_SOURCE_DIR}/tests/arch/check_arch.sh ${CUDAToolkit_BIN_DIR} ${CK_CUDA_FILES})
set_tests_properties(test_build_arch PROPERTIES SKIP_RETURN_CODE 77)
