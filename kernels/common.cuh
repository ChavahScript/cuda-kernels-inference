// Helpers shared by the kernel files. Keep this small and obvious.
#pragma once

#include <cuda_runtime.h>

#include "ck.h"

// Convert the void* stream of the C API to a cudaStream_t.
inline cudaStream_t ck_stream(void* stream) { return static_cast<cudaStream_t>(stream); }

// After a launch: 0 on success, otherwise the positive cudaError_t (SPEC 0).
inline int ck_launch_status() { return static_cast<int>(cudaGetLastError()); }

// Integer ceiling division, for grid sizes.
__host__ __device__ inline int ck_ceil_div(int a, int b) { return (a + b - 1) / b; }
