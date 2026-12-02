// Helpers shared by the kernel files. Keep this small and obvious.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

#include "ck.h"

// Convert the void* stream of the C API to a cudaStream_t.
inline cudaStream_t ck_stream(void* stream) { return static_cast<cudaStream_t>(stream); }

// After a launch: 0 on success, otherwise the positive cudaError_t (SPEC 0).
inline int ck_launch_status() { return static_cast<int>(cudaGetLastError()); }

// Integer ceiling division, for grid sizes.
__host__ __device__ inline int ck_ceil_div(int a, int b) { return (a + b - 1) / b; }

constexpr int kWarpSize = 32;

// Threads per block for kernels that give one block to one row: one thread per element
// up to 256, always a whole number of warps (the warp shuffles below need full warps).
inline int ck_row_threads(int cols) {
  const int rounded = ck_ceil_div(cols, kWarpSize) * kWarpSize;
  return rounded < 256 ? rounded : 256;
}

// Element type helpers: all arithmetic is fp32, only loads and stores know the storage type.
__device__ inline float ck_to_float(float v) { return v; }
__device__ inline float ck_to_float(__half v) { return __half2float(v); }
__device__ inline void ck_store(float* p, float v) { *p = v; }
__device__ inline void ck_store(__half* p, float v) { *p = __float2half_rn(v); }

// Sum / max across the 32 lanes of a warp (butterfly: every lane ends with the result).
__device__ inline float ck_warp_sum(float v) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}
__device__ inline float ck_warp_max(float v) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  return v;
}

// Sum / max across a whole block (blockDim.x a multiple of 32). Every thread of the block
// must call it; every thread gets the result. `scratch` is one float per warp (32 floats).
// The fixed order of additions makes the result the same on every call.
__device__ inline float ck_block_sum(float v, float* scratch) {
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  v = ck_warp_sum(v);
  __syncthreads();  // a previous call may still be reading scratch
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  const int warps = blockDim.x / kWarpSize;
  return ck_warp_sum(lane < warps ? scratch[lane] : 0.0f);
}
__device__ inline float ck_block_max(float v, float* scratch) {
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  v = ck_warp_max(v);
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  const int warps = blockDim.x / kWarpSize;
  return ck_warp_max(lane < warps ? scratch[lane] : -INFINITY);
}

// Used by the naive attention (attention.cu): the fp32 softmax of softmax.cu, in place
// (x == y is safe for that kernel: each element is read, then written by the same thread
// after a barrier). `rows` may exceed the public limit of SPEC 2 because the score
// matrix of attention has B*H*S rows.
int ck_softmax_f32_in_place(float* x, int64_t rows, int cols, cudaStream_t stream);
