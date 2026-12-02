// SPEC 1: sum reduction, fp32, deterministic.
//
// Two kernels. Pass 1: a fixed number of blocks (a function of n only) each sum a strided
// share of the input and write one partial sum to the workspace. Pass 2: one block adds the
// partials. No atomics, and every addition happens in the same order on every call, so the
// same input gives the same bits.
#include "common.cuh"

namespace {

constexpr int kThreads = 256;       // threads per block in pass 1
constexpr int kUnroll = 4;          // independent accumulators per thread
constexpr int kMaxBlocks = 4096;    // cap on the number of partial sums
constexpr int kFinalThreads = 1024; // threads of the single block of pass 2

// Number of blocks of pass 1 for n elements (n >= 1).
int num_blocks(int64_t n) {
  const int64_t per_block = int64_t(kThreads) * kUnroll;
  const int64_t blocks = (n + per_block - 1) / per_block;
  return static_cast<int>(blocks < kMaxBlocks ? blocks : kMaxBlocks);
}

// Pass 1. Thread t of block b owns elements i0, i0 + stride, i0 + 2*stride, ... with
// i0 = b*blockDim + t and stride = gridDim*blockDim, so a warp always reads consecutive
// floats. kUnroll partial sums per thread keep several loads in flight and halve the error
// growth compared with one accumulator.
__global__ void reduce_partial_kernel(const float* x, int64_t n, float* partial) {
  __shared__ float scratch[kWarpSize];
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;

  float acc[kUnroll] = {0.0f, 0.0f, 0.0f, 0.0f};
  // Main loop: kUnroll loads, one stride apart, while all of them are in range.
  for (; i + (kUnroll - 1) * stride < n; i += kUnroll * stride) {
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) acc[u] += x[i + u * stride];
  }
  // Tail: fewer than kUnroll strides are left.
  for (; i < n; i += stride) acc[0] += x[i];

  const float mine = (acc[0] + acc[1]) + (acc[2] + acc[3]);
  const float block_total = ck_block_sum(mine, scratch);
  if (threadIdx.x == 0) partial[blockIdx.x] = block_total;
}

// Pass 2: one block adds the `count` partial sums and writes out[0].
__global__ void reduce_final_kernel(const float* partial, int count, float* out) {
  __shared__ float scratch[kWarpSize];
  float mine = 0.0f;
  for (int i = threadIdx.x; i < count; i += blockDim.x) mine += partial[i];
  const float total = ck_block_sum(mine, scratch);
  if (threadIdx.x == 0) out[0] = total;
}

}  // namespace

extern "C" size_t ck_reduce_sum_f32_workspace_bytes(int64_t n) {
  if (n < 1) return 0;
  return sizeof(float) * static_cast<size_t>(num_blocks(n));
}

extern "C" int ck_reduce_sum_f32(const float* x, int64_t n, float* out, void* workspace,
                                 size_t workspace_bytes, void* stream) {
  if (out == nullptr || n < 0) return CK_ERR_INVALID;
  if (n == 0) {  // the sum of nothing is 0.0f, whose bit pattern is all zero bytes
    cudaMemsetAsync(out, 0, sizeof(float), ck_stream(stream));
    return ck_launch_status();
  }
  if (x == nullptr || workspace == nullptr) return CK_ERR_INVALID;
  if (workspace_bytes < ck_reduce_sum_f32_workspace_bytes(n)) return CK_ERR_INVALID;

  const int blocks = num_blocks(n);
  float* partial = static_cast<float*>(workspace);
  reduce_partial_kernel<<<blocks, kThreads, 0, ck_stream(stream)>>>(x, n, partial);
  int status = ck_launch_status();
  if (status != 0) return status;
  reduce_final_kernel<<<1, kFinalThreads, 0, ck_stream(stream)>>>(partial, blocks, out);
  return ck_launch_status();
}
