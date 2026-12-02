// SPEC 2: numerically stable row softmax, fp32 and fp16 storage, fp32 arithmetic.
//
// One block per row. Three passes over the row, all by the same threads in the same order:
// (1) the row maximum, (2) the sum of exp(x - max), (3) the outputs exp(x - max) / sum.
// The row is read from global memory three times; the second and third reads hit the L2
// cache, so DRAM traffic is one read and one write per element (SPEC 2 credits exactly that).
#include "common.cuh"

namespace {

template <typename T>
__global__ void softmax_rows_kernel(const T* x, T* y, int cols) {
  __shared__ float scratch[kWarpSize];
  const size_t offset = static_cast<size_t>(blockIdx.x) * cols;
  const T* xr = x + offset;
  T* yr = y + offset;

  // Pass 1: row maximum. Masked entries are -inf and never win (a row has a finite entry).
  float row_max = -INFINITY;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    row_max = fmaxf(row_max, ck_to_float(xr[c]));
  row_max = ck_block_max(row_max, scratch);

  // Pass 2: denominator. exp(-inf - max) is exactly 0.
  float row_sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    row_sum += expf(ck_to_float(xr[c]) - row_max);
  row_sum = ck_block_sum(row_sum, scratch);

  // Pass 3: normalised outputs, one rounding to the storage type at the end.
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    ck_store(&yr[c], expf(ck_to_float(xr[c]) - row_max) / row_sum);
}

template <typename T>
int launch(const T* x, T* y, int64_t rows, int cols, cudaStream_t stream) {
  softmax_rows_kernel<T><<<static_cast<unsigned>(rows), ck_row_threads(cols), 0, stream>>>(x, y, cols);
  return ck_launch_status();
}

bool valid(const void* x, const void* y, int rows, int cols) {
  return x != nullptr && y != nullptr && x != y && rows >= 1 && rows <= (1 << 20) && cols >= 1 &&
         cols <= 65536;
}

}  // namespace

int ck_softmax_f32_in_place(float* x, int64_t rows, int cols, cudaStream_t stream) {
  return launch<float>(x, x, rows, cols, stream);
}

extern "C" int ck_softmax_rows_f32(const float* x, float* y, int rows, int cols, void* stream) {
  if (!valid(x, y, rows, cols)) return CK_ERR_INVALID;
  return launch<float>(x, y, rows, cols, ck_stream(stream));
}

extern "C" int ck_softmax_rows_f16(const void* x, void* y, int rows, int cols, void* stream) {
  if (!valid(x, y, rows, cols)) return CK_ERR_INVALID;
  return launch<__half>(static_cast<const __half*>(x), static_cast<__half*>(y), rows, cols,
                        ck_stream(stream));
}
