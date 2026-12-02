// SPEC 3: LayerNorm forward, fp32 and fp16 storage, fp32 statistics and arithmetic.
//
// One block per row, two passes for the statistics (mean first, then the sum of squared
// deviations from the mean: the one-pass E[x^2] - E[x]^2 formula is forbidden because it
// loses all precision when the mean is large), and a third pass that writes the output.
#include "common.cuh"

namespace {

template <typename T>
__global__ void layernorm_kernel(const T* x, const T* gamma, const T* beta, T* y, int cols,
                                 float eps) {
  __shared__ float scratch[kWarpSize];
  const size_t offset = static_cast<size_t>(blockIdx.x) * cols;
  const T* xr = x + offset;
  T* yr = y + offset;

  // Pass 1: mean. Dividing the sum by cols (not multiplying by 1/cols) keeps the mean of a
  // constant row exact (SPEC 3, `constant` inputs).
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += ck_to_float(xr[c]);
  const float mean = ck_block_sum(sum, scratch) / static_cast<float>(cols);

  // Pass 2: biased variance around the mean.
  float squares = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float d = ck_to_float(xr[c]) - mean;
    squares += d * d;
  }
  const float variance = ck_block_sum(squares, scratch) / static_cast<float>(cols);
  const float inv_std = rsqrtf(variance + eps);

  // Pass 3: normalise, scale, shift; one rounding to the storage type.
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float normalised = (ck_to_float(xr[c]) - mean) * inv_std;
    ck_store(&yr[c], normalised * ck_to_float(gamma[c]) + ck_to_float(beta[c]));
  }
}

bool valid(const void* x, const void* gamma, const void* beta, const void* y, int rows, int cols,
           float eps) {
  return x != nullptr && gamma != nullptr && beta != nullptr && y != nullptr && rows >= 1 &&
         rows <= (1 << 20) && cols >= 1 && cols <= 65536 && eps > 0.0f;
}

}  // namespace

extern "C" int ck_layernorm_f32(const float* x, const float* gamma, const float* beta, float* y,
                                int rows, int cols, float eps, void* stream) {
  if (!valid(x, gamma, beta, y, rows, cols, eps)) return CK_ERR_INVALID;
  layernorm_kernel<float><<<rows, ck_row_threads(cols), 0, ck_stream(stream)>>>(x, gamma, beta, y,
                                                                                 cols, eps);
  return ck_launch_status();
}

extern "C" int ck_layernorm_f16(const void* x, const void* gamma, const void* beta, void* y,
                                int rows, int cols, float eps, void* stream) {
  if (!valid(x, gamma, beta, y, rows, cols, eps)) return CK_ERR_INVALID;
  layernorm_kernel<__half><<<rows, ck_row_threads(cols), 0, ck_stream(stream)>>>(
      static_cast<const __half*>(x), static_cast<const __half*>(gamma),
      static_cast<const __half*>(beta), static_cast<__half*>(y), cols, eps);
  return ck_launch_status();
}
