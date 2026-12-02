// cuBLAS as an answer key for the GEMM (docs/SPEC.md section 4), shared by test_gemm and
// bench_gemm: the SPEC 4 call, the bound sum_k |a||b| from the same call on |A| and |B|, and a
// device-side count of elements that violate the bound.
#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CK_CUBLAS_CHECK(call)                                                            \
  do {                                                                                   \
    cublasStatus_t st_ = (call);                                                         \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                                  \
      std::fprintf(stderr, "%s:%d: cuBLAS status %d\n", __FILE__, __LINE__, static_cast<int>(st_)); \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

// Row-major C (M x N, fp32) = A (M x K, fp16) * B (K x N, fp16), fp32 accumulate. cuBLAS is
// column-major, so this computes C^T = B^T A^T (SPEC 4).
inline void cublas_gemm_f16f32(cublasHandle_t h, const __half* A, const __half* B, float* C, int M,
                               int N, int K) {
  const float one = 1.0f, zero = 0.0f;
  CK_CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, CUDA_R_16F, N, A,
                               CUDA_R_16F, K, &zero, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT));
}

__global__ void abs_half_kernel(const __half* in, __half* out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __habs(in[i]);
}

// Counts the elements with |c - ref| > gamma * bound (a NaN counts as a violation).
__global__ void count_violations_kernel(const float* c, const float* ref, const float* bound,
                                        size_t n, float gamma, unsigned long long* count) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!(fabsf(c[i] - ref[i]) <= gamma * bound[i])) atomicAdd(count, 1ULL);
}

// Device-side buffers for comparing results with cuBLAS under the SPEC 4 bound
// |C - C_cublas| <= 2*K*2^-22 * sum_k |A||B|. `bound` holds sum_k |A[i,k]| |B[k,j]|.
class GemmBound {
 public:
  GemmBound(cublasHandle_t h, const __half* A, const __half* B, int M, int N, int K)
      : M_(M), N_(N), K_(K) {
    const size_t na = static_cast<size_t>(M) * K, nb = static_cast<size_t>(K) * N;
    __half *abs_a = nullptr, *abs_b = nullptr;
    cudaMalloc(&abs_a, na * sizeof(__half));
    cudaMalloc(&abs_b, nb * sizeof(__half));
    cudaMalloc(&bound_, static_cast<size_t>(M) * N * sizeof(float));
    cudaMalloc(&count_, sizeof(unsigned long long));
    abs_half_kernel<<<static_cast<unsigned>((na + 255) / 256), 256>>>(A, abs_a, na);
    abs_half_kernel<<<static_cast<unsigned>((nb + 255) / 256), 256>>>(B, abs_b, nb);
    cublas_gemm_f16f32(h, abs_a, abs_b, bound_, M, N, K);
    cudaDeviceSynchronize();
    cudaFree(abs_a);
    cudaFree(abs_b);
  }
  ~GemmBound() {
    cudaFree(bound_);
    cudaFree(count_);
  }
  GemmBound(const GemmBound&) = delete;
  GemmBound& operator=(const GemmBound&) = delete;

  // Number of elements of `c` further from `ref` than the bound allows.
  unsigned long long violations(const float* c, const float* ref) const {
    const size_t n = static_cast<size_t>(M_) * N_;
    cudaMemset(count_, 0, sizeof(unsigned long long));
    count_violations_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(
        c, ref, bound_, n, 2.0f * static_cast<float>(K_) * (1.0f / 4194304.0f), count_);
    unsigned long long host = 0;
    cudaMemcpy(&host, count_, sizeof(host), cudaMemcpyDeviceToHost);
    return host;
  }

 private:
  int M_, N_, K_;
  float* bound_ = nullptr;
  unsigned long long* count_ = nullptr;
};
