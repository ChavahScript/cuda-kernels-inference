// SPEC 4: the GEMM ladder (v1-v4) and cuBLAS at the benchmark shapes. TFLOP/s = 2*M*N*K / t,
// % of cuBLAS = cuBLAS median / version median, same shape, same run. No L2 flush (compute-bound).
//   flock /tmp/gpu-timing.lock build/bench/bench_gemm --out results/gemm.json
#include <cublas_v2.h>

#include <cstdio>
#include <vector>

#include "bench_util.h"
#include "ck.h"
#include "gemm_ref.cuh"
#include "ref.h"

namespace {

struct Shape {
  int M, N, K;
  bool v1, v2;  // v1 only up to 4096 (SPEC 4); v2 is not timed on the unaligned shape
};

constexpr int kMaxDim = 8192;

// Names of the result rows, indexed by version 1-4.
const char* const kVersionNames[] = {"", "v1_naive", "v2_smem_tiled", "v3_reg_blocked",
                                     "v4_tensor_core"};

// Samples 64 elements of cuBLAS's own result against an fp64 dot product, SPEC 4 bound.
bool check_cublas_samples(const DevBuf<float>& dC, const Shape& s, const std::vector<__half>& hA,
                          const std::vector<__half>& hB) {
  Rng rng(1400 + s.K);
  const std::vector<float> C = dC.download();
  for (int t = 0; t < 64; ++t) {
    const int i = static_cast<int>(rng.below(s.M)), j = static_cast<int>(rng.below(s.N));
    double ref = 0.0, abs_ref = 0.0;
    for (int k = 0; k < s.K; ++k) {
      const double p = static_cast<double>(h2f(hA[static_cast<size_t>(i) * s.K + k])) *
                       h2f(hB[static_cast<size_t>(k) * s.N + j]);
      ref += p;
      abs_ref += std::fabs(p);
    }
    if (!(std::fabs(C[static_cast<size_t>(i) * s.N + j] - ref) <= 2.0 * s.K / 4194304.0 * abs_ref))
      return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  ResultFile results(argc, argv);
  cublasHandle_t handle;
  CK_CUBLAS_CHECK(cublasCreate(&handle));
  cudaStream_t s = nullptr;

  // One pair of random matrices for all shapes: a shape M x N x K uses the first M*K halves of
  // `hA` as A and the first K*N halves of `hB` as B (still uniform in [-1, 1), rounded to fp16).
  Rng rng(1401);
  std::vector<__half> hA(static_cast<size_t>(kMaxDim) * kMaxDim), hB(hA.size());
  for (auto& v : hA) v = f2h(static_cast<float>(rng.uniform(-1.0, 1.0)));
  for (auto& v : hB) v = f2h(static_cast<float>(rng.uniform(-1.0, 1.0)));
  DevBuf<__half> dA(hA.size()), dB(hB.size());
  dA.upload(hA);
  dB.upload(hB);

  const Shape shapes[] = {
      {1024, 1024, 1024, true, true},   {2048, 2048, 2048, true, true},
      {4096, 4096, 4096, true, true},   {8192, 8192, 8192, false, true},
      {8192, 8192, 1024, false, true},  {4096, 4096, 4095, false, false},
  };
  int exit_code = 0;
  for (const Shape& sh : shapes) {
    const size_t nc = static_cast<size_t>(sh.M) * sh.N;
    const std::string shape = std::to_string(sh.M) + "x" + std::to_string(sh.N) + "x" + std::to_string(sh.K);
    const double flops = 2.0 * sh.M * sh.N * sh.K;
    DevBuf<float> ref(nc), dC(nc);

    // cuBLAS: result (the reference for the checks below) and timing.
    auto launch_cublas = [&] { cublas_gemm_f16f32(handle, dA.get(), dB.get(), ref.get(), sh.M, sh.N, sh.K); };
    launch_cublas();
    CK_CUDA_CHECK(cudaDeviceSynchronize());
    Row cublas_row;
    cublas_row.kernel = "gemm";
    cublas_row.version = "cublas";
    cublas_row.dtype = "f16f32";
    cublas_row.shape = shape;
    cublas_row.checked = check_cublas_samples(ref, sh, hA, hB);
    cublas_row.t = time_kernel(launch_cublas, s, 10, 50, nullptr);
    cublas_row.tflops = tflops_of(flops, cublas_row.t.median_ms);
    cublas_row.pct_cublas = 100.0;
    std::printf("gemm %-15s %-16s %7.2f TFLOP/s (median %.3f ms, checked %d)\n", "cublas",
                shape.c_str(), cublas_row.tflops, cublas_row.t.median_ms, cublas_row.checked);
    results.add(cublas_row);

    const GemmBound bound(handle, dA.get(), dB.get(), sh.M, sh.N, sh.K);
    for (int version = CK_GEMM_NAIVE; version <= CK_GEMM_TENSOR_CORE; ++version) {
      const bool wanted = version == 1 ? sh.v1 : version == 2 ? sh.v2 : true;
      if (!wanted) continue;
      auto launch = [&] { ck_gemm_f16f32(version, dA.get(), dB.get(), dC.get(), sh.M, sh.N, sh.K, s); };
      // Check once against cuBLAS with the bound of SPEC 4 (T7.3).
      CK_CUDA_CHECK(cudaMemset(dC.get(), 0xFF, nc * sizeof(float)));
      launch();
      CK_CUDA_CHECK(cudaDeviceSynchronize());
      const unsigned long long bad = bound.violations(dC.get(), ref.get());

      Row row;
      row.kernel = "gemm";
      row.version = kVersionNames[version];
      row.dtype = "f16f32";
      row.shape = shape;
      row.checked = bad == 0;
      const bool slow = version == 1 && sh.M >= 4096;  // SPEC 6: N = 10 for v1 at 4096
      row.t = time_kernel(launch, s, 10, slow ? 10 : 50, nullptr);
      row.tflops = tflops_of(flops, row.t.median_ms);
      row.pct_cublas = 100.0 * cublas_row.t.median_ms / row.t.median_ms;
      std::printf("gemm %-15s %-16s %7.2f TFLOP/s = %5.1f %% of cuBLAS (median %.3f ms, %llu elements outside bound)\n",
                  row.version.c_str(), shape.c_str(), row.tflops, row.pct_cublas, row.t.median_ms, bad);
      if (bad != 0) exit_code = 1;
      results.add(row);
    }
  }
  results.write();
  cublasDestroy(handle);
  return exit_code;
}
