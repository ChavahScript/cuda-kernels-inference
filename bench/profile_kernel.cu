// SPEC 8: runs one kernel version at its profiling shape, once for warm-up and once inside an
// NVTX range named "ck_profile", so that Nsight Compute (--nvtx --nvtx-include "ck_profile/")
// captures exactly the launches of one call. Used by scripts/profile.sh.
//   build/bench/profile_kernel <name> [rows cols]
// rows and cols override the 8192x4096 of the softmax and LayerNorm names (used to check the DRAM
// traffic of other benchmark shapes). Names and shapes: reduce (2^26), softmax-f32, softmax-f16, layernorm-f32, layernorm-f16
// (8192x4096), gemm-v1 .. gemm-v4, gemm-cublas (4096^3), attention-naive, attention-fused
// (B=4, H=16, S=2048, D=64, causal 0), softmax-long-f32, softmax-long-f16 (SPEC 14, rows x cols
// up to 2^26 elements; SPEC 14 counts the DRAM bytes at 64 1048576).
#include <nvtx3/nvToolsExt.h>

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>

#include "bench_util.h"
#include "ck.h"
#include "gemm_ref.cuh"
#include "ref.h"

int main(int argc, char** argv) {
  if (argc != 2 && argc != 4) {
    std::fprintf(stderr, "usage: %s <reduce|softmax-f32|softmax-f16|layernorm-f32|layernorm-f16|"
                         "gemm-v1..v4|gemm-cublas|attention-naive|attention-fused|"
                         "softmax-long-f32|softmax-long-f16> [rows cols]\n",
                 argv[0]);
    return 2;
  }
  const std::string name = argv[1];
  const int rows = argc == 4 ? std::atoi(argv[2]) : 8192;
  const int cols = argc == 4 ? std::atoi(argv[3]) : 4096;
  cublasHandle_t handle;
  CK_CUBLAS_CHECK(cublasCreate(&handle));

  // Buffers big enough for every kernel, filled with the byte 0x3C: a finite, nonzero value as
  // fp16 (1.06) and as fp32 (0.011), so no kernel runs on all-zero data.
  const size_t kBytes = size_t(1) << 28;       // 256 MiB per general buffer
  void *a = nullptr, *b = nullptr, *c = nullptr, *d = nullptr, *ws = nullptr;
  CK_CUDA_CHECK(cudaMalloc(&a, kBytes));
  CK_CUDA_CHECK(cudaMalloc(&b, kBytes));
  CK_CUDA_CHECK(cudaMalloc(&c, kBytes));
  CK_CUDA_CHECK(cudaMalloc(&d, kBytes));
  const size_t ws_bytes = std::max(ck_attention_naive_workspace_bytes(4, 16, 2048),
                                   ck_reduce_sum_f32_workspace_bytes(int64_t(1) << 26));
  CK_CUDA_CHECK(cudaMalloc(&ws, ws_bytes));
  for (void* p : {a, b, c, d}) CK_CUDA_CHECK(cudaMemset(p, 0x3C, kBytes));
  CK_CUDA_CHECK(cudaMemset(ws, 0x3C, ws_bytes));

  std::function<int()> call;
  if (name == "reduce") {
    const int64_t n = int64_t(1) << 26;
    call = [=] { return ck_reduce_sum_f32(static_cast<float*>(a), n, static_cast<float*>(c), ws,
                                          ck_reduce_sum_f32_workspace_bytes(n), nullptr); };
  } else if (name == "softmax-f32") {
    call = [=] { return ck_softmax_rows_f32(static_cast<float*>(a), static_cast<float*>(c), rows, cols, nullptr); };
  } else if (name == "softmax-f16") {
    call = [=] { return ck_softmax_rows_f16(a, c, rows, cols, nullptr); };
  } else if (name == "softmax-long-f32") {
    call = [=] { return ck_softmax_long_f32(static_cast<float*>(a), static_cast<float*>(c), rows, cols, ws,
                                            ws_bytes, nullptr); };
  } else if (name == "softmax-long-f16") {
    call = [=] { return ck_softmax_long_f16(a, c, rows, cols, ws, ws_bytes, nullptr); };
  } else if (name == "layernorm-f32") {
    call = [=] { return ck_layernorm_f32(static_cast<float*>(a), static_cast<float*>(b), static_cast<float*>(d),
                                         static_cast<float*>(c), rows, cols, 1e-5f, nullptr); };
  } else if (name == "layernorm-f16") {
    call = [=] { return ck_layernorm_f16(a, b, d, c, rows, cols, 1e-5f, nullptr); };
  } else if (name.rfind("gemm-v", 0) == 0 && name.size() == 7) {
    const int version = name[6] - '0';
    call = [=] { return ck_gemm_f16f32(version, a, b, static_cast<float*>(c), 4096, 4096, 4096, nullptr); };
  } else if (name == "gemm-cublas") {
    call = [=] {
      cublas_gemm_f16f32(handle, static_cast<__half*>(a), static_cast<__half*>(b), static_cast<float*>(c),
                         4096, 4096, 4096);
      return 0;
    };
  } else if (name == "attention-naive") {
    call = [=] { return ck_attention_naive_f16(a, b, c, d, 4, 16, 2048, 0, static_cast<float*>(ws), nullptr); };
  } else if (name == "attention-fused") {
    call = [=] { return ck_attention_fused_f16(a, b, c, d, 4, 16, 2048, 0, nullptr); };
  } else {
    std::fprintf(stderr, "unknown kernel name %s\n", name.c_str());
    return 2;
  }

  int status = call();  // warm-up, outside the captured range
  CK_CUDA_CHECK(cudaDeviceSynchronize());
  nvtxRangePushA("ck_profile");
  status |= call();
  CK_CUDA_CHECK(cudaDeviceSynchronize());
  nvtxRangePop();
  std::printf("%s: status %d\n", name.c_str(), status);
  return status == 0 ? 0 : 1;
}
