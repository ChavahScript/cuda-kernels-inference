// SPEC 4: GEMM ladder, C (fp32) = A (fp16) * B (fp16), fp32 accumulate, row-major.
//   v1 naive, v2 shared-memory tiling, v3 register blocking, v4 tensor cores (WMMA/mma.sync).
// Each version is its own __global__ function in this file. Not implemented yet
// (docs/PLAN.md M2).
#include "common.cuh"

extern "C" int ck_gemm_f16f32(int /*version*/, const void* /*A*/, const void* /*B*/,
                              float* /*C*/, int /*M*/, int /*N*/, int /*K*/, void* /*stream*/) {
  return CK_ERR_NOT_IMPLEMENTED;
}
